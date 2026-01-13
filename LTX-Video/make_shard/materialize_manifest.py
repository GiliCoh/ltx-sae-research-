#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Materialize ONE shard from a single JSONL manifest (keeps manifest order).

Usage:
  python materialize_manifest.py \
    --manifest /path/test_allT.index.jsonl \
    --shard_name test_allT \
    --data_root /path/to/data_root \
    --out_dir /path/to/shards \
    --dtype fp32 --overwrite --verbose

Features:
  - Preserves manifest order (no extra shuffle).
  - Efficient I/O: loads each video's tokens.pt once, writes rows to their target
    positions via random-access memmap.
  - Safe torch.load: tries weights_only=True, falls back if unsupported.
  - Debug prints (--verbose), summary and index (CSV+Parquet).
"""

import os, sys, json, time, csv, argparse
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

# Geometry
T, F, H, W, D = 7, 11, 22, 38, 4096

def log(msg): print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)
def dbg(msg, on):  log(f"[DBG] {msg}") if on else None

# ---------- JSONL ----------
def read_jsonl(path: Path, verbose=False):
    first = True
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s: 
                continue
            rec = json.loads(s)
            if first and isinstance(rec, dict) and "__meta__" in rec:
                first = False
                dbg(f"{path.name}: meta={rec['__meta__']}", verbose)
                yield {"__meta__": rec["__meta__"]}
                continue
            first = False
            yield rec

def try_write_parquet(path: Path, rows):
    try:
        import pandas as pd
        pd.DataFrame(rows).to_parquet(path, index=False)
        return True
    except Exception:
        return False

# ---------- safe torch.load ----------
_torch_load_mode_msg_printed = False
def safe_torch_load(path: Path, map_location="cpu", verbose=False):
    import torch
    global _torch_load_mode_msg_printed
    try:
        obj = torch.load(str(path), map_location=map_location, weights_only=True)  # type: ignore[arg-type]
        if not _torch_load_mode_msg_printed:
            dbg("torch.load(weights_only=True) active", verbose)
            _torch_load_mode_msg_printed = True
        return obj
    except TypeError:
        if not _torch_load_mode_msg_printed:
            log("[INFO] weights_only=True not supported; falling back to classic torch.load")
            _torch_load_mode_msg_printed = True
    except Exception as e:
        if verbose: dbg(f"weights_only=True failed for {path.name}: {e}; fallback", True)
    return torch.load(str(path), map_location=map_location)

# ---------- tensor helpers ----------
def find_tensor_5d(obj, D_expected=4096):
    import torch
    if isinstance(obj, torch.Tensor):
        return obj if (obj.ndim == 5 and D_expected in list(obj.shape)) else None
    if isinstance(obj, dict):
        for v in obj.values():
            t = find_tensor_5d(v, D_expected)
            if t is not None: return t
    if isinstance(obj, (list, tuple)):
        for v in obj:
            t = find_tensor_5d(v, D_expected)
            if t is not None: return t
    return None

def normalize_t5(t5):
    import itertools
    sizes = list(t5.shape)  # unknown 5D, but one dim must be D
    d_idx = sizes.index(D)
    idxs = [i for i in range(5) if i != d_idx]
    for cand in itertools.permutations(idxs, 4):
        a,b,c,dv = [sizes[i] for i in cand]
        if sorted([a,b,c,dv]) == sorted([T,F,H,W]):
            perm = [cand[0],cand[1],cand[2],cand[3],d_idx]
            return t5.permute(*perm).contiguous()
    raise ValueError(f"Cannot map dims to [T,F,H,W,D] from {tuple(sizes)}")

# ---------- core ----------
def process_one(manifest_path: Path, data_root: Path, out_dir: Path,
                shard_name: str, overwrite: bool, dtype_choice: str,
                verbose: bool, delta_file: str):
    """
    Write vectors in the manifest's order (no extra shuffle).
    Loads per video once; writes directly to final memmap positions.
    """
    import torch
    out_dir.mkdir(parents=True, exist_ok=True)

    # dtype + filenames
    if dtype_choice == "fp16":
        NPD, TD, suf = np.float16, torch.float16, "fp16"
    else:
        NPD, TD, suf = np.float32, torch.float32, "fp32"

    data_path = out_dir / f"{shard_name}.data.{suf}.npy"
    idx_csv   = out_dir / f"{shard_name}.index.csv"
    idx_parq  = out_dir / f"{shard_name}.index.parquet"
    summ_json = out_dir / f"{shard_name}.summary.json"

    if (data_path.exists() or idx_csv.exists() or idx_parq.exists()) and not overwrite:
        log(f"[SKIP] {shard_name} exists; use --overwrite"); 
        return

    # 1) Load manifest (keep order)
    meta_line = {}
    rows = []
    total_lines = 0
    for rec in read_jsonl(manifest_path, verbose=verbose):
        total_lines += 1
        if "__meta__" in rec:
            meta_line = rec["__meta__"]; continue
        rows.append(dict(video_id=int(rec["video_id"]), t=int(rec["t"]),
                         frame=int(rec["frame"]), h=int(rec["h"]), w=int(rec["w"])))
    n = len(rows)
    log(f"[{shard_name}] Manifest: lines={total_lines}, rows={n}")
    if n == 0:
        log(f"[{shard_name}] [WARN] empty manifest; skipping"); 
        return

    # 2) Group by video with target positions
    by_vid = defaultdict(list)
    for pos, r in enumerate(rows):
        by_vid[r["video_id"]].append((pos, r))
    dbg(f"{shard_name}: distinct videos in manifest = {len(by_vid)}", verbose)

    # 3) Write DIRECTLY to final memmap (no TMP, no final shuffle)
    
    log(f"[{shard_name}] Pre-creating data file (size: {n}x{D}) with np.save for safe header.")
    temp_zero_array = np.zeros((n, D), dtype=NPD)
    np.save(data_path, temp_zero_array, allow_pickle=False)
    del temp_zero_array 

    mm_final = np.memmap(data_path, dtype=NPD, mode="r+", shape=(n, D))

    frames_hist, t_hist = Counter(), Counter()
    hw_counts = np.zeros((H,W), dtype=np.int64)
    vids_set = set()

    t0 = time.time()
    for v_idx, (vid, items) in enumerate(by_vid.items(), 1):
        tpath = data_root / str(vid) / delta_file
        if not tpath.exists():
            log(f"[{shard_name}] [MISS] {tpath} – skipping {len(items)} rows"); 
            continue
        obj = safe_torch_load(tpath, map_location="cpu", verbose=verbose)
        t5  = obj if hasattr(obj, "ndim") and getattr(obj, "ndim", None) == 5 else find_tensor_5d(obj, D_expected=D)
        if t5 is None:
            log(f"[{shard_name}] [ERR] {tpath} has no 5D tensor D={D}; skipping."); 
            continue
        arr = normalize_t5(t5)
        # sanity check: [T,F,H,W,D] with D=4096
        if arr.shape != (T, F, H, W, D) and D != 4096:
            log(f"[{shard_name}] [ERR] {tpath} has bad shape {tuple(arr.shape)}, expected {(T,F,H,W,D)}; skipping.")
            continue

        vids_set.add(vid)
        for (pos, r) in items:
            t,f,h,w = r["t"], r["frame"], r["h"], r["w"]
            vec = arr[t, f, h, w].to(TD).numpy()
            mm_final[pos, :] = vec
            frames_hist[f]+=1; t_hist[t]+=1; hw_counts[h,w]+=1

        if verbose and (v_idx % 50 == 0):
            elapsed = time.time() - t0
            dbg(f"{shard_name}: processed {v_idx}/{len(by_vid)} videos | ~{(v_idx/len(by_vid))*100:.1f}% | {elapsed:.1f}s", True)

    mm_final.flush()
    wrote = n
    log(f"[{shard_name}] Wrote data (direct order) rows={wrote} -> {data_path.name}")

    # 4) Write index rows exactly in file order (0..n-1)
    index_rows = [
        dict(row=i, video_id=rows[i]["video_id"], t=rows[i]["t"],
             frame=rows[i]["frame"], h=rows[i]["h"], w=rows[i]["w"])
        for i in range(n)
    ]
    with open(idx_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["row","video_id","t","frame","h","w"])
        for r in index_rows: 
            w.writerow([r["row"], r["video_id"], r["t"], r["frame"], r["h"], r["w"]])
    try_write_parquet(idx_parq, index_rows)

    # 5) Summary + quick plots
    bytes_est = wrote * D * np.dtype(mm_final.dtype).itemsize
    summary = dict(
        name=shard_name,
        num_tokens=wrote,
        num_videos=len(vids_set),
        bytes=bytes_est,
        gb=bytes_est/(1024**3),
        manifest=str(manifest_path.resolve()),
        data_root=str(data_root.resolve()),
        dtype=str(mm_final.dtype),
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        meta_in_manifest=meta_line,
    )
    (out_dir / f"{shard_name}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"[{shard_name}] Summary: tokens={wrote}, videos={len(vids_set)}, size≈{summary['gb']:.2f} GB")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(); plt.imshow(hw_counts, origin="upper", aspect="auto"); plt.colorbar()
        plt.title(f"{shard_name}: HxW heatmap"); plt.tight_layout()
        plt.savefig(out_dir / f"{shard_name}.heatmap_hw.png", dpi=160); plt.close()

        xs = sorted(frames_hist.keys()); ys = [frames_hist[x] for x in xs]
        plt.figure(); plt.bar(xs, ys); plt.title(f"{shard_name}: frames 0..10")
        plt.xlabel("frame"); plt.ylabel("#tokens"); plt.tight_layout()
        plt.savefig(out_dir / f"{shard_name}.frames_hist.png", dpi=160); plt.close()

        xs = sorted(t_hist.keys()); ys = [t_hist[x] for x in xs]
        plt.figure(); plt.bar(xs, ys); plt.title(f"{shard_name}: timesteps 0..6")
        plt.xlabel("timestep"); plt.ylabel("#tokens"); plt.tight_layout()
        plt.savefig(out_dir / f"{shard_name}.timesteps_hist.png", dpi=160); plt.close()
    except Exception:
        pass

    log(f"[{shard_name}] DONE.")

def main():
    ap = argparse.ArgumentParser("Materialize ONE shard from a single manifest (keeps manifest order).")
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--shard_name", type=str, required=True)
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--dtype", choices=["fp32","fp16"], default="fp32")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--delta_file", type=str, default="group03_deltas.pt",
                help="Delta/tokens file name inside each video dir (e.g. group10_deltas.pt)")

    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir   = Path(args.out_dir)
    mani_path = Path(args.manifest)

    log(">>> Starting (single-manifest).")
    dbg(f"Args: manifest={mani_path} | shard_name={args.shard_name} | dtype={args.dtype}", args.verbose)

    process_one(mani_path, data_root, out_dir, args.shard_name,
                args.overwrite, args.dtype, args.verbose, args.delta_file)

if __name__ == "__main__":
    main()

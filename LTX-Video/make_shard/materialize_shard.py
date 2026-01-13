#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Materialize MANY shards in ONE PASS over the videos — FAST.

What’s new vs previous version:
- Vectorized extraction per video (advanced indexing) → big speedup
- Multiprocessing over videos (configurable --jobs)
- Each worker caches memmaps per shard (no reopen per video)
- Detailed progress logs: which videos started/finished recently

Usage:
python materialize_all_shards_once.py \
  --mani_dir /data/manifests \
  --shard_nums "5-10" \
  --data_root /data/LTX-dataset \
  --out_dir /data/shards \
  --dtype fp32 --jobs 8 --progress_every 50 --show_last 8 --overwrite
"""
import os, sys, json, time, csv, argparse, random
from pathlib import Path
from collections import defaultdict, deque
from typing import Dict, List, Tuple
import numpy as np

# Geometry (LTX)
T, F, H, W, D = 7, 11, 22, 38, 4096

def log(msg): print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

# ---------------- JSONL ----------------
def read_manifest_jsonl(path: Path):
    """Yield rows, skipping first meta line if present."""
    first = True
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            rec = json.loads(s)
            if first and isinstance(rec, dict) and "__meta__" in rec:
                first = False
                continue
            first = False
            yield rec  # {video_id, t, frame, h, w}

# ---------------- shard nums ----------------
def parse_shard_nums(spec: str) -> List[int]:
    nums = []
    for part in spec.split(","):
        part = part.strip()
        if not part: continue
        if "-" in part:
            a,b = part.split("-",1)
            a,b = int(a), int(b)
            nums.extend(range(min(a,b), max(a,b)+1))
        else:
            nums.append(int(part))
    return sorted(set(nums))

# ---------------- safe torch.load ----------------
_torch_load_mode_msg_printed = False
def safe_torch_load(path: Path, map_location="cpu"):
    import torch
    global _torch_load_mode_msg_printed
    try:
        obj = torch.load(str(path), map_location=map_location, weights_only=True)  # type: ignore[arg-type]
        if not _torch_load_mode_msg_printed:
            log("torch.load(weights_only=True) active")
            _torch_load_mode_msg_printed = True
        return obj
    except TypeError:
        if not _torch_load_mode_msg_printed:
            log("[INFO] weights_only=True not supported; falling back to classic torch.load")
            _torch_load_mode_msg_printed = True
    return torch.load(str(path), map_location=map_location)

# ---------------- tensor helpers ----------------
def find_tensor_5d(obj, D_expected=4096):
    import torch
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 5 and D_expected in list(obj.shape):
            return obj
        return None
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
    import itertools, torch
    sizes = list(t5.shape)
    d_idx = sizes.index(D)
    idxs = [i for i in range(5) if i != d_idx]
    for cand in itertools.permutations(idxs, 4):
        a,b,c,dv = [sizes[i] for i in cand]
        if sorted([a,b,c,dv]) == sorted([T,F,H,W]):
            perm = [cand[0],cand[1],cand[2],cand[3],d_idx]
            return t5.permute(*perm).contiguous()
    raise ValueError(f"Cannot map dims to [T,F,H,W,D] from {tuple(sizes)}")

# ---------------- build routing ----------------
def build_routing(mani_dir: Path, shard_nums: List[int], prefix="train_", suffix=".index.jsonl"):
    """
    Returns:
    - shard_info: dict[name] = dict(rows=N, manifest=Path)
    - per_shard_rows: dict[name] = list of (video_id, t,f,h,w) in manifest order
    - per_video_routes: dict[video_id] = dict[shard_name] = list of (target_row_in_shard, t,f,h,w)
    """
    shard_info = {}
    per_shard_rows = {}
    per_video_routes: Dict[int, Dict[str, List[Tuple[int,int,int,int,int]]]] = defaultdict(lambda: defaultdict(list))

    for n in shard_nums:
        name = f"{prefix}{n:03d}"
        path = mani_dir / f"{name}{suffix}"
        if not path.exists():
            log(f"[SKIP] missing manifest: {path}")
            continue
        rows = []
        for rec in read_manifest_jsonl(path):
            vid = int(rec["video_id"]); t=int(rec["t"]); f=int(rec["frame"]); h=int(rec["h"]); w=int(rec["w"])
            rows.append((vid,t,f,h,w))
        shard_info[name] = dict(rows=len(rows), manifest=str(path))
        per_shard_rows[name] = rows
        for row_idx, (vid,t,f,h,w) in enumerate(rows):
            per_video_routes[vid][name].append((row_idx,t,f,h,w))
        log(f"[MANI] {name}: rows={len(rows)}")

    return shard_info, per_shard_rows, per_video_routes

# ---------------- multiprocessing worker ----------------
# globals in worker
_MM: Dict[str, np.memmap] = {}   # shard_name -> memmap
_SHARD_SHAPES: Dict[str, int] = {}
_OUT_DIR = ""
_DTYPE = "fp32"
_DNP = np.float32
imported_torch = False

def _worker_init(init_pack):
    global _MM, _SHARD_SHAPES, _OUT_DIR, _DTYPE, _DNP, imported_torch
    _MM = {}
    _SHARD_SHAPES, _OUT_DIR, _DTYPE = init_pack["shard_shapes"], init_pack["out_dir"], init_pack["dtype"]
    _DNP = np.float16 if _DTYPE == "fp16" else np.float32
    imported_torch = False  # lazy import in worker

def _open_mmap(shard_name: str):
    """Open and cache memmap for a shard in this worker."""
    global _MM
    if shard_name in _MM:
        return _MM[shard_name]
    data_path = Path(_OUT_DIR) / f"{shard_name}.data.{_DTYPE}.npy"
    mm = np.memmap(data_path, dtype=_DNP, mode="r+", shape=(_SHARD_SHAPES[shard_name], D))
    _MM[shard_name] = mm
    return mm

def _process_video(args):
    """Load one video's tokens once; write to all shards that need it, vectorized."""
    vid, data_root, routes_for_vid, delta_file = args
    global imported_torch
    if not imported_torch:
        import torch  # noqa: F401
        imported_torch = True

    # load tokens
    tpath = Path(data_root) / str(vid) / delta_file
    if not tpath.exists():
        return (vid, "MISS", 0, [])
    obj = safe_torch_load(tpath, map_location="cpu")
    t5 = obj if hasattr(obj, "ndim") and getattr(obj, "ndim", None) == 5 else find_tensor_5d(obj, D_expected=D)
    if t5 is None:
        return (vid, "BAD", 0, [])

    # normalize + dtype tensors for vectorized gather
    import torch
    arr = normalize_t5(t5)  # [T,F,H,W,D] on CPU
    TD = torch.float16 if _DTYPE == "fp16" else torch.float32

    total_written = 0
    wrote_to = []  # for debug list of shards touched

    for shard_name, lst in routes_for_vid.items():
        # unpack lists of indices for vectorized gather
        if not lst: continue
        rows_idx  = torch.tensor([x[0] for x in lst], dtype=torch.long)
        ts        = torch.tensor([x[1] for x in lst], dtype=torch.long)
        fs        = torch.tensor([x[2] for x in lst], dtype=torch.long)
        hs        = torch.tensor([x[3] for x in lst], dtype=torch.long)
        ws        = torch.tensor([x[4] for x in lst], dtype=torch.long)

        # gather in one shot: (#rows_for_this_video, D)
        batch = arr[ts, fs, hs, ws].to(TD).numpy()

        # write to final shard positions in one shot
        mm = _open_mmap(shard_name)
        mm[rows_idx.numpy(), :] = batch
        total_written += batch.shape[0]
        wrote_to.append(shard_name)

    # flush once per video
    for mm in _MM.values():
        mm.flush()

    return (vid, "OK", total_written, wrote_to)

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser("Materialize MANY shards in ONE PASS over videos (fast, vectorized).")
    ap.add_argument("--mani_dir", type=str, required=True)
    ap.add_argument("--shard_nums", type=str, required=True, help='e.g. "5-10" or "1,3,7-9"')
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--dtype", choices=["fp32","fp16"], default="fp32")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--jobs", type=int, default=6, help="parallel videos")
    ap.add_argument("--progress_every", type=int, default=50)
    ap.add_argument("--show_last", type=int, default=10, help="show last N processed video IDs in progress logs")
    ap.add_argument("--delta_file", type=str, default="group03_deltas.pt",
                help="Delta/tokens file name inside each video dir (e.g. group10_deltas.pt)")

    args = ap.parse_args()

    mani_dir = Path(args.mani_dir)
    out_dir  = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # 1) parse shard list
    shard_ids = parse_shard_nums(args.shard_nums)
    if not shard_ids:
        log("[ERR] shard list is empty"); sys.exit(1)
    log(f">>> One-pass build for shards: {shard_ids} | dtype={args.dtype} | jobs={args.jobs}")

    # 2) read manifests and build routing maps
    shard_info, per_shard_rows, per_video_routes = build_routing(mani_dir, shard_ids)

    # 3) pre-create data files + index files once (preserve manifest order)
    dtype_suffix = "fp32" if args.dtype == "fp32" else "fp16"
    dtype_np = np.float32 if args.dtype == "fp32" else np.float16

    shard_shapes = {}
    for shard_name, rows in per_shard_rows.items():
        n = len(rows)
        shard_shapes[shard_name] = n
        data_path = out_dir / f"{shard_name}.data.{dtype_suffix}.npy"
        idx_csv   = out_dir / f"{shard_name}.index.csv"
        idx_parq  = out_dir / f"{shard_name}.index.parquet"
        summ_json = out_dir / f"{shard_name}.summary.json"
        if data_path.exists() and not args.overwrite:
            log(f"[SKIP] {shard_name} exists; use --overwrite to rebuild")
        else:

            log(f"[INIT] {shard_name}: Pre-creating data file (size: {n}x{D}) with np.save.")
            temp_zero_array = np.zeros((n, D), dtype=dtype_np)
            np.save(data_path, temp_zero_array, allow_pickle=False)
            del temp_zero_array

            mm = np.memmap(data_path, dtype=dtype_np, mode="r+", shape=(n, D))
            del mm  

        # write index files now (manifest order 0..n-1)
        idx_rows = [dict(row=i, video_id=rows[i][0], t=rows[i][1], frame=rows[i][2], h=rows[i][3], w=rows[i][4]) for i in range(n)]
        with open(idx_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["row","video_id","t","frame","h","w"])
            for r in idx_rows: w.writerow([r["row"], r["video_id"], r["t"], r["frame"], r["h"], r["w"]])
        try:
            import pandas as pd
            pd.DataFrame(idx_rows).to_parquet(idx_parq, index=False)
        except Exception:
            pass

        log(f"[INIT] {shard_name}: data ready, index written (rows={n})")

    # 4) plan videos and show a peek
    all_videos = sorted(per_video_routes.keys())
    log(f">>> Total videos to scan once: {len(all_videos)}")
    head = all_videos[:min(10, len(all_videos))]
    log(f"[PEEK] first videos: {head}")

    # 5) multiprocessing over videos
    from multiprocessing import Pool
    start = time.time()
    done = 0
    last = deque(maxlen=max(3, args.show_last))

    # pack init for workers
    init_pack = dict(shard_shapes=shard_shapes, out_dir=str(out_dir), dtype=dtype_suffix)

    def _iter_jobs():
        for vid in all_videos:
            yield (vid, args.data_root, per_video_routes[vid], args.delta_file)

    log(f">>> Spawning {args.jobs} workers")
    with Pool(processes=args.jobs, initializer=_worker_init, initargs=(init_pack,)) as pool:
        for vid, status, wrote, wrote_to in pool.imap_unordered(_process_video, _iter_jobs(), chunksize=1):
            done += 1
            last.append((vid, status, wrote))
            if (done % args.progress_every) == 0 or done == len(all_videos):
                elapsed = time.time() - start
                last_str = ", ".join([f"{v}:{s}(+{w})" for (v,s,w) in list(last)])
                log(f"[PROGRESS] {done}/{len(all_videos)} videos | last: [{last_str}] | {elapsed/60:.1f} min")

    # 6) summaries per shard
    for shard_name, rows in per_shard_rows.items():
        data_path = out_dir / f"{shard_name}.data.{dtype_suffix}.npy"
        bytes_est = len(rows) * D * np.dtype(dtype_np).itemsize
        summary = dict(
            name=shard_name,
            num_tokens=len(rows),
            bytes=bytes_est,
            gb=bytes_est/(1024**3),
            dtype=str(dtype_np),
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            manifests_dir=str(mani_dir.resolve()),
        )
        (out_dir / f"{shard_name}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        log(f"[DONE] {shard_name}: tokens={len(rows)}, size≈{summary['gb']:.2f} GB")

    log(f">>> Finished ALL in {(time.time()-start)/60:.1f} min")

if __name__ == "__main__":
    main()

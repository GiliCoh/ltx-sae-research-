#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, json, math, time, csv, random, argparse
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Tuple, Iterable, Dict

# ===================== DEFAULTS =====================
DATA_ROOT = Path("/cs/azencot_fsas/LTX-dateset-13b")
JSON_PATH = Path("/home/gilio/LTX-Video/make_video/labeled_scenes_new_8.json")
OUT_DIR   = Path("/cs/azencot_fsas/LTX-dateset-13b-shardssf")

# Geometry 
T, F, H, W, D = 7, 11, 22, 38, 4096

# Train sampling:(t,frame)
TRAIN_PATCHES_PER_FRAME = 122   # 

# Test ratios (token-level, per-video)
PCT_TEST_ALLT   = 0.01
PCT_TEST_TLAST  = 0.01
PCT_TEST_TFIRST = 0.01

# Train shards (videos per shard)
VIDEOS_PER_TRAIN_SHARD = 60   # ≈6GB  (FP16)
DTYPE_BYTES = 2               # FP16

# Seeds
SEED_ALLT, SEED_TLAST, SEED_TFIRST, SEED_TRAIN = 1234, 2345, 3456, 4567
# ====================================================

def log(msg: str, fh=None):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line)
    if fh:
        fh.write(line + "\n")
        fh.flush()

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def write_csv(path: Path, header, rows):
    ensure_dir(path.parent)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)

def try_write_parquet(path: Path, rows_as_dicts: List[dict]) -> bool:
    try:
        import pandas as pd
        df = pd.DataFrame(rows_as_dicts)
        df.to_parquet(path, index=False)
        return True
    except Exception:
        return False

# ----------------- scan dataset -----------------
def iter_video_ids(root: Path) -> Iterable[int]:
    for d in sorted(root.iterdir(), key=lambda x: int(x.name) if x.name.isdigit() else 10**9):
        if d.is_dir() and d.name.isdigit():
            yield int(d.name)

def build_video_index(data_root: Path, labels_json: Path) -> Dict[int, dict]:
    labels = load_json(labels_json)
    by_id = {int(x["id"]): x for x in labels}
    meta = {}
    for vid in iter_video_ids(data_root):
        rec = by_id.get(vid, {})
        meta[vid] = dict(
            dir=str(data_root / str(vid)),
            labels_static=rec.get("labels_static", []),
            labels_dynamic=rec.get("labels_dynamic", []),
            env=rec.get("environment_en", None),
        )
    return meta

# ---------- helpers: load/normalize tokens ----------
def _find_tensor_in_obj(obj, D_expected=4096):
    """מוצא טנסור 5D עם ממד D_expected בתוך dict/struct של torch.load."""
    import torch
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 5 and D_expected in list(obj.shape):
            return obj
        return None
    if isinstance(obj, dict):
        for _k, v in obj.items():
            t = _find_tensor_in_obj(v, D_expected=D_expected)
            if t is not None:
                return t
    if isinstance(obj, (list, tuple)):
        for v in obj:
            t = _find_tensor_in_obj(v, D_expected=D_expected)
            if t is not None:
                return t
    return None

def _normalize_tokens_tensor(t, T=7, F=11, H=22, W=38, D=4096):
    """מיישר טנסור 5D לצורה [T,F,H,W,D] ע״י פרמוטציה לפי הגדלים הידועים."""
    import itertools, torch
    assert t.ndim == 5, f"tokens tensor must be 5D, got {t.ndim}D shape={tuple(t.shape)}"
    sizes = list(t.shape)
    if D not in sizes:
        raise ValueError(f"Cannot find D={D} in shape {tuple(sizes)}")
    d_idx = sizes.index(D)
    idxs = [i for i in range(5) if i != d_idx]
    for cand in itertools.permutations(idxs, 4):
        a,b,c,dv = [sizes[i] for i in cand]
        if sorted([a,b,c,dv]) == sorted([T,F,H,W]):
            full_perm = [cand[0], cand[1], cand[2], cand[3], d_idx]
            return t.permute(*full_perm).contiguous()
    raise ValueError(f"Could not map dims to [T,F,H,W] from shape {tuple(sizes)}")

# -------- Uniform random over H×W (no grid, no blue-noise) --------
def sample_k_hw_uniform_random(K: int, rng: random.Random, exclude: set) -> List[Tuple[int,int]]:
    """דגימת K נקודות (h,w) אחידה ללא החזרה מכל H×W, עם פסילות מ-exclude."""
    pool = [(h,w) for h in range(H) for w in range(W) if (h,w) not in exclude]
    n = len(pool)
    if n <= 0 or K <= 0:
        return []
    if K >= n:
        rng.shuffle(pool)
        return pool
    return rng.sample(pool, K)

# ----------------- sampling -----------------
def sample_test_for_video(vid: int, rng_allt, rng_tlast, rng_tfirst):
    n_allt   = max(1, round(PCT_TEST_ALLT   * H * W))
    n_tlast  = max(1, round(PCT_TEST_TLAST  * H * W))
    n_tfirst = max(1, round(PCT_TEST_TFIRST * H * W))
    used = set()
    allt, tlast, tfirst = [], [], []

    # ALL timesteps
    for t in range(T):
        for f in range(F):
            picks = sample_k_hw_uniform_random(n_allt, rng_allt, exclude=set())
            for (h,w) in picks:
                tok = (vid,t,f,h,w)
                if tok not in used:
                    used.add(tok); allt.append(tok)

    # Tlast
    for f in range(F):
        picks = sample_k_hw_uniform_random(n_tlast, rng_tlast, exclude=set())
        for (h,w) in picks:
            tok = (vid, T-1, f, h, w)
            if tok not in used:
                used.add(tok); tlast.append(tok)

    # Tfirst
    for f in range(F):
        picks = sample_k_hw_uniform_random(n_tfirst, rng_tfirst, exclude=set())
        for (h,w) in picks:
            tok = (vid, 0, f, h, w)
            if tok not in used:
                used.add(tok); tfirst.append(tok)

    return allt, tlast, tfirst

def sample_train_for_video(vid: int, excluded_tokens: set, rng: random.Random):
    K = TRAIN_PATCHES_PER_FRAME
    toks = []
    for t in range(T):
        for f in range(F):
            ex_hw = {(h,w) for (_vid,_t,_f,h,w) in excluded_tokens if _vid==vid and _t==t and _f==f}
            picks = sample_k_hw_uniform_random(K, rng, exclude=ex_hw)
            for (h,w) in picks:
                toks.append((vid,t,f,h,w))
    return toks

# --------------- train grouping ---------------
def group_train_videos(video_ids: List[int], per_shard: int = VIDEOS_PER_TRAIN_SHARD) -> List[List[int]]:
    shards, cur = [], []
    for vid in video_ids:
        cur.append(vid)
        if len(cur) >= per_shard:
            shards.append(cur); cur=[]
    if cur: shards.append(cur)
    return shards

# ----------- write physical shard ------------
def write_physical_shard(out_dir: Path, shard_name: str, tokens: List[Tuple[int,int,int,int,int]],
                         meta: Dict[int,dict], overwrite=False, logf=None):
    """
    tokens: [(vid,t,f,h,w), ...]
    Outputs:
      - {shard_name}.data.fp16.npy
      - {shard_name}.index.csv (+ .parquet אם אפשר)
      - {shard_name}.summary.json
      - sanity/labels (CSV + PNG)
    """
    ensure_dir(out_dir)
    data_path = out_dir / f"{shard_name}.data.fp16.npy"
    idx_csv   = out_dir / f"{shard_name}.index.csv"
    idx_parq  = out_dir / f"{shard_name}.index.parquet"

    if (data_path.exists() or idx_csv.exists() or idx_parq.exists()) and not overwrite:
        log(f"[SKIP] {shard_name} exists (use --overwrite)", logf)
        return

    import numpy as np, torch
    n = len(tokens)
    if n == 0:
        log(f"[WARN] {shard_name}: no tokens to write", logf); return
    fp = np.memmap(data_path, dtype=np.float16, mode="w+", shape=(n, D))

    # group by video
    per_vid = defaultdict(list)
    for row, (vid,t,f,h,w) in enumerate(tokens):
        per_vid[vid].append((row,t,f,h,w))

    wrote = 0
    for vid, items in per_vid.items():
        vdir = Path(meta[vid]["dir"])
        tpath = vdir / "tokens.pt"
        if not tpath.exists():
            log(f"[MISS] tokens.pt missing for video {vid}", logf)
            continue

        obj = torch.load(str(tpath), map_location="cpu")
        # מצא טנסור 5D ונרמל ל-[T,F,H,W,D]
        if isinstance(obj, torch.Tensor):
            t5 = obj
        else:
            t5 = _find_tensor_in_obj(obj, D_expected=D)
            if t5 is None:
                raise ValueError(f"tokens.pt for video {vid} does not contain a 5D tensor with D={D}")
        try:
            arr = _normalize_tokens_tensor(t5, T=T, F=F, H=H, W=W, D=D)
        except Exception as e:
            raise ValueError(f"Failed to normalize tokens for video {vid}: {e}")

        for (row,t,f,h,w) in items:
            vec = arr[t, f, h, w]  # [D]
            if vec.dtype != torch.float16:
                vec = vec.to(torch.float16)
            fp[row, :] = vec.numpy()
            wrote += 1

    fp.flush()

    # index + stats
    idx_rows, vids_set = [], set()
    frames_hist, t_hist = Counter(), Counter()
    hw_counts = [[0]*W for _ in range(H)]
    for row, (vid,t,f,h,w) in enumerate(tokens):
        idx_rows.append(dict(row=row, video_id=vid, t=t, frame=f, h=h, w=w, video_dir=meta[vid]["dir"]))
        vids_set.add(vid)
        frames_hist[f]+=1; t_hist[t]+=1; hw_counts[h][w]+=1

    write_csv(idx_csv, ["row","video_id","t","frame","h","w","video_dir"],
              [[r["row"],r["video_id"],r["t"],r["frame"],r["h"],r["w"],r["video_dir"]] for r in idx_rows])
    if try_write_parquet(idx_parq, idx_rows):
        log(f"[OK] wrote {idx_parq.name}", logf)
    else:
        log(f"[OK] wrote {idx_csv.name} (parquet unavailable)", logf)

    bytes_est = wrote * D * DTYPE_BYTES
    summary = dict(name=shard_name, num_tokens=wrote, num_videos=len(vids_set),
                   bytes_est=bytes_est, gb_est=bytes_est/(1024**3))
    with open(out_dir / f"{shard_name}.summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # sanity/labels CSV
    heat_rows = [[h,w,hw_counts[h][w]] for h in range(H) for w in range(W)]
    write_csv(out_dir / f"{shard_name}.heatmap_hw.csv", ["h","w","count"], heat_rows)
    write_csv(out_dir / f"{shard_name}.frames_hist.csv", ["frame","count"],
              [[k, frames_hist[k]] for k in sorted(frames_hist)])
    write_csv(out_dir / f"{shard_name}.timesteps_hist.csv", ["timestep","count"],
              [[k, t_hist[k]] for k in sorted(t_hist)])

    c_static, c_dynamic, c_env = Counter(), Counter(), Counter()
    for vid in vids_set:
        for s in meta[vid]["labels_static"]:  c_static[s]+=1
        for d in meta[vid]["labels_dynamic"]: c_dynamic[d]+=1
        if meta[vid]["env"] is not None: c_env[meta[vid]["env"]]+=1
    write_csv(out_dir / f"{shard_name}.labels_static.csv", ["label","count"], sorted(c_static.items()))
    write_csv(out_dir / f"{shard_name}.labels_dynamic.csv", ["label","count"], sorted(c_dynamic.items()))
    write_csv(out_dir / f"{shard_name}.environment.csv", ["env","count"], sorted(c_env.items()))

    # plots (optional)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        arr = np.array(hw_counts)
        plt.figure(); plt.imshow(arr, origin="upper", aspect="auto"); plt.colorbar()
        plt.title(f"{shard_name}: HxW heatmap"); plt.tight_layout()
        plt.savefig(out_dir / f"{shard_name}.heatmap_hw.png", dpi=180); plt.close()

        xs = sorted(frames_hist.keys()); ys = [frames_hist[x] for x in xs]
        plt.figure(); plt.bar(xs, ys); plt.title(f"{shard_name}: frames 0..10")
        plt.xlabel("frame"); plt.ylabel("#tokens"); plt.tight_layout()
        plt.savefig(out_dir / f"{shard_name}.frames_hist.png", dpi=180); plt.close()

        xs = sorted(t_hist.keys()); ys = [t_hist[x] for x in xs]
        plt.figure(); plt.bar(xs, ys); plt.title(f"{shard_name}: timesteps 0..6")
        plt.xlabel("timestep"); plt.ylabel("#tokens"); plt.tight_layout()
        plt.savefig(out_dir / f"{shard_name}.timesteps_hist.png", dpi=180); plt.close()
    except Exception:
        pass

    log(f"[DONE] {shard_name}: wrote {wrote} tokens (~{bytes_est/(1024**3):.2f} GB)", logf)

# -------------- only_shards parsing --------------
def parse_only_shards(spec: str, train_shard_count: int):
    sel = dict(train=[], test=[])
    if not spec:
        sel["train"] = list(range(1, train_shard_count+1))
        sel["test"]  = ["allT","tlast","tfirst"]
        return sel
    parts = [p.strip() for p in spec.split(";") if p.strip()]
    for p in parts:
        if p.startswith("train:"):
            body = p[len("train:"):]
            idxs = []
            for seg in body.split(","):
                seg = seg.strip()
                if not seg: continue
                if "-" in seg:
                    a,b = seg.split("-",1); a=int(a); b=int(b)
                    idxs.extend(list(range(a,b+1)))
                else:
                    idxs.append(int(seg))
            sel["train"] = sorted(set([i for i in idxs if 1 <= i <= train_shard_count]))
        elif p.startswith("test:"):
            body = p[len("test:"):]
            if body == "all":
                sel["test"] = ["allT","tlast","tfirst"]
            else:
                allowed = {"allT","tlast","tfirst"}
                chosen = [x.strip() for x in body.split(",") if x.strip() in allowed]
                order = {"allT":0, "tlast":1, "tfirst":2}
                sel["test"] = sorted(set(chosen), key=lambda x: order[x])
    return sel

# -------- overall TRAIN aggregate stats --------
def write_overall_train_stats(out_dir: Path, logf=None):
    """סטטיסטיקות מצטברות לכל ה-train שנבנו: H×W, frames, timesteps (+PNG אם אפשר)."""
    import numpy as np
    parqs = sorted(out_dir.glob("train_*.index.parquet"))
    csvs  = sorted(out_dir.glob("train_*.index.csv")) if not parqs else []
    if not parqs and not csvs:
        log("No train index files found for overall stats; skipping.", logf); return

    hw_counts = np.zeros((H, W), dtype=np.int64)
    frames_hist = Counter(); t_hist = Counter()

    def _add_row(h, w, f, t):
        if 0 <= h < H and 0 <= w < W:
            hw_counts[h, w] += 1
        frames_hist[int(f)] += 1; t_hist[int(t)] += 1

    if parqs:
        try:
            import pandas as pd
            for p in parqs:
                df = pd.read_parquet(p, columns=["h","w","frame","t"])
                for h, w, f, t in df.itertuples(index=False):
                    _add_row(int(h), int(w), int(f), int(t))
        except Exception as e:
            log(f"[WARN] failed reading parquet; falling back to CSV. err={e}", logf)
            parqs = []
    if not parqs and csvs:
        for p in csvs:
            with open(p, "r", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    _add_row(int(row["h"]), int(row["w"]), int(row["frame"]), int(row["t"]))

    heat_rows = [[h,w,int(hw_counts[h,w])] for h in range(H) for w in range(W)]
    write_csv(out_dir / "train_overall.heatmap_hw.csv", ["h","w","count"], heat_rows)
    write_csv(out_dir / "train_overall.frames_hist.csv", ["frame","count"],
              [[k, frames_hist[k]] for k in sorted(frames_hist)])
    write_csv(out_dir / "train_overall.timesteps_hist.csv", ["timestep","count"],
              [[k, t_hist[k]] for k in sorted(t_hist)])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # heatmap
        import numpy as np
        plt.figure(); plt.imshow(hw_counts, origin="upper", aspect="auto"); plt.colorbar()
        plt.title("TRAIN overall: H×W heatmap"); plt.tight_layout()
        plt.savefig(out_dir / "train_overall.heatmap_hw.png", dpi=180); plt.close()

        # frames
        xs = sorted(frames_hist.keys()); ys = [frames_hist[x] for x in xs]
        plt.figure(); plt.bar(xs, ys); plt.title("TRAIN overall: frames 0..10")
        plt.xlabel("frame"); plt.ylabel("#tokens"); plt.tight_layout()
        plt.savefig(out_dir / "train_overall.frames_hist.png", dpi=180); plt.close()

        # timesteps
        xs = sorted(t_hist.keys()); ys = [t_hist[x] for x in xs]
        plt.figure(); plt.bar(xs, ys); plt.title("TRAIN overall: timesteps 0..6")
        plt.xlabel("timestep"); plt.ylabel("#tokens"); plt.tight_layout()
        plt.savefig(out_dir / "train_overall.timesteps_hist.png", dpi=180); plt.close()
    except Exception:
        pass

    log("[OK] wrote TRAIN overall stats (heatmap/hists).", logf)

# ======================= MAIN ======================
def main():
    ap = argparse.ArgumentParser("Build physical shards (NPY+index) with uniform random HxW sampling.")
    ap.add_argument("--data_root", type=str, default=str(DATA_ROOT))
    ap.add_argument("--labels_json", type=str, default=str(JSON_PATH))
    ap.add_argument("--out_dir", type=str, default=str(OUT_DIR))
    ap.add_argument("--videos_per_train_shard", type=int, default=VIDEOS_PER_TRAIN_SHARD)
    ap.add_argument("--only_shards", type=str, default="", help='e.g. "train:1-5,8;test:allT,tlast" or "test:all"')
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip existing (default behavior)")
    ap.add_argument("--seed_allt", type=int, default=SEED_ALLT)
    ap.add_argument("--seed_tlast", type=int, default=SEED_TLAST)
    ap.add_argument("--seed_tfirst", type=int, default=SEED_TFIRST)
    ap.add_argument("--seed_train", type=int, default=SEED_TRAIN)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    labels_json = Path(args.labels_json)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    logf = open(out_dir / f"run_{time.strftime('%Y%m%d-%H%M%S')}.log", "w", encoding="utf-8")

    log(f"Scanning videos under: {data_root}", logf)
    meta = build_video_index(data_root, labels_json)
    video_ids = sorted(meta.keys())
    log(f"Found {len(video_ids)} videos.", logf)
    if not video_ids:
        log("[ERR] No videos found — exiting.", logf)
        logf.close(); sys.exit(1)

    # ----- sample tests -----
    rng_allt  = random.Random(args.seed_allt)
    rng_tlast = random.Random(args.seed_tlast)
    rng_tfirst= random.Random(args.seed_tfirst)

    test_allt, test_tlast, test_tfirst = [], [], []
    for i, vid in enumerate(video_ids, 1):
        if i % 100 == 0:
            log(f"Sampling tests: video {i}/{len(video_ids)}", logf)
        allt, tlast, tfirst = sample_test_for_video(vid, rng_allt, rng_tlast, rng_tfirst)
        test_allt.extend(allt); test_tlast.extend(tlast); test_tfirst.extend(tfirst)

    S_allt, S_tlast, S_tfirst = set(test_allt), set(test_tlast), set(test_tfirst)
    if (S_allt & S_tlast) or (S_allt & S_tfirst) or (S_tlast & S_tfirst):
        log("[WARN] overlap detected among test sets (should be 0)", logf)

    # ----- sample train (exclude test tokens) -----
    rng_train = random.Random(args.seed_train)
    train_tokens_by_vid = defaultdict(list)
    for i, vid in enumerate(video_ids, 1):
        if i % 50 == 0:
            log(f"Sampling train: video {i}/{len(video_ids)}", logf)
        excluded = {tok for tok in S_allt if tok[0]==vid} \
                 | {tok for tok in S_tlast if tok[0]==vid} \
                 | {tok for tok in S_tfirst if tok[0]==vid}
        toks = sample_train_for_video(vid, excluded, rng_train)
        train_tokens_by_vid[vid] = toks

    # ----- group train videos to shards -----
    shards_vids = group_train_videos(video_ids, per_shard=args.videos_per_train_shard)
    log(f"Train grouped into {len(shards_vids)} shards (≈{args.videos_per_train_shard} videos/shard).", logf)

    # ----- selection -----
    sel = parse_only_shards(args.only_shards, train_shard_count=len(shards_vids))
    if not sel["train"] and not sel["test"]:
        sel["train"] = list(range(1, len(shards_vids)+1))
        sel["test"]  = ["allT","tlast","tfirst"]
    log(f"Selection -> train: {sel['train']}, test: {sel['test']}", logf)

    # ----- build selected tests -----
    if "allT" in sel["test"]:
        write_physical_shard(out_dir, "test_allT", test_allt, meta, overwrite=args.overwrite, logf=logf)
    if "tlast" in sel["test"]:
        write_physical_shard(out_dir, "test_tlast", test_tlast, meta, overwrite=args.overwrite, logf=logf)
    if "tfirst" in sel["test"]:
        write_physical_shard(out_dir, "test_tfirst", test_tfirst, meta, overwrite=args.overwrite, logf=logf)

    # ----- build selected train shards -----
    for idx in sel["train"]:
        vids = shards_vids[idx-1]
        toks = []
        for vid in vids:
            toks.extend(train_tokens_by_vid[vid])
        write_physical_shard(out_dir, f"train_{idx:03d}", toks, meta, overwrite=args.overwrite, logf=logf)

    # --- TRAIN overall aggregate stats (across all built train shards) ---
    write_overall_train_stats(out_dir, logf=logf)

    # ----- overall summary -----
    c_static, c_dynamic, c_env = Counter(), Counter(), Counter()
    for vid in video_ids:
        for s in meta[vid]["labels_static"]:  c_static[s]+=1
        for d in meta[vid]["labels_dynamic"]: c_dynamic[d]+=1
        if meta[vid]["env"] is not None: c_env[meta[vid]["env"]]+=1
    write_csv(out_dir / "labels_static_overall.csv",  ["label","count"], sorted(c_static.items()))
    write_csv(out_dir / "labels_dynamic_overall.csv", ["label","count"], sorted(c_dynamic.items()))
    write_csv(out_dir / "environment_overall.csv",    ["env","count"],   sorted(c_env.items()))

    overall = {"videos_total": len(video_ids),
               "train_shards_total": len(shards_vids),
               "tests_built": {k: (out_dir / f"test_{k}.data.fp16.npy").exists()
                               for k in ["allT","tlast","tfirst"]}}
    with open(out_dir / "summary_overall.json", "w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)

    log("All done.", logf)
    logf.close()

if __name__ == "__main__":
    main()

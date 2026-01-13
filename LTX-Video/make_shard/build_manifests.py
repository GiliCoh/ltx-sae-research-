#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# build_manifests.py — sampling modes + reuse test manifest (jsonl/parquet/csv) + optional sanity plots.
import argparse, json, sys, math, random
from pathlib import Path
from datetime import datetime

# ---------------------------
# Utils
# ---------------------------
def parse_range(s: str):
    if s is None or s.strip().lower() == "all":
        return "all"
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a,b = part.split("-",1)
            out.update(range(int(a), int(b)+1))
        else:
            out.add(int(part))
    return sorted(out)

def list_video_dirs(data_root: Path, delta_file: str, must_have_tokens=True):
    vids = []
    for p in sorted(data_root.iterdir()):
        if not p.is_dir():
            continue
        if not must_have_tokens:
            vids.append(p.name)
        else:
            if (p / delta_file).exists():
                vids.append(p.name)
    return vids

def pick_frames(F: int, frames_arg, n_frames: int, rng: random.Random):
    if frames_arg == "all":
        return list(range(F))
    if isinstance(frames_arg, list) and len(frames_arg)>0:
        return sorted(set([f for f in frames_arg if 0 <= f < F]))
    n = min(max(1, n_frames), F)
    return sorted(rng.sample(list(range(F)), n))

def pick_timesteps(T: int, t_arg):
    if t_arg == "all":
        return list(range(T))
    if isinstance(t_arg, list) and len(t_arg)>0:
        return sorted(set([t for t in t_arg if 0 <= t < T]))
    return list(range(T))

def sample_patches_uniform(H: int, W: int, frac: float, rng: random.Random):
    total = H*W
    k = total if frac >= 1.0 else max(1, int(round(total*frac)))
    idxs = rng.sample(range(total), k) if k < total else list(range(total))
    for idx in sorted(idxs):
        yield idx // W, idx % W

def sample_patches_gaussian(H: int, W: int, frac: float, sigma_frac: float, rng: random.Random):
    """Sampling without replacement with center bias (Gumbel-top-k over Gaussian weights)."""
    total = H*W
    k = total if frac >= 1.0 else max(1, int(round(total*frac)))
    hc, wc = (H-1)/2.0, (W-1)/2.0
    sigma = max(H, W) * max(1e-6, float(sigma_frac))

    weights = []
    for h in range(H):
        for w in range(W):
            r2 = (h - hc)**2 + (w - wc)**2
            wgt = math.exp(-0.5 * r2 / (sigma**2))
            weights.append(wgt)
    s = sum(weights)
    if s <= 0:
        yield from sample_patches_uniform(H, W, frac, rng); return

    import random as pyrand
    probs = [w/s for w in weights]
    g = []
    for i, p in enumerate(probs):
        p = max(p, 1e-20)
        u = max(1e-12, pyrand.random())
        score = math.log(p) - math.log(-math.log(u))
        g.append((score, i))
    g.sort(reverse=True)
    chosen = sorted([idx for _, idx in g[:k]])
    for idx in chosen:
        yield idx // W, idx % W

def write_jsonl(path: Path, rows, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"__meta__": meta}, ensure_ascii=False) + "\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def round_robin_split(rows, n):
    buckets = [[] for _ in range(n)]
    for i, r in enumerate(rows):
        buckets[i % n].append(r)
    return buckets

def load_test_videos_from_manifest(path: Path):
    """Support JSONL / Parquet / CSV; returns set[str] of video_id."""
    p = str(path).lower()
    vids = set()
    if p.endswith(".jsonl"):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if "__meta__" in obj: 
                    continue
                v = obj.get("video_id", None)
                if v is not None:
                    vids.add(str(v))
        return vids
    try:
        import pandas as pd
    except Exception as e:
        raise RuntimeError(f"Reading {path} requires pandas. Install it or convert to JSONL. Error: {e}")
    if p.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif p.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported test_manifest format: {path}")
    if "video_id" not in df.columns:
        raise ValueError(f"'video_id' column missing in {path}")
    return set(df["video_id"].astype(str).tolist())

def save_sanity_plots(out_png_prefix: Path, rows, H, W, F):
    try:
        import numpy as np
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] Could not import numpy/matplotlib for plots ({e}). Skipping plots.", file=sys.stderr)
        return
    # frames histogram
    frames = [r["frame"] for r in rows]
    if len(frames):
        plt.figure()
        plt.hist(frames, bins=range(0, F+1), rwidth=0.9)
        plt.title("frame histogram"); plt.xlabel("frame"); plt.ylabel("count")
        plt.tight_layout(); plt.savefig(str(out_png_prefix) + "_frames_hist.png"); plt.close()
    # H×W heatmap
    hw = np.zeros((H, W), dtype=np.int64)
    for r in rows:
        hw[r["h"], r["w"]] += 1
    if hw.sum() > 0:
        plt.figure()
        plt.imshow(hw, origin="upper", aspect="auto")
        plt.title("patch heatmap (H×W)"); plt.colorbar()
        plt.tight_layout(); plt.savefig(str(out_png_prefix) + "_hw_heatmap.png"); plt.close()

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Build JSONL manifests (train/test) with uniform/gaussian patch sampling; reuse test set from manifest (jsonl/parquet/csv)."
    )
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", required=True)

    # geometry
    ap.add_argument("--T", type=int, default=7)
    ap.add_argument("--F", type=int, default=11)
    ap.add_argument("--H", type=int, default=22)
    ap.add_argument("--W", type=int, default=38)

    # time/frames selection
    ap.add_argument("--t", default="all", help='e.g. "all" or "0,2,4,6" or "0-3"')
    ap.add_argument("--frames", default="all", help='e.g. "all" or "0,5,9" or "0-3"')
    ap.add_argument("--n-frames", type=int, default=4, help="If --frames not explicit/all, sample this many uniformly")

    # patch sampling
    ap.add_argument("--patch-frac", type=float, default=0.25, help="Fraction of H×W per (t,frame)")
    ap.add_argument("--sampling", choices=["uniform","gaussian"], default="gaussian")
    ap.add_argument("--sigma-frac", type=float, default=0.35, help="Sigma fraction of max(H,W) for gaussian")

    # test reuse / size
    ap.add_argument("--test_manifest", type=str, default=None, help="Reuse EXACT video_ids from existing manifest (jsonl/parquet/csv)")
    ap.add_argument("--num_test_videos", type=int, default=100, help="Used only if --test_manifest is not provided")

    # train shards + prefixes
    ap.add_argument("--train_num_shards", type=int, default=30)
    ap.add_argument("--prefix_train", default="train")
    ap.add_argument("--prefix_test",  default="test")
    ap.add_argument("--train_tmode", choices=["all", "tlast", "tfirst"], default="tlast",
    help="Which timesteps to include in TRAIN: all / tlast / tfirst (default: tlast)")

    # plots
    ap.add_argument("--plots", action="store_true", help="Write sanity plots per manifest")

    # seed
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delta_file", default="group07_deltas.pt",
                help="Which delta/tokens file must exist in each video dir (e.g. group10_deltas.pt)")

    args = ap.parse_args()
    rng = random.Random(args.seed)

    data_root = Path(args.data_root)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # discover videos (must have tokens.pt)
    all_present = list_video_dirs(data_root, args.delta_file, must_have_tokens=True)
    if not all_present:
        print("No videos found with tokens.pt", file=sys.stderr); sys.exit(2)
    present_set = set(all_present)

    # choose TEST
    if args.test_manifest:
        test_vids = sorted([v for v in load_test_videos_from_manifest(Path(args.test_manifest)) if v in present_set])
        if not test_vids:
            print("[ERR] No valid test videos after filtering by disk presence.", file=sys.stderr); sys.exit(3)
    else:
        n = min(args.num_test_videos, len(all_present))
        test_vids = sorted(rng.sample(all_present, n))
    train_vids = sorted([v for v in all_present if v not in set(test_vids)])

    print(f"Present videos: {len(all_present)} | TEST: {len(test_vids)} | TRAIN: {len(train_vids)}")

    # selections
    T,F,H,W = args.T, args.F, args.H, args.W
    t_sel = parse_range(args.t)
    f_sel_raw = parse_range(args.frames)

    def frames_for_video():
        return pick_frames(F, f_sel_raw, args.n_frames, rng)
    def timesteps_for_video():
        return pick_timesteps(T, t_sel)
    def patch_sampler():
        if args.sampling == "uniform":
            return lambda: sample_patches_uniform(H, W, args.patch_frac, rng)
        else:
            return lambda: sample_patches_gaussian(H, W, args.patch_frac, args.sigma_frac, rng)

    def build_rows(video_ids, t_mode: str):
        """t_mode: 'all' / 'tfirst' / 'tlast'"""
        rows = []
        for v in video_ids:
            t_list = timesteps_for_video()
            if not t_list: continue
            if t_mode == "tfirst": t_list = [min(t_list)]
            elif t_mode == "tlast": t_list = [max(t_list)]
            f_list = frames_for_video()
            psamp = patch_sampler()
            for t in t_list:
                for f in f_list:
                    for h,w in psamp():
                        rows.append({"video_id": v, "t": int(t), "frame": int(f), "h": int(h), "w": int(w)})
        rng.shuffle(rows)
        return rows

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_base = {
        "created_at": timestamp,
        "data_root": str(data_root),
        "geom": {"T": T, "F": F, "H": H, "W": W, "D": 4096},
        "selection": {
            "t": args.t, "frames": args.frames, "n_frames": args.n_frames,
            "patch_frac": args.patch_frac, "sampling": args.sampling, "sigma_frac": args.sigma_frac,
            "seed": args.seed
        }
    }

    # TEST manifests
    test_all_rows    = build_rows(test_vids, "all")
    test_tlast_rows  = build_rows(test_vids, "tlast")
    test_tfirst_rows = build_rows(test_vids, "tfirst")
    for name, rows in [("allT", test_all_rows), ("tlast", test_tlast_rows), ("tfirst", test_tfirst_rows)]:
        meta = dict(meta_base); meta.update({"split":"test", "variant": name, "n_rows": len(rows), "n_videos": len(test_vids)})
        outp = out_dir / f"{args.prefix_test}_{name}.index.jsonl"
        write_jsonl(outp, rows, meta)
        print(f"Wrote {outp} rows={len(rows)} videos={len(test_vids)}")
        if args.plots:
            save_sanity_plots(outp.with_suffix(""), rows, H, W, F)

    # TRAIN manifests (split into shards)
    train_rows = build_rows(train_vids, args.train_tmode)
    n_shards = max(1, int(args.train_num_shards))
    buckets = round_robin_split(train_rows, n_shards)
    for i, bucket in enumerate(buckets, start=1):
        meta = dict(meta_base); meta.update({"split":"train", "shard_index": i, "n_rows": len(bucket), "n_videos": len(train_vids)})
        outp = out_dir / f"{args.prefix_train}_{i:03d}.index.jsonl"
        write_jsonl(outp, bucket, meta)
        print(f"Wrote {outp} rows={len(bucket)} videos={len(train_vids)}")
        if args.plots:
            save_sanity_plots(outp.with_suffix(""), bucket, H, W, F)

    # summary
    summary = {
        "present_videos": len(all_present),
        "train_tmode": args.train_tmode,
        "test_videos": len(test_vids),
        "train_videos": len(train_vids),
        "train_rows_total": len(train_rows),
        "test_rows_allT": len(test_all_rows),
        "test_rows_tlast": len(test_tlast_rows),
        "test_rows_tfirst": len(test_tfirst_rows),
        "args": vars(args),
        "timestamp": timestamp,
    }
    with (out_dir/"summary_manifests.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Done.")

if __name__ == "__main__":
    main()

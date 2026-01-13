#!/usr/bin/env python3
import os, sys, json, csv, argparse, random
from glob import glob
from pathlib import Path
import numpy as np
import torch

# למנוע בזבוז ליבות BLAS בתוך workers
torch.set_num_threads(1)

# ציור גרפים ללא GUI
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- Utils ----------
def pick_token_key(obj, preferred_key=None):
    if isinstance(obj, dict):
        if preferred_key and preferred_key in obj:
            return preferred_key
        for k in ("tokens", "token", "token_avg", "z"):
            if k in obj:
                return k
    return None

def allocate_per_frame(total, n_frames):
    base = total // n_frames
    rem = total % n_frames
    counts = [base] * n_frames
    for i in range(rem):
        counts[i] += 1
    return counts

def gaussian_weights_hw(H, W, sigma_h=None, sigma_w=None):
    if sigma_h is None: sigma_h = 0.25 * H
    if sigma_w is None: sigma_w = 0.25 * W
    y = np.arange(H, dtype=np.float32)
    x = np.arange(W, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    mu_h, mu_w = (H - 1)/2.0, (W - 1)/2.0
    ww = np.exp(-0.5 * (((yy - mu_h)/sigma_h)**2 + ((xx - mu_w)/sigma_w)**2))
    ww = ww / ww.sum()
    return ww.reshape(-1)

def sample_patches_gaussian_no_replace(H, W, K, weights_vec, rng):
    if K <= 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)
    K = min(K, H*W)
    flat_idx = rng.choice(H * W, size=K, replace=False, p=weights_vec)
    h = (flat_idx // W).astype(np.int32)
    w = (flat_idx %  W).astype(np.int32)
    return h, w

def save_bar_and_csv(counts_dict, png_full, png_top, csv_path, title, top_n=30):
    items = sorted(counts_dict.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k,_ in items]
    values = [v for _,v in items]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["label", "videos_count"])
        for k, v in items: w.writerow([k, v])

    if labels:
        plt.figure(figsize=(10, max(3, 0.35*len(labels))))
        y = np.arange(len(labels))
        plt.barh(y, values)
        plt.yticks(y, labels)
        plt.xlabel("Videos count")
        plt.title(f"{title} (All)")
        plt.tight_layout()
        plt.savefig(png_full, dpi=150); plt.close()

    if len(items) > top_n:
        labels_top = labels[:top_n]
        values_top = values[:top_n]
        plt.figure(figsize=(10, max(3, 0.35*len(labels_top))))
        y = np.arange(len(labels_top))
        plt.barh(y, values_top)
        plt.yticks(y, labels_top)
        plt.xlabel("Videos count")
        plt.title(f"{title} (Top {top_n})")
        plt.tight_layout()
        plt.savefig(png_top, dpi=150); plt.close()

def normalize_to_FHWD(z_5d: torch.Tensor, expect_D: int = 4096):
    """החזר תמיד [F,H,W,D] עבור t אחרון. מזהה [T,F,H,W,D] או [T,D,F,H,W], וב־fallback מסדר לפי D הכי גדול/מצופה."""
    assert isinstance(z_5d, torch.Tensor) and z_5d.ndim == 5
    last = z_5d[-1]  # 4D

    if last.shape[-1] == expect_D:
        return last.contiguous()                          # [F,H,W,D]
    if z_5d.shape[1] == expect_D:
        return last.permute(1, 2, 3, 0).contiguous()     # [D,F,H,W] -> [F,H,W,D]

    dims = list(last.shape)
    if expect_D in dims: d_axis = dims.index(expect_D)
    else: d_axis = int(np.argmax(dims))

    axes = [0,1,2,3]
    axes.remove(d_axis)
    axes.append(d_axis)
    return last.permute(*axes).contiguous()               # -> [F,H,W,D]

# ---------- Worker ----------
def process_one_video(job):
    vdir, args, dtype_torch = job
    import json, os, torch, numpy as np
    from pathlib import Path

    pt_path = os.path.join(vdir, "tokens.pt")
    if not os.path.isfile(pt_path):
        return {"ok": False, "reason": "missing", "video_dir": vdir}

    video_id = Path(vdir).name
    meta_path = os.path.join(vdir, "metadata.json")
    labels_static, labels_dynamic = [], []
    try:
        if os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                m = json.load(f)
            video_id       = str(m.get("id", video_id))
            labels_static  = m.get("labels_static", []) or []
            labels_dynamic = m.get("labels_dynamic", []) or []
    except Exception:
        pass

    try:
        obj = torch.load(pt_path, map_location="cpu")
    except Exception as e:
        return {"ok": False, "reason": f"load_fail:{e}", "video_dir": vdir}

    if isinstance(obj, dict):
        key = pick_token_key(obj, args.token_key)
        if key is None or not isinstance(obj[key], torch.Tensor):
            return {"ok": False, "reason": "bad_shape:dict_no_tensor", "video_dir": vdir}
        z = obj[key]
    else:
        z = obj

    if not isinstance(z, torch.Tensor) or z.ndim != 5:
        return {"ok": False, "reason": f"bad_shape:{None if not isinstance(z, torch.Tensor) else tuple(z.shape)}", "video_dir": vdir}

    z_last = normalize_to_FHWD(z, expect_D=4096)          # torch [F,H,W,D]
    F, H, W, D = z_last.shape
    z_last = z_last.to(dtype_torch)

    per_frame = allocate_per_frame(args.tokens_per_video, F)
    weights_vec = gaussian_weights_hw(H, W)
    rng = np.random.default_rng(args.seed ^ (hash(str(video_id)) & 0xFFFFFFFF))

    vecs_all = []
    manifest_rows = []
    for f_idx, need in enumerate(per_frame):
        if need <= 0: 
            continue
        h_sel, w_sel = sample_patches_gaussian_no_replace(H, W, need, weights_vec, rng)
        vecs_t = z_last[f_idx, h_sel, w_sel, :]    # torch [need,D]
        vecs = vecs_t.cpu().numpy()                # numpy [need,D]
        vecs_all.append(vecs)

        for hh, ww in zip(h_sel.tolist(), w_sel.tolist()):
            manifest_rows.append({
                "video_id": str(video_id),
                "timestep": int(z.shape[0] - 1),
                "frame_idx": int(f_idx),
                "h": int(hh),
                "w": int(ww)
            })

    if vecs_all:
        return {
            "ok": True,
            "video_dir": vdir,
            "video_id": video_id,
            "labels_static": list(set(labels_static)),
            "labels_dynamic": list(set(labels_dynamic)),
            "X": np.concatenate(vecs_all, axis=0),   # [K,D]
            "manifest": manifest_rows
        }
    else:
        return {"ok": False, "reason": "no_samples", "video_dir": vdir}

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(
        description="Build an eval shard from tokens.pt (layout-agnostic, parallel).",
        allow_abbrev=False
    )
    ap.add_argument("--root", required=True, help="תיקיית האב (כל תיקייה=וידאו)")
    ap.add_argument("--outdir", required=True, help="תיקיית הפלט לשארד")
    ap.add_argument("--tokens-per-video", type=int, default=40)
    ap.add_argument("--token-key", type=str, default=None, help="מפתח אם tokens.pt הוא dict (למשל tokens/token_avg)")
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16","float32"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--print-every", type=int, default=100)
    ap.add_argument("--plot-labels", action="store_true")
    ap.add_argument("--plot-top-n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=0, help="מס' תהליכים במקביל (0 = ללא). מומלץ 8–16 על נוד CPU.")
    args = ap.parse_args()

    np.random.seed(args.seed); random.seed(args.seed); torch.manual_seed(args.seed)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    tokens_path   = outdir / "tokens.npy"
    manifest_path = outdir / "manifest.jsonl"

    static_png_all = outdir / "labels_static_all.png"
    static_png_top = outdir / "labels_static_top.png"
    static_csv     = outdir / "labels_static_counts.csv"
    dyn_png_all    = outdir / "labels_dynamic_all.png"
    dyn_png_top    = outdir / "labels_dynamic_top.png"
    dyn_csv        = outdir / "labels_dynamic_counts.csv"

    video_dirs = sorted(p for p in glob(os.path.join(args.root, "*")) if os.path.isdir(p))
    print(f"[INFO] Found {len(video_dirs)} video dirs under {args.root}", flush=True)

    dtype_np = np.float16 if args.dtype == "float16" else np.float32
    dtype_torch = torch.float16 if args.dtype == "float16" else torch.float32

    jobs = [(vdir, args, dtype_torch) for vdir in video_dirs]
    results = []
    if args.workers and args.workers > 0:
        from multiprocessing import Pool
        with Pool(processes=args.workers) as pool:
            for j, res in enumerate(pool.imap_unordered(process_one_video, jobs), start=1):
                if (j % args.print_every) == 1 or j == len(jobs):
                    print(f"[PROG] {j}/{len(jobs)}", flush=True)
                results.append(res)
    else:
        for j, job in enumerate(jobs, start=1):
            if (j % args.print_every) == 1 or j == len(jobs):
                print(f"[PROG] {j}/{len(jobs)}: {job[0]}", flush=True)
            results.append(process_one_video(job))

    # --- איסוף תוצאות ---
    tokens_list, manifest_rows = [], []
    n_ok = n_bad_shape = n_missing = n_load_fail = 0
    static_counts, dynamic_counts = {}, {}

    for res in results:
        if not res["ok"]:
            r = res["reason"]
            if r.startswith("load_fail"): n_load_fail += 1
            elif r == "missing": n_missing += 1
            else: n_bad_shape += 1
            continue

        X = res["X"]  # numpy [K,D]
        tokens_list.append(X)
        manifest_rows.extend(res["manifest"])

        if args.plot_labels:
            for lb in res.get("labels_static", []):
                static_counts[lb] = static_counts.get(lb, 0) + 1
            for lb in res.get("labels_dynamic", []):
                dynamic_counts[lb] = dynamic_counts.get(lb, 0) + 1
        n_ok += 1

    if not tokens_list:
        print("[ERROR] No tokens collected.", flush=True)
        print(f"[STATS] missing={n_missing} bad_shape={n_bad_shape} load_fail={n_load_fail}", flush=True)
        sys.exit(2)

    # --- כתיבה ---
    arr = np.concatenate(tokens_list, axis=0).astype(dtype_np, copy=False)  # [N_total, D]
    np.save(tokens_path, arr)

    with open(manifest_path, "w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[DONE] videos OK: {n_ok} | tokens.npy: {arr.shape} | manifest rows: {len(manifest_rows)}", flush=True)
    print(f"[SAVE] tokens -> {tokens_path}", flush=True)
    print(f"[SAVE] manifest -> {manifest_path}", flush=True)

    if args.plot_labels:
        save_bar_and_csv(
            static_counts, static_png_all, static_png_top, static_csv,
            title="Static Labels (Videos)", top_n=args.plot_top_n
        )
        save_bar_and_csv(
            dynamic_counts, dyn_png_all, dyn_png_top, dyn_csv,
            title="Dynamic Labels (Videos)", top_n=args.plot_top_n
        )
        print(f"[SAVE] Static labels: {static_png_all}, {static_png_top}, {static_csv}", flush=True)
        print(f"[SAVE] Dynamic labels: {dyn_png_all}, {dyn_png_top}, {dyn_csv}", flush=True)

if __name__ == "__main__":
    main()

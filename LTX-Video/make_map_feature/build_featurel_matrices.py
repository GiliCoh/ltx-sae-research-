import sys
# Ensure paths match your environment
sys.path.append("/home/gilio/sparse_autoencoder")
sys.path.append("/home/gilio/sparse_autoencoder/sparse_autoencoder")

import numpy as np
import torch
import torch.nn.functional as F
import argparse
import csv
import glob
import json
import math
import os
from typing import Dict, List

import matplotlib.pyplot as plt

# Try importing the specific classes. If paths are different, adjust accordingly.
try:
    from sparse_autoencoder.train import FastAutoencoder, open_memmap_shard
except ImportError:
    print("[Warning] Could not import FastAutoencoder from sparse_autoencoder.train")


# ---------- SAE: Load model from checkpoint ----------

def load_sae_from_checkpoint(ckpt_path: str, device: str, override_k: int | None = None):
    """
    Loads FastAutoencoder from the checkpoint saved by train.py.
    Returns: (ae, cfg_dict)
    """
    print(f"[load] Loading checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    if "state_dict" not in ckpt or "cfg" not in ckpt:
        raise ValueError("Checkpoint missing 'state_dict' or 'cfg'.")

    state_dict = ckpt["state_dict"]
    cfg = ckpt["cfg"]

    n_dirs = int(cfg["n_dirs"])
    d_model = int(cfg["d_model"])
    k_train = int(cfg["k"])
    auxk = int(cfg["auxk"]) if cfg.get("use_aux", False) else None
    dead_toks_threshold = int(cfg["dead_toks_threshold"])
    bs = int(cfg["bs"])

    dead_steps_threshold = max(1, dead_toks_threshold // bs)
    k_use = int(override_k) if override_k is not None else k_train

    print(
        f"[load] cfg: n_dirs={n_dirs}, d_model={d_model}, "
        f"k_train={k_train}, k_use={k_use}, auxk={auxk}, "
        f"dead_steps_threshold={dead_steps_threshold}"
    )

    ae = FastAutoencoder(
        n_dirs_local=n_dirs,
        d_model=d_model,
        k=k_use,
        auxk=auxk,
        dead_steps_threshold=dead_steps_threshold,
        comms=None,
    )
    ae.load_state_dict(state_dict, strict=True)
    ae.to(device)
    ae.eval()

    return ae, cfg


@torch.no_grad()
def encode_batch_topk(ae: FastAutoencoder, x_np: np.ndarray, device: str, k: int):
    """
    x_np: numpy array [B, D] (float16/32)
    Returns:
      inds: LongTensor [B, k]
      vals: FloatTensor [B, k] (after ReLU)
    """
    dev = torch.device(device)
    x = torch.from_numpy(x_np).to(dev, non_blocking=True)
    dtype = next(ae.parameters()).dtype
    x = x.to(dtype)

    x_centered = x - ae.pre_bias
    latents_pre = F.linear(x_centered, ae.encoder.weight, ae.latent_bias)

    vals, inds = torch.topk(latents_pre, k=k, dim=-1)
    vals = torch.relu(vals)

    return inds, vals


# ---------- Labels: Read labeled_scenes_new_8.json ----------

def load_labels_json(json_path: str):
    """
    Reads labeled_scenes_new_8.json and builds:
      vid_to_static_ids[video_id] -> [idx1, idx2,...] by static label index
      vid_to_dynamic_ids[video_id] -> [idx]           by dynamic label index
      idx_to_static_label[idx] -> static label name
      idx_to_dynamic_label[idx] -> dynamic label name
    """
    print(f"[labels] Loading labels from: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    static_label_to_idx: Dict[str, int] = {}
    dynamic_label_to_idx: Dict[str, int] = {}

    vid_to_static_ids: Dict[int, List[int]] = {}
    vid_to_dynamic_ids: Dict[int, List[int]] = {}

    for rec in data:
        vid = int(rec["id"])

        # static labels
        static_ids: List[int] = []
        for s in rec.get("labels_static", []) or []:
            if s not in static_label_to_idx:
                static_label_to_idx[s] = len(static_label_to_idx)
            static_ids.append(static_label_to_idx[s])
        vid_to_static_ids[vid] = static_ids

        # dynamic labels
        dynamic_ids: List[int] = []
        for d in rec.get("labels_dynamic", []) or []:
            if d not in dynamic_label_to_idx:
                dynamic_label_to_idx[d] = len(dynamic_label_to_idx)
            dynamic_ids.append(dynamic_label_to_idx[d])
        vid_to_dynamic_ids[vid] = dynamic_ids

    idx_to_static_label = {i: s for s, i in static_label_to_idx.items()}
    idx_to_dynamic_label = {i: s for s, i in dynamic_label_to_idx.items()}

    print(f"[labels] #unique static labels  = {len(idx_to_static_label)}")
    print(f"[labels] #unique dynamic labels = {len(idx_to_dynamic_label)}")

    return (
        vid_to_static_ids,
        vid_to_dynamic_ids,
        idx_to_static_label,
        idx_to_dynamic_label,
    )


# ---------- index.csv: mapping shard -> video_id for each row ----------

def load_video_ids_for_shard(shard_path: str) -> np.ndarray:
    """
    Shard chunk data.fp16.npy -> reads matching index.csv (video_id for each row).
    """
    idx_csv = shard_path.replace(".data.fp16.npy", ".index.csv")
    if not os.path.exists(idx_csv):
        raise FileNotFoundError(f"Index CSV not found for shard: {idx_csv}")

    video_ids: List[int] = []
    with open(idx_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_ids.append(int(row["video_id"]))

    print(f"[index] {os.path.basename(idx_csv)} -> {len(video_ids)} rows")
    return np.array(video_ids, dtype=np.int64)


# ---------- Visualization function with global scale ----------

def save_heatmaps_512_global_scale(mat: np.ndarray,
                                   out_dir: str,
                                   prefix: str,
                                   perc: float = 99.0):
    """
    Saves heatmaps in chunks of 512 features, with one global scale for the entire matrix:
      vmin = 0
      vmax = global percentile (e.g., 99%)
    """
    os.makedirs(out_dir, exist_ok=True)

    # Global vmin/vmax for the entire matrix
    v_min = 0.0
    # If all zeros, avoid percentile failure
    if np.all(mat == 0):
        v_max = 1.0
    else:
        v_max = float(np.percentile(mat, perc))

    n_features_local, n_labels_local = mat.shape
    chunk_size = 512
    n_chunks = math.ceil(n_features_local / chunk_size)

    print(f"[viz] {prefix}: global vmin={v_min}, vmax={v_max} (perc={perc})")

    for i in range(n_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, n_features_local)
        if start >= end:
            continue

        chunk = mat[start:end]

        chunk_vis = np.clip(chunk, v_min, v_max).astype(np.float32)

        plt.figure(figsize=(10, 6))
        im = plt.imshow(chunk_vis, aspect="auto", vmin=v_min, vmax=v_max)
        plt.colorbar(im, label=prefix)
        plt.xlabel("Label index")
        plt.ylabel(f"Feature index ({start}..{end-1})")
        plt.tight_layout()

        fname = f"{prefix}_f{start:05d}-{end-1:05d}.png"
        out_path = os.path.join(out_dir, fname)
        plt.savefig(out_path, dpi=200)
        plt.close()


# ---------- New function: Create summary CSV ----------

def save_summary_csv(matrix: np.ndarray, 
                     labels_list: List[str], 
                     out_path: str, 
                     top_k: int = 10):
    """
    Creates a CSV file with statistics for each feature.
    matrix: [n_features, n_labels] (the Counts matrix)
    labels_list: List of label names corresponding to indices
    """
    print(f"[csv] Generating summary CSV at: {out_path}")
    
    n_features, n_labels = matrix.shape
    
    with open(out_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        # CSV headers
        header = ["feature_id", "total_count", "entropy", "gini"]
        for i in range(1, top_k + 1):
            header.append(f"top_{i}_label")
        writer.writerow(header)
        
        for feat_idx in range(n_features):
            row = matrix[feat_idx] # The row for the current feature
            total_count = float(np.sum(row))
            
            # If the feature is "dead" (never activated in context of labels)
            if total_count == 0:
                csv_row = [feat_idx, 0, 0.0, 0.0] + [""] * top_k
                writer.writerow(csv_row)
                continue
                
            # Calculate probabilities for entropy calculations
            probs = row / total_count
            
            # Calculate Entropy (Shannon Entropy)
            # Use only positive values to avoid log(0)
            nonzero_probs = probs[probs > 0]
            entropy = -np.sum(nonzero_probs * np.log2(nonzero_probs))
            
            # Calculate Gini Impurity = 1 - sum(p^2)
            gini = 1.0 - np.sum(probs ** 2)
            
            # Find Top K Labels
            # Use argsort to get sorted indices
            # [::-1] Reverses the order (largest to smallest)
            sorted_indices = np.argsort(row)[::-1]
            top_indices = sorted_indices[:top_k]
            
            top_labels_str = []
            for idx in top_indices:
                count = row[idx]
                if count > 0:
                    label_name = labels_list[idx]
                    # Format: Name (Count)
                    top_labels_str.append(f"{label_name} ({int(count)})")
                else:
                    top_labels_str.append("")
            
            # Pad if there are fewer than 10 active labels
            while len(top_labels_str) < top_k:
                top_labels_str.append("")
                
            # Write the row
            csv_row = [feat_idx, int(total_count), f"{entropy:.4f}", f"{gini:.4f}"] + top_labels_str
            writer.writerow(csv_row)
            
    print(f"[csv] Done. Saved {n_features} rows.")


# ---------- main: Builds both counts and value sums ----------

def main():
    ap = argparse.ArgumentParser("Build feature-label matrices: counts (+1) AND value sums.")
    ap.add_argument("--checkpoint", type=str, required=True,
                    help="Path to SAE checkpoint (e.g., .../checkpoints/latest.pt)")
    ap.add_argument("--shards_glob", type=str, required=True,
                    help='Glob for train shards, e.g. "/.../train_*.data.fp16.npy"')
    ap.add_argument("--json_labels", type=str, required=True,
                    help="Path to labeled_scenes_new_8.json")
    ap.add_argument("--out_dir", type=str, required=True,
                    help="Output root directory (will contain 'counts' and 'values')")
    ap.add_argument("--top_k", type=int, default=None,
                    help="Top-K to use (default: k from checkpoint cfg)")
    ap.add_argument("--batch_size", type=int, default=8192,
                    help="Batch size per shard chunk")
    ap.add_argument("--device", type=str, default="cuda",
                    help='Device: "cuda" or "cpu"')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    counts_dir = os.path.join(args.out_dir, "counts")
    values_dir = os.path.join(args.out_dir, "values")
    os.makedirs(counts_dir, exist_ok=True)
    os.makedirs(values_dir, exist_ok=True)

    # 1) SAE
    ae, cfg = load_sae_from_checkpoint(args.checkpoint, args.device, override_k=args.top_k)
    k_use = int(args.top_k) if args.top_k is not None else int(cfg["k"])
    n_features = int(cfg["n_dirs"])
    print(f"[info] Using n_features={n_features}, top_k={k_use}")

    # 2) Labels
    (
        vid_to_static_ids,
        vid_to_dynamic_ids,
        idx_to_static_label,
        idx_to_dynamic_label,
    ) = load_labels_json(args.json_labels)

    n_static_labels = len(idx_to_static_label)
    n_dynamic_labels = len(idx_to_dynamic_label)

    # 3) Tensors - both COUNTS and SUMS
    device = torch.device(args.device)

    # counts: int64
    static_counts_flat = torch.zeros(
        n_features * n_static_labels, dtype=torch.int64, device=device
    )
    dynamic_counts_flat = torch.zeros(
        n_features * n_dynamic_labels, dtype=torch.int64, device=device
    )

    # sums: float32
    static_sums_flat = torch.zeros(
        n_features * n_static_labels, dtype=torch.float32, device=device
    )
    dynamic_sums_flat = torch.zeros(
        n_features * n_dynamic_labels, dtype=torch.float32, device=device
    )

    feature_totals = torch.zeros(n_features, dtype=torch.int64, device=device)

    static_label_totals = np.zeros(n_static_labels, dtype=np.int64)
    dynamic_label_totals = np.zeros(n_dynamic_labels, dtype=np.int64)

    total_tokens = 0

    # 4) Shards
    shard_paths = sorted(glob.glob(args.shards_glob))
    if not shard_paths:
        raise FileNotFoundError(f"No shards match pattern: {args.shards_glob}")

    print(f"[info] Found {len(shard_paths)} shards.")

    for shard_idx, shard_path in enumerate(shard_paths):
        print(f"\n[shard {shard_idx+1}/{len(shard_paths)}] {shard_path}")
        d_model = int(cfg["d_model"])
        try:
            arr = open_memmap_shard(
                shard_path,
                d_model=d_model,
                dtype=np.float16,
                mode="r",
            )  # [N, D]
        except Exception as e:
            print(f"Skipping shard {shard_path} due to error: {e}")
            continue

        N, D = arr.shape
        # print(f"[shard] shape={arr.shape}")

        video_ids = load_video_ids_for_shard(shard_path)
        if len(video_ids) != N:
            raise ValueError(
                f"Mismatch rows: shard={N}, index.csv={len(video_ids)} for {shard_path}"
            )

        bs = args.batch_size

        for start in range(0, N, bs):
            end = min(start + bs, N)
            if start >= end:
                break

            batch_np = np.array(arr[start:end])  # [B, D]
            vids_batch = video_ids[start:end]
            B = batch_np.shape[0]

            inds, vals = encode_batch_topk(ae, batch_np, args.device, k=k_use)
            feats = inds       # [B, k]
            v = vals           # [B, k]

            feats_flat = feats.reshape(-1)       # [B*k]
            vals_flat = v.reshape(-1)            # [B*k]
            active_mask = vals_flat > 0          # [B*k]

            # Count how many times a feature was active
            active_feats = feats_flat[active_mask]
            if active_feats.numel() > 0:
                ones_f = torch.ones_like(active_feats, dtype=torch.int64)
                feature_totals.scatter_add_(0, active_feats, ones_f)

            static_main = np.full(B, -1, dtype=np.int64)
            static_second = np.full(B, -1, dtype=np.int64)
            dynamic_main = np.full(B, -1, dtype=np.int64)

            for j in range(B):
                vid = int(vids_batch[j])

                s_ids = vid_to_static_ids.get(vid, [])
                d_ids = vid_to_dynamic_ids.get(vid, [])

                # Static - up to two labels
                if len(s_ids) > 0:
                    static_main[j] = s_ids[0]
                    static_label_totals[s_ids[0]] += 1
                if len(s_ids) > 1:
                    static_second[j] = s_ids[1]
                    static_label_totals[s_ids[1]] += 1

                # Dynamic - at least one
                if len(d_ids) > 0:
                    dynamic_main[j] = d_ids[0]
                    dynamic_label_totals[d_ids[0]] += 1

                total_tokens += 1

            static_main_t = torch.from_numpy(static_main).to(device)
            static_second_t = torch.from_numpy(static_second).to(device)
            dynamic_main_t = torch.from_numpy(dynamic_main).to(device)

            # === COUNTS + SUMS together ===

            # static main
            labels_main_flat = static_main_t.repeat_interleave(k_use)  # [B*k]
            mask_main = active_mask & (labels_main_flat >= 0)
            if mask_main.any():
                f_m = feats_flat[mask_main]
                l_m = labels_main_flat[mask_main]
                idx_m = f_m * n_static_labels + l_m

                # counts
                ones_m = torch.ones_like(idx_m, dtype=torch.int64)
                static_counts_flat.scatter_add_(0, idx_m, ones_m)

                # sums
                vals_m = vals_flat[mask_main].to(torch.float32)
                static_sums_flat.scatter_add_(0, idx_m, vals_m)

            # static second
            labels_second_flat = static_second_t.repeat_interleave(k_use)
            mask_second = active_mask & (labels_second_flat >= 0)
            if mask_second.any():
                f_s = feats_flat[mask_second]
                l_s = labels_second_flat[mask_second]
                idx_s = f_s * n_static_labels + l_s

                ones_s = torch.ones_like(idx_s, dtype=torch.int64)
                static_counts_flat.scatter_add_(0, idx_s, ones_s)

                vals_s = vals_flat[mask_second].to(torch.float32)
                static_sums_flat.scatter_add_(0, idx_s, vals_s)

            # dynamic main
            dyn_flat = dynamic_main_t.repeat_interleave(k_use)
            mask_dyn = active_mask & (dyn_flat >= 0)
            if mask_dyn.any():
                f_d = feats_flat[mask_dyn]
                l_d = dyn_flat[mask_dyn]
                idx_d = f_d * n_dynamic_labels + l_d

                ones_d = torch.ones_like(idx_d, dtype=torch.int64)
                dynamic_counts_flat.scatter_add_(0, idx_d, ones_d)

                vals_d = vals_flat[mask_dyn].to(torch.float32)
                dynamic_sums_flat.scatter_add_(0, idx_d, vals_d)

            print(f"[shard {shard_idx+1}] rows {start}:{end} (B={B}) processed", end="\r", flush=True)

    print(f"\n[summary] Total tokens processed: {total_tokens}")
    # print("[summary] Nonzero feature_totals:", int((feature_totals.cpu().numpy() > 0).sum()), "/", n_features)

    # 5) Download to CPU and save as npy + json

    # reshape
    static_counts = static_counts_flat.view(n_features, n_static_labels).cpu().numpy()
    dynamic_counts = dynamic_counts_flat.view(n_features, n_dynamic_labels).cpu().numpy()
    static_sums = static_sums_flat.view(n_features, n_static_labels).cpu().numpy()
    dynamic_sums = dynamic_sums_flat.view(n_features, n_dynamic_labels).cpu().numpy()
    feature_totals_np = feature_totals.cpu().numpy()

    # --- Save to counts directory ---
    np.save(os.path.join(counts_dir, "static_counts.npy"), static_counts)
    np.save(os.path.join(counts_dir, "dynamic_counts.npy"), dynamic_counts)
    np.save(os.path.join(counts_dir, "feature_totals.npy"), feature_totals_np)
    np.save(os.path.join(counts_dir, "static_label_totals.npy"), static_label_totals)
    np.save(os.path.join(counts_dir, "dynamic_label_totals.npy"), dynamic_label_totals)

    # --- Save to values (sums) directory ---
    np.save(os.path.join(values_dir, "static_sums.npy"), static_sums)
    np.save(os.path.join(values_dir, "dynamic_sums.npy"), dynamic_sums)
    np.save(os.path.join(values_dir, "feature_totals.npy"), feature_totals_np)
    np.save(os.path.join(values_dir, "static_label_totals.npy"), static_label_totals)
    np.save(os.path.join(values_dir, "dynamic_label_totals.npy"), dynamic_label_totals)

    static_labels_list = [idx_to_static_label[i] for i in range(n_static_labels)]
    dynamic_labels_list = [idx_to_dynamic_label[i] for i in range(n_dynamic_labels)]

    for out_subdir in [counts_dir, values_dir]:
        with open(os.path.join(out_subdir, "static_labels.json"), "w", encoding="utf-8") as f:
            json.dump(static_labels_list, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out_subdir, "dynamic_labels.json"), "w", encoding="utf-8") as f:
            json.dump(dynamic_labels_list, f, ensure_ascii=False, indent=2)

    # meta
    meta_counts = dict(
        n_features=n_features,
        n_static_labels=n_static_labels,
        n_dynamic_labels=n_dynamic_labels,
        total_tokens=int(total_tokens),
        value_type="counts_+1",
    )
    with open(os.path.join(counts_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_counts, f, indent=2)

    meta_values = dict(
        n_features=n_features,
        n_static_labels=n_static_labels,
        n_dynamic_labels=n_dynamic_labels,
        total_tokens=int(total_tokens),
        value_type="sum_of_activation_values",
    )
    with open(os.path.join(values_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_values, f, indent=2)
        
    # -------------------------------------------------------------
    # NEW: Create CSV summaries
    # -------------------------------------------------------------
    print("\n[summary] Creating CSV summaries...")
    
    # Static Labels Summary
    save_summary_csv(
        matrix=static_counts,
        labels_list=static_labels_list,
        out_path=os.path.join(counts_dir, "static_summary.csv"),
        top_k=10
    )
    
    # Dynamic Labels Summary
    save_summary_csv(
        matrix=dynamic_counts,
        labels_list=dynamic_labels_list,
        out_path=os.path.join(counts_dir, "dynamic_summary.csv"),
        top_k=10
    )
    # -------------------------------------------------------------

    # --- Visualization: Global scale for each matrix ---
    # counts
    save_heatmaps_512_global_scale(
        static_counts,
        out_dir=os.path.join(counts_dir, "heatmaps_static"),
        prefix="static_counts",
        perc=99.0,
    )
    save_heatmaps_512_global_scale(
        dynamic_counts,
        out_dir=os.path.join(counts_dir, "heatmaps_dynamic"),
        prefix="dynamic_counts",
        perc=99.0,
    )

    # sums
    save_heatmaps_512_global_scale(
        static_sums,
        out_dir=os.path.join(values_dir, "heatmaps_static"),
        prefix="static_sums",
        perc=99.0,
    )
    save_heatmaps_512_global_scale(
        dynamic_sums,
        out_dir=os.path.join(values_dir, "heatmaps_dynamic"),
        prefix="dynamic_sums",
        perc=99.0,
    )

    # --- Optional: W&B (same run, two sets) ---
    try:
        import wandb

        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "sae-feature-label"),
            name=f"feature_label_counts+values_{os.path.basename(args.out_dir)}",
            config=dict(
                n_features=int(n_features),
                n_static_labels=int(n_static_labels),
                n_dynamic_labels=int(n_dynamic_labels),
                total_tokens=int(total_tokens),
                note="contains both counts and activation sums",
            ),
        )
        print("[wandb] run started.")

        art = wandb.Artifact(
            name=f"feature_label_counts_values_{os.path.basename(args.out_dir)}",
            type="feature-label-mats",
        )
        # add counts
        art.add_file(os.path.join(counts_dir, "static_counts.npy"))
        art.add_file(os.path.join(counts_dir, "dynamic_counts.npy"))
        art.add_file(os.path.join(counts_dir, "feature_totals.npy"))
        art.add_file(os.path.join(counts_dir, "static_label_totals.npy"))
        art.add_file(os.path.join(counts_dir, "dynamic_label_totals.npy"))
        art.add_file(os.path.join(counts_dir, "static_labels.json"))
        art.add_file(os.path.join(counts_dir, "dynamic_labels.json"))
        art.add_file(os.path.join(counts_dir, "meta.json"))
        # add values
        art.add_file(os.path.join(values_dir, "static_sums.npy"))
        art.add_file(os.path.join(values_dir, "dynamic_sums.npy"))
        art.add_file(os.path.join(values_dir, "feature_totals.npy"))
        art.add_file(os.path.join(values_dir, "static_label_totals.npy"))
        art.add_file(os.path.join(values_dir, "dynamic_label_totals.npy"))
        art.add_file(os.path.join(values_dir, "static_labels.json"))
        art.add_file(os.path.join(values_dir, "dynamic_labels.json"))
        art.add_file(os.path.join(values_dir, "meta.json"))

        run.log_artifact(art)
        print("[wandb] artifact logged.")

        def build_table_from_matrix(mat: np.ndarray, value_col_name: str):
            f_idx, l_idx = np.where(mat != 0)
            values = mat[f_idx, l_idx]
            rows = [
                [int(f), int(l), float(v)]
                for f, l, v in zip(f_idx, l_idx, values)
            ]
            return wandb.Table(columns=["feature", "label", value_col_name], data=rows)

        static_counts_table = build_table_from_matrix(static_counts, "count")
        dynamic_counts_table = build_table_from_matrix(dynamic_counts, "count")
        static_sums_table = build_table_from_matrix(static_sums, "value_sum")
        dynamic_sums_table = build_table_from_matrix(dynamic_sums, "value_sum")

        run.log({
            "static_feature_label_counts": static_counts_table,
            "dynamic_feature_label_counts": dynamic_counts_table,
            "static_feature_label_sums": static_sums_table,
            "dynamic_feature_label_sums": dynamic_sums_table,
        })
        print("[wandb] tables logged.")

        run.finish()
        print("[wandb] run finished.")

    except ImportError as e:
        print("[viz/wandb] missing dependency (matplotlib or wandb), skipping W&B:", e)
    except Exception as e:
        print("[viz/wandb] failed:", e)


if __name__ == "__main__":
    main()
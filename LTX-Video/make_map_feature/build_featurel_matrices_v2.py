import sys
import os

# Adjust these paths if your environment changes
sys.path.append("/home/gilio/sparse_autoencoder")
sys.path.append("/home/gilio/sparse_autoencoder/sparse_autoencoder")
# -------------------------------------------------------

import numpy as np
import torch
import torch.nn.functional as F
import argparse
import csv
import glob
import json
import math
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

try:
    from sparse_autoencoder.train import FastAutoencoder, open_memmap_shard
except ImportError:
    print("[Error] Could not import FastAutoencoder. Check the sys.path lines above.")
    sys.exit(1) 

# ---------- 1. SAE Loading ----------

def load_sae_from_checkpoint(ckpt_path: str, device: str, override_k: int | None = None):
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

    print(f"[load] cfg: n_dirs={n_dirs}, d_model={d_model}, k_use={k_use}")

    ae = FastAutoencoder(
        n_dirs_local=n_dirs, d_model=d_model, k=k_use, auxk=auxk,
        dead_steps_threshold=dead_steps_threshold, comms=None,
    )
    ae.load_state_dict(state_dict, strict=True)
    ae.to(device)
    ae.eval()

    return ae, cfg


@torch.no_grad()
def encode_batch_topk(ae: FastAutoencoder, x_np: np.ndarray, device: str, k: int):
    dev = torch.device(device)
    x = torch.from_numpy(x_np).to(dev, non_blocking=True)
    dtype = next(ae.parameters()).dtype
    x = x.to(dtype)

    x_centered = x - ae.pre_bias
    latents_pre = F.linear(x_centered, ae.encoder.weight, ae.latent_bias)

    vals, inds = torch.topk(latents_pre, k=k, dim=-1)
    vals = torch.relu(vals)
    return inds, vals


# ---------- 2. Labels & Metadata Loading ----------

def load_labels_and_metadata(json_path: str):
    """
    Reads JSON and builds mappings for:
    - Static Labels
    - Dynamic Labels
    - Color
    - Age
    - Gender
    """
    print(f"[labels] Loading labels from: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Mappings: Label String -> Index
    vocab = {
        "static": {},
        "dynamic": {},
        "color": {},
        "age": {},
        "gender": {}
    }

    # Data per video: VideoID -> { "static": [ids], "color": id, ... }
    vid_meta = {}

    for rec in data:
        vid = int(rec["id"])
        
        # 1. Static
        s_ids = []
        for s in rec.get("labels_static", []) or []:
            if s not in vocab["static"]: vocab["static"][s] = len(vocab["static"])
            s_ids.append(vocab["static"][s])
        
        # 2. Dynamic
        d_ids = []
        for d in rec.get("labels_dynamic", []) or []:
            if d not in vocab["dynamic"]: vocab["dynamic"][d] = len(vocab["dynamic"])
            d_ids.append(vocab["dynamic"][d])

        # 3. Single Attribute Fields (Color, Age, Gender)
        def process_field(key_in_json, key_in_vocab):
            val = rec.get(key_in_json, "unknown")
            if val is None: val = "unknown"
            val = str(val).lower().strip()
            if val not in vocab[key_in_vocab]: 
                vocab[key_in_vocab][val] = len(vocab[key_in_vocab])
            return vocab[key_in_vocab][val]

        c_id = process_field("color", "color")
        a_id = process_field("concept_age", "age")
        g_id = process_field("concept_gender", "gender")

        vid_meta[vid] = {
            "static": s_ids,
            "dynamic": d_ids,
            "color": c_id,
            "age": a_id,
            "gender": g_id
        }

    # Invert vocabs to list for saving later
    idx_to_label = {}
    for cat, mapping in vocab.items():
        lst = [""] * len(mapping)
        for k, v in mapping.items():
            lst[v] = k
        idx_to_label[cat] = lst

    print(f"[labels] Found: {len(idx_to_label['static'])} static, {len(idx_to_label['dynamic'])} dynamic, "
          f"{len(idx_to_label['color'])} colors, {len(idx_to_label['age'])} ages, "
          f"{len(idx_to_label['gender'])} genders.")

    return vid_meta, idx_to_label


# ---------- 3. CSV Metadata Loading ----------

def load_shard_metadata(shard_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reads index.csv and returns (video_ids, timesteps, frames).
    """
    idx_csv = shard_path.replace(".data.fp16.npy", ".index.csv")
    idx_csv = idx_csv.replace(".data.fp32.npy", ".index.csv") 
    
    if not os.path.exists(idx_csv):
        raise FileNotFoundError(f"Index CSV not found: {idx_csv}")

    vids, ts, frames = [], [], []
    
    with open(idx_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vids.append(int(row["video_id"]))
            ts.append(int(row.get("t", -1)))
            frames.append(int(row.get("frame", -1)))

    return (
        np.array(vids, dtype=np.int64),
        np.array(ts, dtype=np.int64),
        np.array(frames, dtype=np.int64)
    )


# ---------- 4. Summary & Viz Utilities (Improved) ----------

def save_summary_csv(matrix: np.ndarray, labels_list: List[str], out_path: str, top_k: int = 10, category_name: str = "label", value_type: str = "count"):
    """
    Generates CSV summary. 
    value_type: 'count' or 'value' (changes formatting and headers)
    """
    n_features, n_labels = matrix.shape
    labels_list = [str(x) for x in labels_list]
    
    with open(out_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Dynamic headers based on value_type
        header = ["feature_id", f"total_{value_type}", "entropy", "gini"] + [f"top_{i}_{category_name}" for i in range(1, top_k + 1)]
        writer.writerow(header)
        
        for feat_idx in range(n_features):
            row = matrix[feat_idx]
            total = float(np.sum(row))
            
            if total == 0:
                writer.writerow([feat_idx, 0, 0, 0] + [""] * top_k)
                continue
            
            # Normalize to probabilities for Entropy/Gini calculation
            # (We use counts/values as proxy for probability mass)
            probs = row / total
            nz_probs = probs[probs > 0]
            entropy = -np.sum(nz_probs * np.log2(nz_probs))
            gini = 1.0 - np.sum(probs ** 2)
            
            # Get Top-K indices
            top_indices = np.argsort(row)[::-1][:top_k]
            
            top_strs = []
            for idx in top_indices:
                if row[idx] > 0:
                    lbl = labels_list[idx] if idx < len(labels_list) else str(idx)
                    # Format: int for counts, float for values
                    val_str = f"{int(row[idx])}" if value_type == "count" else f"{row[idx]:.2f}"
                    top_strs.append(f"{lbl} ({val_str})")
                else:
                    top_strs.append("")
            
            # Write row
            total_str = int(total) if value_type == "count" else f"{total:.2f}"
            writer.writerow([feat_idx, total_str, f"{entropy:.4f}", f"{gini:.4f}"] + top_strs)


def save_heatmaps(mat: np.ndarray, labels_list: List[str], out_dir: str, prefix: str):
    """
    Saves improved heatmaps:
    1. Log Scale (Raw): Visualizes magnitude differences.
    2. Normalized (Prob): Visualizes feature specificity (row-normalized).
    """
    os.makedirs(out_dir, exist_ok=True)
    
    n_features, n_labels = mat.shape
    chunk_size = 256 # Features per image
    
    # Pre-calculate row-normalized matrix
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0 # Avoid div/0
    mat_norm = mat / row_sums

    # Truncate labels for X-axis display
    labels_str = [str(x)[:12] for x in labels_list] 

    for i in range(math.ceil(n_features / chunk_size)):
        s, e = i*chunk_size, min((i+1)*chunk_size, n_features)
        
        # --- Plot 1: Log Scale (Absolute Counts/Values) ---
        chunk = mat[s:e]
        
        # Dynamic figure width based on number of labels
        fig_width = max(12, n_labels * 0.3)
        plt.figure(figsize=(fig_width, 8))
        
        # LogNorm handles the large difference between frequent and rare features
        plt.imshow(chunk, aspect="auto", cmap="viridis", norm=LogNorm(vmin=max(chunk.min(), 1e-4), vmax=chunk.max()))
        
        plt.colorbar(label=f"{prefix} (log scale)")
        plt.title(f"{prefix} | Features {s}-{e} | Log Scale")
        
        if n_labels < 60: # Only draw labels if they fit
            plt.xticks(ticks=range(n_labels), labels=labels_str, rotation=90, fontsize=8)
        
        plt.ylabel("Feature Index")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{prefix}_{s}_{e}_log.png"), dpi=150)
        plt.close()

        # --- Plot 2: Normalized (Relative Specificity) ---
        chunk_norm = mat_norm[s:e]
        plt.figure(figsize=(fig_width, 8))
        
        plt.imshow(chunk_norm, aspect="auto", cmap="magma", vmin=0, vmax=1.0)
        plt.colorbar(label="Probability (Row Normalized)")
        plt.title(f"{prefix} | Features {s}-{e} | Normalized Distribution")
        
        if n_labels < 60:
            plt.xticks(ticks=range(n_labels), labels=labels_str, rotation=90, fontsize=8)
            
        plt.ylabel("Feature Index")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{prefix}_{s}_{e}_norm.png"), dpi=150)
        plt.close()


# ---------- 5. Main Loop ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--shards_glob", required=True)
    ap.add_argument("--json_labels", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=8192)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--last_step_t", type=int, default=6, help="The value of 't' representing the last step (0-indexed). Default is 6 (for T=7).")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    
    # 1. Load SAE
    ae, cfg = load_sae_from_checkpoint(args.checkpoint, args.device, override_k=args.top_k)
    k_use = int(args.top_k) if args.top_k is not None else int(cfg["k"])
    n_features = int(cfg["n_dirs"])
    
    # 2. Load Labels & Vocab
    vid_meta, idx_to_label = load_labels_and_metadata(args.json_labels)
    
    dims = {
        "static": len(idx_to_label["static"]),
        "dynamic": len(idx_to_label["dynamic"]),
        "color": len(idx_to_label["color"]),
        "age": len(idx_to_label["age"]),
        "gender": len(idx_to_label["gender"]),
        "frame": 12  # Assuming F=11, buffer to 12
    }
    
    # 3. Initialize Accumulators
    device = torch.device(args.device)
    
    # Dictionary to hold (Counts, Sums)
    matrices = {}
    keys = ["static", "dynamic", "color", "age", "gender", "frame"]
    
    for k in keys:
        matrices[k] = {
            "counts": torch.zeros((n_features, dims[k]), dtype=torch.int64, device=device),
            "sums": torch.zeros((n_features, dims[k]), dtype=torch.float32, device=device)
        }

    total_tokens_processed = 0

    # 4. Process Shards
    shard_paths = sorted(glob.glob(args.shards_glob))
    print(f"[info] Processing {len(shard_paths)} shards. Filtering for t={args.last_step_t}")

    for shard_idx, shard_path in enumerate(shard_paths):
        print(f"\n[shard {shard_idx+1}] {os.path.basename(shard_path)}")
        
        try:
            arr = open_memmap_shard(shard_path, d_model=int(cfg["d_model"]), dtype=np.float16, mode="r")
        except Exception as e:
            print(f"Error opening shard {shard_path}: {e}")
            continue

        try:
            vids_all, ts_all, frames_all = load_shard_metadata(shard_path)
        except Exception as e:
            print(f"Error reading index for {shard_path}: {e}")
            continue

        if len(vids_all) != arr.shape[0]:
            print(f"Mismatch: NPY={arr.shape[0]}, CSV={len(vids_all)}. Skipping.")
            continue
            
        N = arr.shape[0]
        bs = args.batch_size
        
        for start in range(0, N, bs):
            end = min(start + bs, N)
            
            # Filter for last_step_t
            batch_ts = ts_all[start:end]
            valid_mask_np = (batch_ts == args.last_step_t)
            
            if not np.any(valid_mask_np):
                continue
                
            batch_np_raw = np.array(arr[start:end])
            batch_np = batch_np_raw[valid_mask_np]
            batch_vids = vids_all[start:end][valid_mask_np]
            batch_frames = frames_all[start:end][valid_mask_np]
            
            B_filtered = batch_np.shape[0]
            total_tokens_processed += B_filtered
            
            # SAE Forward
            inds, vals = encode_batch_topk(ae, batch_np, args.device, k=k_use)
            
            # Flatten
            feats_flat = inds.reshape(-1) # [B*k]
            vals_flat = vals.reshape(-1)  # [B*k]
            active_mask = vals_flat > 0   # [B*k]
            
            if not active_mask.any():
                continue
                
            # Helper to create label tensor [B] -> repeat [B*k]
            def make_label_tensor(category_key):
                labels_for_batch = []
                
                if category_key == "frame":
                    labels_for_batch = batch_frames
                else:
                    for vid in batch_vids:
                        vid = int(vid)
                        meta = vid_meta.get(vid)
                        if not meta: 
                            labels_for_batch.append(-1)
                            continue
                        
                        if category_key in ["static", "dynamic"]:
                            lst = meta[category_key]
                            if lst:
                                labels_for_batch.append(lst[0]) # Take first label
                            else:
                                labels_for_batch.append(-1)
                        else:
                            labels_for_batch.append(meta[category_key])
                            
                return torch.tensor(labels_for_batch, device=device, dtype=torch.int64).repeat_interleave(k_use)

            # Update Matrices
            for cat in keys:
                labels_flat = make_label_tensor(cat)
                
                # Mask: Active Feature + Valid Label
                final_mask = active_mask & (labels_flat >= 0) & (labels_flat < dims[cat])
                
                if final_mask.any():
                    f_indices = feats_flat[final_mask]
                    l_indices = labels_flat[final_mask]
                    v_values = vals_flat[final_mask].to(torch.float32)
                    
                    # Flat index for scatter
                    flat_indices = f_indices * dims[cat] + l_indices
                    
                    mat_counts = matrices[cat]["counts"].view(-1)
                    mat_sums = matrices[cat]["sums"].view(-1)
                    
                    ones = torch.ones_like(flat_indices, dtype=torch.int64)
                    mat_counts.scatter_add_(0, flat_indices, ones)
                    mat_sums.scatter_add_(0, flat_indices, v_values)

            print(f"[shard {shard_idx+1}] items processed: {total_tokens_processed}", end="\r")

    print(f"\n[done] Total tokens (t={args.last_step_t}): {total_tokens_processed}")

    # 5. Save Outputs
    counts_dir = os.path.join(args.out_dir, "counts")
    values_dir = os.path.join(args.out_dir, "values")
    os.makedirs(counts_dir, exist_ok=True)
    os.makedirs(values_dir, exist_ok=True)
    
    # Save Frames vocab
    frame_vocab = [str(i) for i in range(dims["frame"])]
    idx_to_label["frame"] = frame_vocab

    for cat in keys:
        print(f"[save] Saving {cat}...")
        c_mat = matrices[cat]["counts"].cpu().numpy()
        s_mat = matrices[cat]["sums"].cpu().numpy()
        
        # Save NPY
        np.save(os.path.join(counts_dir, f"{cat}_counts.npy"), c_mat)
        np.save(os.path.join(values_dir, f"{cat}_sums.npy"), s_mat)
        
        # Save JSON Vocab
        curr_labels = idx_to_label[cat]
        with open(os.path.join(counts_dir, f"{cat}_labels.json"), "w") as f:
            json.dump(curr_labels, f, indent=2)
        
        # CSV Summary for COUNTS
        save_summary_csv(
            c_mat, curr_labels, 
            os.path.join(counts_dir, f"{cat}_counts_summary.csv"), 
            category_name=cat, value_type="count"
        )
        
        # CSV Summary for VALUES (New)
        save_summary_csv(
            s_mat, curr_labels, 
            os.path.join(values_dir, f"{cat}_values_summary.csv"), 
            category_name=cat, value_type="value"
        )
        
        # Improved Heatmaps (New)
        save_heatmaps(c_mat, curr_labels, os.path.join(counts_dir, f"heatmaps_{cat}"), f"{cat}_counts")
        save_heatmaps(s_mat, curr_labels, os.path.join(values_dir, f"heatmaps_{cat}"), f"{cat}_sums")
    
    print("[done] All saved.")

if __name__ == "__main__":
    main()
import sys
sys.path.append("/home/gilio/sparse_autoencoder")
sys.path.append("/home/gilio/sparse_autoencoder/sparse_autoencoder")

import numpy as np
import torch
import torch.nn.functional as F
import argparse
import csv
import glob
import json
import os

from typing import Dict, List

# Note: Ensure the 'sparse_autoencoder' project is available in the paths defined above
from sparse_autoencoder.train import FastAutoencoder, open_memmap_shard

# =========================================
#  SAE: Load from Checkpoint
# =========================================

def load_sae_from_checkpoint(ckpt_path: str, device: str, override_k: int | None = None):
    """
    Loads a FastAutoencoder from the checkpoint saved in train.py.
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


# =========================================
#  index.csv: Shard mapping -> video_id per row
# =========================================

def load_video_ids_for_shard(shard_path: str) -> np.ndarray:
    """
    Shard chunk data.fp16.npy -> reads corresponding index.csv (video_id per row).
    """
    idx_csv = shard_path.replace(".data.fp16.npy", ".index.csv")
    if not os.path.exists(idx_csv):
        raise FileNotFoundError(f"Index CSV not found for shard: {idx_csv}")

    video_ids: List[int] = []
    import csv as _csv
    with open(idx_csv, "r", encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        for row in reader:
            video_ids.append(int(row["video_id"]))

    print(f"[index] {os.path.basename(idx_csv)} → {len(video_ids)} rows")
    return np.array(video_ids, dtype=np.int64)


# =========================================
#  Load Concepts: Gender + Age + COLOR
# =========================================

GENDER_LABELS = ["male", "female", "animal", "none"]
AGE_LABELS = ["young", "adult", "old", "none"]
# Define standard colors
COLOR_LABELS = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple", "pink", "gray", "brown", "none"]


def _map_gender(raw) -> str:
    if raw is None:
        return "none"
    s = str(raw).strip().lower()
    if s in ("male", "man", "boy"):
        return "male"
    if s in ("female", "woman", "girl"):
        return "female"
    if s == "animal" or "animal" in s:
        return "animal"
    if s in ("none", "no_concept", "not_in_concept", "na"):
        return "none"
    return "none"


def _map_age(raw) -> str:
    if raw is None:
        return "none"
    s = str(raw).strip().lower()
    if s in ("young", "kid", "child", "teen", "teenager"):
        return "young"
    if s in ("adult", "middle", "middle-aged", "mid"):
        return "adult"
    if s in ("old", "elderly", "senior", "aged"):
        return "old"
    if s in ("none", "no_concept", "not_in_concept", "na"):
        return "none"
    return "none"

def _map_color(raw) -> str:
    if raw is None:
        return "none"
    s = str(raw).strip().lower()
    
    # Check if raw string contains any of our known colors
    # e.g. "dark red" -> "red"
    # Note: simplistic matching. Order matters if you have overlapping colors (like "light blue"), 
    # but for basic colors this is fine.
    found_color = "none"
    
    # Priority check (exact match first)
    if s in COLOR_LABELS:
        return s
        
    # Substring check
    for c in COLOR_LABELS:
        if c == "none": continue
        if c in s:
            return c
            
    if s in ("none", "na", "no_color"):
        return "none"
        
    return "none"


def load_concepts(json_path: str):
    """
    Reads the JSON with constructed concepts and returns:
      vid_to_gender_id[video_id] -> idx in GENDER_LABELS
      vid_to_age_id[video_id]    -> idx in AGE_LABELS
      vid_to_color_id[video_id]  -> idx in COLOR_LABELS
    """
    print(f"[labels] Loading concepts from: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    vid_to_gender: Dict[int, int] = {}
    vid_to_age: Dict[int, int] = {}
    vid_to_color: Dict[int, int] = {}

    for rec in data:
        vid = int(rec["id"])

        g_raw = (
            rec.get("gender")
            or rec.get("concept_gender")
            or rec.get("gender_concept")
            or rec.get("gender_en")
        )
        a_raw = (
            rec.get("age")
            or rec.get("concept_age")
            or rec.get("age_concept")
            or rec.get("age_en")
        )
        c_raw = (
            rec.get("color")
            or rec.get("concept_color")
            or rec.get("color_concept")
        )

        g_label = _map_gender(g_raw)
        a_label = _map_age(a_raw)
        c_label = _map_color(c_raw)

        g_idx = GENDER_LABELS.index(g_label)
        a_idx = AGE_LABELS.index(a_label)
        c_idx = COLOR_LABELS.index(c_label)

        vid_to_gender[vid] = g_idx
        vid_to_age[vid] = a_idx
        vid_to_color[vid] = c_idx

    print(f"[labels] #gender labels: {len(GENDER_LABELS)} {GENDER_LABELS}")
    print(f"[labels] #age labels:    {len(AGE_LABELS)} {AGE_LABELS}")
    print(f"[labels] #color labels:  {len(COLOR_LABELS)} {COLOR_LABELS}")
    
    return vid_to_gender, vid_to_age, vid_to_color


# =========================================
#  Compute Scores (SAeUron style) + Entropy
# =========================================

DELTA = 1e-8


def compute_scores_from_sums(sums: np.ndarray, label_totals: np.ndarray) -> np.ndarray:
    """
    sums: [F, L] – Sum of latent activations for each (feature, label)
    label_totals: [L] – Total tokens for each label
    Returns: scores [F, L]
    """
    F, L = sums.shape
    sums_total_f = sums.sum(axis=1)          
    N_total = label_totals.sum()             

    # µ_pos
    N_l = label_totals.astype(np.float64)    
    N_l_safe = np.where(N_l > 0, N_l, 1.0)   
    mu_pos = sums / N_l_safe[None, :]       

    # µ_neg
    N_neg = N_total - N_l                    
    N_neg_safe = np.where(N_neg > 0, N_neg, 1.0)

    sums_neg = sums_total_f[:, None] - sums  
    mu_neg = sums_neg / N_neg_safe[None, :]  

    norm_pos = mu_pos.sum(axis=0)            
    norm_neg = mu_neg.sum(axis=0)            

    mu_pos_norm = mu_pos / (norm_pos[None, :] + DELTA)
    mu_neg_norm = mu_neg / (norm_neg[None, :] + DELTA)

    scores = mu_pos_norm - mu_neg_norm      
    return scores


def calculate_entropy(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log2(probs))
    return float(entropy)


# =========================================
#  Main
# =========================================

def main():
    ap = argparse.ArgumentParser(
        "Build separate gender/age/color concept score CSVs with Entropy."
    )
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to SAE checkpoint")
    ap.add_argument("--shards_glob", type=str, required=True, help="Glob for train shards")
    ap.add_argument("--json_labels", type=str, required=True, help="Path to JSON with concepts")
    ap.add_argument("--out_dir", type=str, required=True, help="Output root directory")
    ap.add_argument("--top_k", type=int, default=None, help="Top-K override")
    ap.add_argument("--batch_size", type=int, default=8192, help="Batch size")
    ap.add_argument("--device", type=str, default="cuda", help="Device")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    scores_dir = os.path.join(args.out_dir, "scores")
    os.makedirs(scores_dir, exist_ok=True)

    # 1) SAE
    ae, cfg = load_sae_from_checkpoint(args.checkpoint, args.device, override_k=args.top_k)
    k_use = int(args.top_k) if args.top_k is not None else int(cfg["k"])
    n_features = int(cfg["n_dirs"])
    d_model = int(cfg["d_model"])
    print(f"[info] n_features={n_features}, top_k={k_use}")

    # 2) Concepts (Gender, Age, Color)
    vid_to_gender_id, vid_to_age_id, vid_to_color_id = load_concepts(args.json_labels)
    
    n_gender_labels = len(GENDER_LABELS)
    n_age_labels = len(AGE_LABELS)
    n_color_labels = len(COLOR_LABELS)

    # 3) Initialize Tensors
    device = torch.device(args.device)

    # Sums
    gender_sums_flat = torch.zeros(n_features * n_gender_labels, dtype=torch.float32, device=device)
    age_sums_flat = torch.zeros(n_features * n_age_labels, dtype=torch.float32, device=device)
    color_sums_flat = torch.zeros(n_features * n_color_labels, dtype=torch.float32, device=device)

    # Counts
    gender_counts_flat = torch.zeros(n_features * n_gender_labels, dtype=torch.int64, device=device)
    age_counts_flat = torch.zeros(n_features * n_age_labels, dtype=torch.int64, device=device)
    color_counts_flat = torch.zeros(n_features * n_color_labels, dtype=torch.int64, device=device)

    # Global Stats
    feature_totals = torch.zeros(n_features, dtype=torch.int64, device=device)
    
    gender_label_totals = np.zeros(n_gender_labels, dtype=np.int64)
    age_label_totals = np.zeros(n_age_labels, dtype=np.int64)
    color_label_totals = np.zeros(n_color_labels, dtype=np.int64)

    total_tokens = 0

    # 4) Process Shards
    shard_paths = sorted(glob.glob(args.shards_glob))
    if not shard_paths:
        raise FileNotFoundError(f"No shards match pattern: {args.shards_glob}")

    print(f"[info] Found {len(shard_paths)} shards.")

    for shard_idx, shard_path in enumerate(shard_paths):
        print(f"\n[shard {shard_idx+1}/{len(shard_paths)}] {shard_path}")
        arr = open_memmap_shard(shard_path, d_model=d_model, dtype=np.float16, mode="r")
        N, D = arr.shape
        print(f"[shard] shape={arr.shape}")

        video_ids = load_video_ids_for_shard(shard_path)
        if len(video_ids) != N:
            raise ValueError(f"Mismatch rows: shard={N}, index.csv={len(video_ids)}")

        bs = args.batch_size

        for start in range(0, N, bs):
            end = min(start + bs, N)
            if start >= end:
                break

            batch_np = np.array(arr[start:end])
            vids_batch = video_ids[start:end]
            B = batch_np.shape[0]

            # Run SAE
            inds, vals = encode_batch_topk(ae, batch_np, args.device, k=k_use)
            feats = inds       # [B, k]
            v = vals           # [B, k]

            feats_flat = feats.reshape(-1)
            vals_flat = v.reshape(-1)
            active_mask = vals_flat > 0

            # Global Feature Count
            active_feats = feats_flat[active_mask]
            if active_feats.numel() > 0:
                ones_f = torch.ones_like(active_feats, dtype=torch.int64)
                feature_totals.scatter_add_(0, active_feats, ones_f)

            # Map concepts for current batch
            gender_arr = np.full(B, -1, dtype=np.int64)
            age_arr = np.full(B, -1, dtype=np.int64)
            color_arr = np.full(B, -1, dtype=np.int64)

            for j in range(B):
                vid = int(vids_batch[j])
                
                # Retrieve IDs or default to 'none' index
                g_idx = vid_to_gender_id.get(vid, GENDER_LABELS.index("none"))
                a_idx = vid_to_age_id.get(vid, AGE_LABELS.index("none"))
                c_idx = vid_to_color_id.get(vid, COLOR_LABELS.index("none"))

                gender_arr[j] = g_idx
                age_arr[j] = a_idx
                color_arr[j] = c_idx

                gender_label_totals[g_idx] += 1
                age_label_totals[a_idx] += 1
                color_label_totals[c_idx] += 1

                total_tokens += 1

            gender_t = torch.from_numpy(gender_arr).to(device)
            age_t = torch.from_numpy(age_arr).to(device)
            color_t = torch.from_numpy(color_arr).to(device)

            # === Update Tensors (Vectorized) ===
            
            # --- Gender ---
            gender_flat = gender_t.repeat_interleave(k_use)
            mask_g = active_mask & (gender_flat >= 0)
            if mask_g.any():
                f_g = feats_flat[mask_g]
                l_g = gender_flat[mask_g]
                idx_g = f_g * n_gender_labels + l_g
                vals_g = vals_flat[mask_g].to(torch.float32)
                
                gender_sums_flat.scatter_add_(0, idx_g, vals_g)
                gender_counts_flat.scatter_add_(0, idx_g, torch.ones_like(idx_g, dtype=torch.int64))

            # --- Age ---
            age_flat = age_t.repeat_interleave(k_use)
            mask_a = active_mask & (age_flat >= 0)
            if mask_a.any():
                f_a = feats_flat[mask_a]
                l_a = age_flat[mask_a]
                idx_a = f_a * n_age_labels + l_a
                vals_a = vals_flat[mask_a].to(torch.float32)
                
                age_sums_flat.scatter_add_(0, idx_a, vals_a)
                age_counts_flat.scatter_add_(0, idx_a, torch.ones_like(idx_a, dtype=torch.int64))

            # --- Color ---
            color_flat = color_t.repeat_interleave(k_use)
            mask_c = active_mask & (color_flat >= 0)
            if mask_c.any():
                f_c = feats_flat[mask_c]
                l_c = color_flat[mask_c]
                idx_c = f_c * n_color_labels + l_c
                vals_c = vals_flat[mask_c].to(torch.float32)

                color_sums_flat.scatter_add_(0, idx_c, vals_c)
                color_counts_flat.scatter_add_(0, idx_c, torch.ones_like(idx_c, dtype=torch.int64))

            print(f"[shard {shard_idx+1}] rows {start}:{end} (B={B}) processed", flush=True)

    print("\n[summary] Total tokens:", total_tokens)
    
    # 5) CPU Transfer & Reshape
    gender_sums = gender_sums_flat.view(n_features, n_gender_labels).cpu().numpy()
    age_sums = age_sums_flat.view(n_features, n_age_labels).cpu().numpy()
    color_sums = color_sums_flat.view(n_features, n_color_labels).cpu().numpy()

    gender_counts = gender_counts_flat.view(n_features, n_gender_labels).cpu().numpy()
    age_counts = age_counts_flat.view(n_features, n_age_labels).cpu().numpy()
    color_counts = color_counts_flat.view(n_features, n_color_labels).cpu().numpy()

    feature_totals_np = feature_totals.cpu().numpy()

    # 6) Compute Scores
    print("[calc] Computing scores...")
    gender_scores = compute_scores_from_sums(gender_sums, gender_label_totals)
    age_scores = compute_scores_from_sums(age_sums, age_label_totals)
    color_scores = compute_scores_from_sums(color_sums, color_label_totals)

    # 7) Save Intermediates (NPY)
    np.save(os.path.join(scores_dir, "gender_scores.npy"), gender_scores)
    np.save(os.path.join(scores_dir, "age_scores.npy"), age_scores)
    np.save(os.path.join(scores_dir, "color_scores.npy"), color_scores)
    
    np.save(os.path.join(scores_dir, "gender_counts.npy"), gender_counts)
    np.save(os.path.join(scores_dir, "age_counts.npy"), age_counts)
    np.save(os.path.join(scores_dir, "color_counts.npy"), color_counts)
    
    np.save(os.path.join(scores_dir, "feature_totals.npy"), feature_totals_np)

    # 8) Write CSVs
    
    # Helper to write CSV
    def write_csv(filename, labels, counts_mat, scores_mat):
        path = os.path.join(scores_dir, filename)
        print(f"[csv] Writing {path}...")
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = ["feature_id", "feature_total", "entropy"]
            header += [f"count_{l}" for l in labels]
            header += [f"score_{l}" for l in labels]
            writer.writerow(header)

            for fid in range(n_features):
                ftotal = int(feature_totals_np[fid])
                row_counts = counts_mat[fid]
                row_scores = scores_mat[fid]
                
                ent = calculate_entropy(row_counts)
                
                row = [fid, ftotal, f"{ent:.4f}"]
                row += [int(c) for c in row_counts]
                row += [f"{s:.4f}" for s in row_scores]
                writer.writerow(row)

    write_csv("features_gender_entropy.csv", GENDER_LABELS, gender_counts, gender_scores)
    write_csv("features_age_entropy.csv", AGE_LABELS, age_counts, age_scores)
    write_csv("features_color_entropy.csv", COLOR_LABELS, color_counts, color_scores)

    print("[done] Finished building Gender, Age, and Color score files.")

if __name__ == "__main__":
    main()
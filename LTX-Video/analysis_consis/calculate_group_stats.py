import torch
import numpy as np
import os
import argparse
import json
import sys
import random
from tqdm import tqdm

# ==========================================
# --- USER CONFIGURATION ---
# ==========================================

GROUP_ID = 8

# 2. Output Directory

OUTPUT_DIR = "/home/gilio/LTX-Video/analysis_consis/result"

# 3. Paths
CHECKPOINTS_JSON = "/home/gilio/LTX-Video/sae_check_point.json"

# Expected structure: DELTAS_BASE_DIR / {VIDEO_ID} / group{ID}_deltas.pt
DELTAS_BASE_DIR = "/mnt/new_groups/azencot_group/LTX-video/video/"

SAE_CODE_PATH = "/home/gilio/sparse_autoencoder"

# 4. Research Parameters
# Number of videos to process (randomly sampled)
NUM_VIDEOS_TO_PROCESS = 400   

# Percentage of spatial patches to sample per video
PATCH_SAMPLING_RATIO = 0.5    

# Top-K sparsity parameter
K_SPARSITY = 128

# ==========================================

# Setup imports
sys.path.append(SAE_CODE_PATH)
try:
    from sparse_autoencoder.train import FastAutoencoder
except ImportError:
    # Try alternative path structure
    sys.path.append(os.path.join(SAE_CODE_PATH, "sparse_autoencoder"))
    try:
        from train import FastAutoencoder
    except ImportError:
        print("[ERROR] Could not import FastAutoencoder. Please check SAE_CODE_PATH.")
        sys.exit(1)

def get_ckpt_path_from_json(json_path, group_id):
    """
    Parses the JSON file to find the checkpoint path for a specific group ID.
    """
    if not os.path.exists(json_path):
        print(f"[ERROR] JSON file not found: {json_path}")
        sys.exit(1)
        
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # The format in JSON is "group_07", so we construct the matching string
    target_group_str = f"group_{group_id:02d}"
    
    for entry in data:
        if entry.get("group") == target_group_str:
            return entry.get("path")
            
    print(f"[ERROR] Group '{target_group_str}' not found in {json_path}")
    sys.exit(1)

def load_sae_model(ckpt_path, device="cuda"):
    """
    Loads the SAE model from a checkpoint.
    """
    print(f"[INFO] Loading SAE from: {ckpt_path}")
    # Using weights_only=False as required for your specific setup
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = checkpoint["cfg"]
    
    ae = FastAutoencoder(
        n_dirs_local=cfg_dict["n_dirs"], 
        d_model=cfg_dict["d_model"],
        k=cfg_dict["k"],
        auxk=cfg_dict.get("auxk", None),
        dead_steps_threshold=1000, 
        comms=None 
    )
    
    state_dict = checkpoint["state_dict"]
    # Remove DDP prefixes if they exist
    new_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    ae.load_state_dict(new_state_dict)
    ae.to(device)
    ae.eval()
    return ae

def calculate_batch_overlap(current_data, anchor_data, sae, k):
    """
    Vectorized calculation of overlap score for all patches in the batch.
    """
    with torch.no_grad():
        # 1. Encode Current Step
        curr_x = current_data - sae.pre_bias
        curr_latents = sae.encoder(curr_x) + sae.latent_bias
        _, curr_inds = torch.topk(curr_latents, k=k, dim=-1)
        
        # 2. Encode Anchor Step
        anc_x = anchor_data - sae.pre_bias
        anc_latents = sae.encoder(anc_x) + sae.latent_bias
        _, anc_inds = torch.topk(anc_latents, k=k, dim=-1)
        
    # 3. Calculate Intersection
    # Broadcasting: [Batch, K, 1] == [Batch, 1, K] -> Creates comparison matrix [Batch, K, K]
    matches = (curr_inds.unsqueeze(2) == anc_inds.unsqueeze(1))
    num_matches = matches.sum(dim=(1, 2)).float()
    
    # Return score (0.0 to 1.0) per patch
    return num_matches / k  

def process_video(video_path, sae, k, device):
    """
    Process a single video: Load deltas, sample patches, and calculate consistency over time.
    """
    try:
        data = torch.load(video_path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"[WARN] Failed to load {video_path}: {e}")
        return None, None

    deltas = data["deltas"]
    timesteps = data["meta"]["timesteps"]
    
    # Sort by time: Noisy (1.0) -> Clean (0.0)
    sorted_pairs = sorted(zip(timesteps, deltas), key=lambda x: x[0], reverse=True)
    sorted_ts, sorted_deltas = zip(*sorted_pairs)
    
    # Convert to tensor and flatten spatial dimensions
    sorted_deltas = torch.stack(sorted_deltas).float().to(device)
    steps, C, T, H, W = sorted_deltas.shape
    # Flatten: [Steps, Total_Patches, Channels]
    flat_deltas = sorted_deltas.permute(0, 2, 3, 4, 1).reshape(steps, -1, C)
    
    # --- Random Sampling ---
    num_patches = flat_deltas.shape[1]
    num_samples = int(num_patches * PATCH_SAMPLING_RATIO)
    if num_samples < 1: num_samples = 1
        
    # Create random indices (fixed for all steps in this video)
    perm_indices = torch.randperm(num_patches)[:num_samples].to(device)
    sampled_deltas = flat_deltas[:, perm_indices, :]
    
    # Define Anchor (The last, cleanest step)
    anchor_data = sampled_deltas[-1]
    
    video_scores = []
    
    for i in range(steps):
        current_data = sampled_deltas[i]
        patch_scores = calculate_batch_overlap(current_data, anchor_data, sae, k)
        
        # Spatial Mean: Average score for this video at this timestep
        video_scores.append(patch_scores.mean().item())
        
    return sorted_ts, video_scores

def main():
    # Allow overriding the default group_id via command line
    parser = argparse.ArgumentParser()
    parser.add_argument("--group_id", type=int, default=GROUP_ID, help="Group ID to analyze")
    parser.add_argument("--out_dir", type=str, default=OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()
    
    # Ensure output directory exists
    if not os.path.exists(args.out_dir):
        print(f"[INFO] Creating output directory: {args.out_dir}")
        os.makedirs(args.out_dir, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Starting Analysis for Group {args.group_id} on {device}")
    
    # 1. Get Checkpoint Path from JSON
    ckpt_path = get_ckpt_path_from_json(CHECKPOINTS_JSON, args.group_id)
    
    # 2. Load Model
    sae = load_sae_model(ckpt_path, device)
    
    # 3. Scan Directory for Videos
    print(f"[INFO] Scanning {DELTAS_BASE_DIR} for videos containing group{args.group_id:02d}...")
    
    valid_video_paths = []
    
    if not os.path.exists(DELTAS_BASE_DIR):
        print(f"[ERROR] Deltas directory not found: {DELTAS_BASE_DIR}")
        sys.exit(1)

    # Check subdirectories
    potential_dirs = [d for d in os.listdir(DELTAS_BASE_DIR) if os.path.isdir(os.path.join(DELTAS_BASE_DIR, d))]
    
    target_filename = f"group{args.group_id:02d}_deltas.pt"
    
    for vid_id in potential_dirs:
        full_path = os.path.join(DELTAS_BASE_DIR, vid_id, target_filename)
        if os.path.exists(full_path):
            valid_video_paths.append(full_path)
            
    # 4. Select Video Sample
    if len(valid_video_paths) == 0:
        print(f"[ERROR] No delta files found for group {args.group_id} in {DELTAS_BASE_DIR}")
        sys.exit(1)
        
    random.shuffle(valid_video_paths)
    videos_to_process = valid_video_paths[:NUM_VIDEOS_TO_PROCESS]
    
    print(f"[INFO] Found {len(valid_video_paths)} videos. Processing {len(videos_to_process)} samples.")
    print(f"[INFO] Sampling {PATCH_SAMPLING_RATIO*100}% of patches per video.")

    # Data structure for results
    results = {
        "group_id": args.group_id,
        "k": K_SPARSITY,
        "timesteps": [],
        "video_scores": []
    }
    
    # 5. Main Processing Loop
    for vid_path in tqdm(videos_to_process, desc="Processing Videos"):
        ts, scores = process_video(vid_path, sae, K_SPARSITY, device)
        
        if scores is None: continue
        
        # Save timesteps once
        if len(results["timesteps"]) == 0:
            results["timesteps"] = list(ts)
            
        results["video_scores"].append(scores)
        
    # 6. Save Results to JSON
    filename = f"stats_group{args.group_id:02d}_k{K_SPARSITY}.json"
    output_path = os.path.join(args.out_dir, filename)
    
    with open(output_path, 'w') as f:
        json.dump(results, f)
        
    print(f"[SUCCESS] Done. Statistics saved to: {output_path}")

if __name__ == "__main__":
    main()
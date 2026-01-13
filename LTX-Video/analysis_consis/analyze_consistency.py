import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse
import sys

sys.path.append("/home/gilio/sparse_autoencoder")
sys.path.append("/home/gilio/sparse_autoencoder/sparse_autoencoder")

try:
    from sparse_autoencoder.train import FastAutoencoder, Config
except ImportError:
    try:
        from train import FastAutoencoder, Config
    except ImportError as e:
        print(f"[ERROR] Could not import from train.py.")
        raise e

# --- User Settings ---
DEFAULT_K = 64
GROUP_ID = 7           
VIDEO_ID = 556          

# Paths
DELTAS_PATH = f"/mnt/new_groups/azencot_group/LTX-video/video/{VIDEO_ID}/group{GROUP_ID:02d}_deltas.pt" 
SAE_CHECKPOINT = f"/home/gilio/sparse_autoencoder/group/group{GROUP_ID:02d}/ltx-sae__sae_d4096_k128_new_group{GROUP_ID:02d}/checkpoints/sae_epoch_004.pt" 
OUTPUT_DIR = f"/home/gilio/sparse_autoencoder/group/group{GROUP_ID:02d}/consistency_analysis"

def load_sae_model(ckpt_path, device="cuda"):
    """
    Loads the trained SAE model from the provided checkpoint.
    """
    print(f"[INFO] Loading SAE from {ckpt_path}...")
    # Added weights_only=False to suppress the warning
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    
    cfg_dict = checkpoint["cfg"]
    
    # Initialize the model
    # We pass comms=None to avoid dependency on distributed training logic during inference
    ae = FastAutoencoder(
        n_dirs_local=cfg_dict["n_dirs"], 
        d_model=cfg_dict["d_model"],
        k=cfg_dict["k"],
        auxk=cfg_dict.get("auxk", None),
        dead_steps_threshold=1000, 
        comms=None 
    )
    
    # Load weights
    state_dict = checkpoint["state_dict"]
    # Remove DDP prefixes if they exist
    new_state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    ae.load_state_dict(new_state_dict)
    ae.to(device)
    ae.eval()
    return ae

def get_topk_data(sae, x, k):
    """
    Runs the Encoder and returns both INDICES and VALUES of the top-k features.
    Logic: (x - pre_bias) @ Encoder + Latent_Bias -> TopK
    """
    with torch.no_grad():
        x = x - sae.pre_bias
        latents = sae.encoder(x) + sae.latent_bias
        vals, inds = torch.topk(latents, k=k, dim=-1)
    return inds, vals

def calculate_overlap_score(indices_t, indices_ref):
    """
    Calculates the intersection percentage between current step and reference step.
    """
    matches = (indices_t.unsqueeze(2) == indices_ref.unsqueeze(1))
    num_matches = matches.sum(dim=(1, 2)).float() 
    k = indices_t.shape[1]
    scores = num_matches / k
    return scores.mean().item() 

def plot_feature_heatmap(sae, flat_deltas, timesteps, k=20, output_dir=".", video_id="NA"):
    """
    Generates a heatmap showing feature activation strength over time.
    It automatically selects the most active spatial patch to visualize.
    """
    print(f"[INFO] Generating Feature Heatmap...")
    
    # 1. Find the most active patch (using the middle timestep)
    mid_step = len(timesteps) // 2
    norms = flat_deltas[mid_step].norm(dim=1) 
    best_patch_idx = torch.argmax(norms).item()
    
    print(f"[INFO] Selected most active patch: #{best_patch_idx}")

    steps = len(timesteps)
    all_seen_indices = set()
    history = [] # list of (indices, values) tuples

    # 2. Collect data for this patch over time
    for i in range(steps):
        patch_data = flat_deltas[i, best_patch_idx, :].unsqueeze(0)
        inds, vals = get_topk_data(sae, patch_data, k=k)
        
        inds_list = inds[0].tolist()
        vals_list = vals[0].tolist()
        
        history.append((inds_list, vals_list))
        all_seen_indices.update(inds_list)
    
    # 3. Build the Matrix
    unique_features = sorted(list(all_seen_indices))
    feature_to_row = {idx: i for i, idx in enumerate(unique_features)}
    
    # Matrix will hold activation values (floats)
    matrix = np.zeros((len(unique_features), steps))
    
    for t_step, (inds, vals) in enumerate(history):
        for idx, val in zip(inds, vals):
            row = feature_to_row[idx]
            matrix[row, t_step] = val 

    # 4. Sort Rows: Features strongest at the end (Anchor) go to the top
    last_col = matrix[:, -1]
    sorted_rows_idx = np.argsort(last_col)[::-1] 
    sorted_matrix = matrix[sorted_rows_idx, :]
    
    # 5. Plotting
    plt.figure(figsize=(14, 8))
    # 'magma' colormap: Black=0, Orange/White=High Activation
    plt.imshow(sorted_matrix, aspect='auto', cmap='magma', interpolation='nearest')
    plt.colorbar(label="Feature Activation Strength")
    
    plt.xlabel("Diffusion Steps (Right is Cleaner/Final)")
    plt.ylabel("Feature Index (Sorted by Final Strength)")
    plt.title(f"Feature Containment Heatmap (Vid {video_id}, Patch {best_patch_idx})")
    
    # Format X-axis ticks
    tick_indices = np.linspace(0, steps-1, 10, dtype=int)
    tick_labels = [f"{timesteps[i]:.2f}" for i in tick_indices]
    plt.xticks(tick_indices, tick_labels)
    
    filename = os.path.join(output_dir, f"heatmap_vid{video_id}_patch{best_patch_idx}_k{k}.png")
    plt.savefig(filename)
    print(f"[SUCCESS] Heatmap saved to {filename}")

def main():
    parser = argparse.ArgumentParser(description="Analyze SAE feature consistency.")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Top-K parameter")
    parser.add_argument("--deltas", type=str, default=DELTAS_PATH, help="Path to deltas")
    parser.add_argument("--ckpt", type=str, default=SAE_CHECKPOINT, help="Path to SAE checkpoint")
    parser.add_argument("--video_id", type=int, default=VIDEO_ID, help="Video ID for labeling")
    args = parser.parse_args()

    # --- Ensure Output Directory Exists ---
    if not os.path.exists(OUTPUT_DIR):
        print(f"[INFO] Creating output directory: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    
    # 1. Load Data
    if not os.path.exists(args.deltas):
        print(f"[ERROR] Delta file not found: {args.deltas}")
        return

    print(f"[INFO] Loading deltas from {args.deltas}...")
    # Added weights_only=False
    data = torch.load(args.deltas, map_location="cpu", weights_only=False)
    deltas = data["deltas"]
    timesteps = data["meta"]["timesteps"]
    
    # Sort: Noisy (t=1.0) -> Clean (t=0.0)
    sorted_pairs = sorted(zip(timesteps, deltas), key=lambda x: x[0], reverse=True)
    sorted_ts, sorted_deltas = zip(*sorted_pairs)
    sorted_deltas = torch.stack(sorted_deltas).to(device).float()
    
    steps, C, T, H, W = sorted_deltas.shape
    flat_deltas = sorted_deltas.permute(0, 2, 3, 4, 1).reshape(steps, -1, C)
    
    print(f"[INFO] Data loaded. Steps: {steps}, Patches: {flat_deltas.shape[1]}")

    # 2. Load Model
    sae = load_sae_model(args.ckpt, device)
    
    # 3. Anchor (Cleanest Step)
    anchor_step_idx = len(sorted_ts) - 1
    anchor_data = flat_deltas[anchor_step_idx]
    
    print(f"[INFO] Calculating Anchor Indices (t={sorted_ts[anchor_step_idx]:.4f})...")
    # Note: we use indices here for the overlap score
    anchor_indices, _ = get_topk_data(sae, anchor_data, k=args.k)
    
    # 4. Loop - Overlap Score
    overlap_scores = []
    print(f"[INFO] Comparing steps to Anchor...")
    for i in range(steps):
        current_data = flat_deltas[i]
        current_indices, _ = get_topk_data(sae, current_data, k=args.k)
        score = calculate_overlap_score(current_indices, anchor_indices)
        overlap_scores.append(score)
        print(f"   t={sorted_ts[i]:.4f} -> Overlap: {score:.4f}")

    # 5. Plot Overlap Graph
    plt.figure(figsize=(10, 6))
    plt.plot(sorted_ts, overlap_scores, marker='o', linewidth=2, color='#2c3e50')
    plt.axvline(x=sorted_ts[anchor_step_idx], color='r', linestyle='--', alpha=0.5, label='Anchor Step')
    
    plt.gca().invert_xaxis() 
    
    plt.title(f"Consistency: Video {args.video_id} | Group {GROUP_ID} | Top-{args.k}")
    plt.xlabel("Diffusion Timestep (t)")
    plt.ylabel(f"Overlap Score")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    filename = f"consistency_vid{args.video_id}_group{GROUP_ID:02d}_k{args.k}.png"
    output_plot = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(output_plot)
    print(f"[SUCCESS] Consistency Plot saved to {output_plot}")

    # 6. Generate and Plot Heatmap
    plot_feature_heatmap(
        sae=sae, 
        flat_deltas=flat_deltas, 
        timesteps=sorted_ts, 
        k=args.k, 
        output_dir=OUTPUT_DIR,
        video_id=args.video_id
    )

if __name__ == "__main__":
    main()
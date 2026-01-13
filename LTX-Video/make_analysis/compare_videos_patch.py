import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import numpy as np

# ==========================================
#        CONFIGURATION AREA
# ==========================================

video_id1 = 21
video_id2 = 1549
# Paths to the video output directories
DIR_A = f"/mnt/new_groups/azencot_group/LTX-video/video/{video_id1}/"  # Change to actual path
DIR_B = f"/mnt/new_groups/azencot_group/LTX-video/video/{video_id2}/"  # Change to actual path
output_dir = r"/home/gilio/sparse_autoencoder/group/fig/old_vs_young"
file_name = f"{video_id1}_vs_{video_id2}.png"

# Experiment parameters
TIMESTEP = 0.42  # The diffusion timestep to analyze (t)
K = 64           # Top-K parameter

# Define weights (Checkpoints) for each layer/group.
# To skip a layer, set the value to None or an empty string "".
# Only layers with valid paths will be processed.
LAYER_CHECKPOINTS = {
    0:  r"/home/gilio/sparse_autoencoder/group/group00/ltx-sae__sae_d4096_k128_new_group00/checkpoints/sae_epoch_004.pt",
    1:  r"/home/gilio/sparse_autoencoder/group/group01/ltx-sae__sae_d4096/checkpoints/sae_epoch_004.pt",
    2:  r"/home/gilio/sparse_autoencoder/group/group02/ltx-sae__sae_d4096_k128_new_group02__20251210_150314/checkpoints/sae_epoch_004.pt",
    3:  r"/home/gilio/sparse_autoencoder/group/group03/ltx-sae__sae_d4096_k128_new_group03__20251210_150816/new/checkpoints/sae_epoch_004.pt",    # Example: Skip this layer
    4:  r"/home/gilio/sparse_autoencoder/group/group04/ltx-sae__sae_d4096_k128_group04__20251123_174719/checkpoints/sae_epoch_004.pt",
    5:  r"/home/gilio/sparse_autoencoder/group/group05/ltx-sae__sae_d4096_k128_group05__20251123_175301/checkpoints/sae_epoch_004.pt",
    6:  r"/home/gilio/sparse_autoencoder/group/group06/ltx-sae__sae_d4096_k128_group06__20251123_180318/checkpoints/sae_epoch_004.pt",
    7:  r"/home/gilio/sparse_autoencoder/group/group07/ltx-sae__sae_d4096_k128_group07__20251124_105543/checkpoints/sae_epoch_004.pt",
    8:  r"/home/gilio/sparse_autoencoder/group/group08/ltx-sae__sae_d4096_k128_group08__20251124_105547/checkpoints/sae_epoch_004.pt",
    9:  r"/home/gilio/sparse_autoencoder/group/group09/ltx-sae__sae_d4096_k128_group09__20251124_114536/checkpoints/sae_epoch_004.pt",
    10: r"/home/gilio/sparse_autoencoder/group/group10/ltx-sae__sae_d4096_k128_group10__20251124_105559/checkpoints/sae_epoch_004.pt",
    11: r"/home/gilio/sparse_autoencoder/group/group11/ltx-sae__sae_d4096_k128_group11__20251123_174901/checkpoints/sae_epoch_004.pt",
}

# ==========================================
#        END OF CONFIGURATION
# ==========================================
class LightweightSAE(nn.Module):
    """
    Lightweight version of the SAE for Inference only.
    """
    def __init__(self, input_dim, k):
        super().__init__()
        self.k = k
        self.input_dim = input_dim
        self.encoder = None 
        self.pre_bias = None 
        self.latent_bias = None 

    def load_weights(self, ckpt_path):
        print(f"  -> Loading weights from: {ckpt_path}")
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu")
        except FileNotFoundError:
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        if "pre_bias" in state_dict:
            self.pre_bias = nn.Parameter(state_dict["pre_bias"])
        else:
            self.pre_bias = nn.Parameter(torch.zeros(self.input_dim))

        enc_weight = state_dict["encoder.weight"]
        n_dirs, d_model = enc_weight.shape
        
        if "latent_bias" in state_dict:
            self.latent_bias = nn.Parameter(state_dict["latent_bias"])
        else:
            self.latent_bias = nn.Parameter(torch.zeros(n_dirs))

        self.encoder = nn.Linear(d_model, n_dirs, bias=False)
        self.encoder.weight = nn.Parameter(enc_weight)
        
    def forward_encode(self, x):
        x = x - self.pre_bias
        logits = self.encoder(x) + self.latent_bias
        _, indices = torch.topk(logits, k=self.k, dim=-1)
        return indices


def load_delta_tensor(dir_path, layer_idx, target_t):
    """
    Loads the Deltas file using raw patches (No averaging on input).
    """
    file_path = os.path.join(dir_path, f"group{layer_idx:02d}_deltas.pt")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Deltas file not found: {file_path}")
        
    data = torch.load(file_path, map_location="cpu")
    deltas = data["deltas"]
    timesteps = data["meta"]["timesteps"]
    
    closest_idx = np.argmin([abs(t - target_t) for t in timesteps])
    tensor = deltas[closest_idx] # [C, T, H, W]
    
    # Flatten strictly: [C, T, H, W] -> [N, C]
    C, T, H, W = tensor.shape
    flattened = tensor.permute(1, 2, 3, 0).reshape(-1, C)
    
    return flattened.float()


def get_global_distribution_score(indices_a, indices_b, vocab_size):
    """
    Calculates the Global Histogram Difference (Bag of Features).
    Robust to spatial shifts.
    """
    # 1. Flatten all indices from the whole video/image
    flat_a = indices_a.flatten()
    flat_b = indices_b.flatten()
    
    # 2. Count frequency of each feature (Histogram)
    # counts vector size = [vocab_size]
    counts_a = torch.bincount(flat_a, minlength=vocab_size).float()
    counts_b = torch.bincount(flat_b, minlength=vocab_size).float()
    
    # 3. Compute L1 Distance between histograms (Absolute difference in counts)
    diff_counts = torch.abs(counts_a - counts_b)
    
    # 4. Normalize by number of patches
    N = indices_a.shape[0]
    score = torch.sum(diff_counts) / N
    
    return score.item()


def get_distinctive_features(indices_a, indices_b, vocab_size, top_n=10):
    """
    Identifies the feature indices that are most distinctive to each video.
    """
    flat_a = indices_a.flatten()
    flat_b = indices_b.flatten()
    
    counts_a = torch.bincount(flat_a, minlength=vocab_size)
    counts_b = torch.bincount(flat_b, minlength=vocab_size)
    
    diff_scores = counts_a.int() - counts_b.int()
    
    top_a_vals, top_a_inds = torch.topk(diff_scores, k=top_n)
    top_b_vals, top_b_inds = torch.topk(diff_scores, k=top_n, largest=False)
    
    return top_a_inds.tolist(), top_b_inds.tolist()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running analysis on {device}")
    print(f"Comparison: t={TIMESTEP}, k={K} (Global Histogram Mode)")
    print("-" * 60)

    results_layers = []
    results_scores = []

    for layer_idx in sorted(LAYER_CHECKPOINTS.keys()):
        ckpt_path = LAYER_CHECKPOINTS[layer_idx]
        
        if not ckpt_path:
            continue

        print(f"\nProcessing Layer {layer_idx}...")
        
        try:
            tensor_a = load_delta_tensor(DIR_A, layer_idx, TIMESTEP).to(device)
            tensor_b = load_delta_tensor(DIR_B, layer_idx, TIMESTEP).to(device)
        except Exception as e:
            print(f"  [Error] Skipping layer {layer_idx}: {e}")
            continue
            
        input_dim = tensor_a.shape[1]
        
        try:
            sae = LightweightSAE(input_dim, K)
            sae.load_weights(ckpt_path)
            sae.to(device)
        except Exception as e:
            print(f"  [Error] Failed to load SAE for layer {layer_idx}: {e}")
            continue
        
        with torch.no_grad():
            inds_a = sae.forward_encode(tensor_a)
            inds_b = sae.forward_encode(tensor_b)
            
        # --- NEW METRIC CALCULATION ---
        vocab_size = sae.encoder.weight.shape[0]
        diff_score = get_global_distribution_score(inds_a, inds_b, vocab_size)
        
        results_layers.append(layer_idx)
        results_scores.append(diff_score)
        
        print(f"  -> Avg Global Difference Score: {diff_score:.4f}")
        
        uniq_a, uniq_b = get_distinctive_features(inds_a, inds_b, vocab_size, top_n=5)
        print(f"  -> Features distinct to Video A: {uniq_a}")
        print(f"  -> Features distinct to Video B: {uniq_b}")

    if results_layers:
        plt.figure(figsize=(10, 6))
        plt.bar(results_layers, results_scores, color='skyblue', edgecolor='navy')
        plt.xticks(results_layers)
        plt.xlabel('Layer (Group)')
        plt.ylabel('Global Histogram Distance (Feature Count Diff / N)')
        plt.title(f'Video Contrastive Analysis (t={TIMESTEP}, k={K}, IDs={video_id1}vs{video_id2})')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, file_name)
        plt.savefig(out_path)
        print(f"\nGraph saved to {out_path}")
    else:
        print("\nNo layers were processed successfully.")

if __name__ == "__main__":
    main()
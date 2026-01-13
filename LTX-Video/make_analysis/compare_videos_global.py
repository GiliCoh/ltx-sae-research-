import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import numpy as np

# ==========================================
#        CONFIGURATION AREA
# ==========================================

video_id1 = 1550
video_id2 = 40
K = 128           # Top-K parameter
# Paths to the video output directories 
DIR_A = f"/mnt/new_groups/azencot_group/LTX-video/video/{video_id1}/" 
DIR_B = f"/mnt/new_groups/azencot_group/LTX-video/video/{video_id2}/" 
output_dir = r"/home/gilio/sparse_autoencoder/group/fig/global"
file_name = f"{video_id1}_vs_{video_id2}_global_{K}.png" # Updated filename to indicate global metric
report_name = f"analysis_report_{video_id1}_vs_{video_id2}.txt" 

# Experiment parameters
TIMESTEP = 0.42  # The diffusion timestep to analyze (t)

# Define weights (Checkpoints) for each layer/group.
LAYER_CHECKPOINTS = {
    0:  r"/home/gilio/sparse_autoencoder/group/group00/ltx-sae__sae_d4096_k128_new_group00/checkpoints/sae_epoch_004.pt",
    1:  r"/home/gilio/sparse_autoencoder/group/group01/ltx-sae__sae_d4096/checkpoints/sae_epoch_004.pt",
    2:  r"/home/gilio/sparse_autoencoder/group/group02/ltx-sae__sae_d4096_k128_new_group02__20251210_150314/checkpoints/sae_epoch_004.pt",
    3:  "",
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
    Replicates the structure of FastAutoencoder without distributed dependencies.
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

        # Handle different checkpoint structures (nested state_dict)
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # Load pre_bias (data mean)
        if "pre_bias" in state_dict:
            self.pre_bias = nn.Parameter(state_dict["pre_bias"])
        else:
            self.pre_bias = nn.Parameter(torch.zeros(self.input_dim))

        # Load Encoder weights
        enc_weight = state_dict["encoder.weight"]
        n_dirs, d_model = enc_weight.shape
        
        # Load latent bias
        if "latent_bias" in state_dict:
            self.latent_bias = nn.Parameter(state_dict["latent_bias"])
        else:
            self.latent_bias = nn.Parameter(torch.zeros(n_dirs))

        # Initialize Linear layer
        self.encoder = nn.Linear(d_model, n_dirs, bias=False)
        self.encoder.weight = nn.Parameter(enc_weight)
        
    def forward_encode(self, x):
        """
        Performs encoding and returns Top-K indices.
        """
        # 1. Remove data bias
        x = x - self.pre_bias
        
        # 2. Project to latent space + add latent bias
        logits = self.encoder(x) + self.latent_bias
        
        # 3. Select Top-K
        _, indices = torch.topk(logits, k=self.k, dim=-1)
        return indices


def load_delta_tensor(dir_path, layer_idx, target_t):
    """
    Loads the Deltas file for a specific group and extracts the tensor
    closest to the requested timestep.
    Returns a flattened float tensor [N, C].
    """
    file_path = os.path.join(dir_path, f"group{layer_idx:02d}_deltas.pt")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Deltas file not found: {file_path}")
        
    data = torch.load(file_path, map_location="cpu")
    deltas = data["deltas"]
    timesteps = data["meta"]["timesteps"]
    
    # Find the index of the closest timestep
    closest_idx = np.argmin([abs(t - target_t) for t in timesteps])
    tensor = deltas[closest_idx] # Shape: [C, T, H, W]
    
    # Flatten dimensions: [C, T, H, W] -> [N, C] where N = T*H*W
    C, T, H, W = tensor.shape
    flattened = tensor.permute(1, 2, 3, 0).reshape(-1, C)
    
    return flattened.float()


def get_global_distribution_score(indices_a, indices_b, vocab_size):
    """
    Calculates the Global Histogram Difference (Bag of Features).
    Robust to spatial shifts.
    """
    flat_a = indices_a.flatten()
    flat_b = indices_b.flatten()
    
    counts_a = torch.bincount(flat_a, minlength=vocab_size).float()
    counts_b = torch.bincount(flat_b, minlength=vocab_size).float()
    
    diff_counts = torch.abs(counts_a - counts_b)
    
    N = indices_a.shape[0]
    score = torch.sum(diff_counts) / N
    
    return score.item()


def analyze_feature_lists(indices_a, indices_b, vocab_size, top_n=10):
    """
    Calculates 3 lists:
    1. Unique to A (Top N differences)
    2. Unique to B (Top N differences)
    3. Common Active (Top N intersection)
    """
    flat_a = indices_a.flatten()
    flat_b = indices_b.flatten()
    
    counts_a = torch.bincount(flat_a, minlength=vocab_size).float()
    counts_b = torch.bincount(flat_b, minlength=vocab_size).float()
    
    # 1. Distinctive (Difference)
    diff_scores = counts_a - counts_b
    top_a_vals, top_a_inds = torch.topk(diff_scores, k=top_n) # Positive = A has more
    top_b_vals, top_b_inds = torch.topk(diff_scores, k=top_n, largest=False) # Negative = B has more
    
    # 2. Common (Intersection)
    # We want features that are high in BOTH.
    # min(counts_a, counts_b) gives the overlapping count.
    common_scores = torch.min(counts_a, counts_b)
    top_common_vals, top_common_inds = torch.topk(common_scores, k=top_n)
    
    return top_a_inds.tolist(), top_b_inds.tolist(), top_common_inds.tolist()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running analysis on {device}")
    print(f"Comparison: t={TIMESTEP}, k={K} (Global Histogram Mode)")
    print("-" * 60)

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Open text file for reporting
    report_path = os.path.join(output_dir, report_name)
    print(f"Report will be saved to: {report_path}")

    results_layers = []
    results_scores = []

    with open(report_path, "w") as f:
        f.write(f"Contrastive Analysis Report\n")
        f.write(f"Video A ID: {video_id1} | Path: {DIR_A}\n")
        f.write(f"Video B ID: {video_id2} | Path: {DIR_B}\n")
        f.write(f"Timestep: {TIMESTEP} | K: {K}\n")
        f.write("=" * 60 + "\n\n")

        # Iterate over the configured layers
        for layer_idx in sorted(LAYER_CHECKPOINTS.keys()):
            ckpt_path = LAYER_CHECKPOINTS[layer_idx]
            
            if not ckpt_path:
                continue

            print(f"\nProcessing Layer {layer_idx}...")
            f.write(f"Layer {layer_idx}:\n")
            
            # Load Data
            try:
                tensor_a = load_delta_tensor(DIR_A, layer_idx, TIMESTEP).to(device)
                tensor_b = load_delta_tensor(DIR_B, layer_idx, TIMESTEP).to(device)
            except Exception as e:
                msg = f"  [Error] Skipping layer {layer_idx}: {e}"
                print(msg)
                f.write(msg + "\n")
                continue
                
            input_dim = tensor_a.shape[1]
            
            # Load Model
            try:
                sae = LightweightSAE(input_dim, K)
                sae.load_weights(ckpt_path)
                sae.to(device)
            except Exception as e:
                msg = f"  [Error] Failed to load SAE for layer {layer_idx}: {e}"
                print(msg)
                f.write(msg + "\n")
                continue
            
            # Encode
            with torch.no_grad():
                inds_a = sae.forward_encode(tensor_a)
                inds_b = sae.forward_encode(tensor_b)
                
            # Metrics
            vocab_size = sae.encoder.weight.shape[0]
            diff_score = get_global_distribution_score(inds_a, inds_b, vocab_size)
            
            results_layers.append(layer_idx)
            results_scores.append(diff_score)
            
            print(f"  -> Avg Global Difference Score: {diff_score:.4f}")
            f.write(f"  Avg Global Difference Score: {diff_score:.4f}\n")
            
            # Feature Lists (Unique & Common)
            uniq_a, uniq_b, common = analyze_feature_lists(inds_a, inds_b, vocab_size, top_n=10)
            
            print(f"  -> Features Unique to A: {uniq_a}")
            print(f"  -> Features Unique to B: {uniq_b}")
            print(f"  -> Features Common to Both: {common}")
            
            f.write(f"  Top 10 Unique to A ({video_id1}): {uniq_a}\n")
            f.write(f"  Top 10 Unique to B ({video_id2}): {uniq_b}\n")
            f.write(f"  Top 10 Common Features (Active in Both): {common}\n")
            f.write("-" * 40 + "\n")

    # Plotting
    if results_layers:
        plt.figure(figsize=(10, 6))
        plt.bar(results_layers, results_scores, color='skyblue', edgecolor='navy')
        plt.xticks(results_layers)
        plt.xlabel('Layer (Group)')
        plt.ylabel('Global Histogram Distance')
        plt.title(f'Video Contrastive Analysis (t={TIMESTEP}, k={K})\n{video_id1} vs {video_id2}')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        out_path = os.path.join(output_dir, file_name)
        plt.savefig(out_path)
        print(f"\nGraph saved to {out_path}")
        print(f"Text report saved to {report_path}")
    else:
        print("\nNo layers were processed successfully.")

if __name__ == "__main__":
    main()
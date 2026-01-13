import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import numpy as np

# ==========================================
#        CONFIGURATION AREA
# ==========================================

video_id1 = 21   # Base
video_id2 = 1549 # Target (Different Concept)

# Paths
DIR_A = f"/mnt/new_groups/azencot_group/LTX-video/video/{video_id1}/" 
DIR_B = f"/mnt/new_groups/azencot_group/LTX-video/video/{video_id2}/" 
output_dir = r"/home/gilio/sparse_autoencoder/group/fig/old_vs_young"
os.makedirs(output_dir, exist_ok=True)

# Graph and Text Report filenames
graph_filename = f"{video_id1}_vs_{video_id2}_graph.png"
report_filename = f"{video_id1}_vs_{video_id2}_report.txt"

# Experiment parameters
TIMESTEP = 0.42
K = 64

# Layer Checkpoints
LAYER_CHECKPOINTS = {
    0:  r"/home/gilio/sparse_autoencoder/group/group00/ltx-sae__sae_d4096_k128_new_group00/checkpoints/sae_epoch_004.pt",
    1:  r"/home/gilio/sparse_autoencoder/group/group01/ltx-sae__sae_d4096/checkpoints/sae_epoch_004.pt",
    2:  r"/home/gilio/sparse_autoencoder/group/group02/ltx-sae__sae_d4096_k128_new_group02__20251210_150314/checkpoints/sae_epoch_004.pt",
    3:  r"", # Skip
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
#        CORE CLASSES
# ==========================================

class LightweightSAE(nn.Module):
    def __init__(self, input_dim, k):
        super().__init__()
        self.k = k
        self.input_dim = input_dim
        self.encoder = None 
        self.pre_bias = None 
        self.latent_bias = None 

    def load_weights(self, ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint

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
    file_path = os.path.join(dir_path, f"group{layer_idx:02d}_deltas.pt")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    data = torch.load(file_path, map_location="cpu")
    deltas = data["deltas"]
    timesteps = data["meta"]["timesteps"]
    closest_idx = np.argmin([abs(t - target_t) for t in timesteps])
    tensor = deltas[closest_idx] 
    C, T, H, W = tensor.shape
    flattened = tensor.permute(1, 2, 3, 0).reshape(-1, C)
    return flattened.float()

def get_detailed_top_features(indices_a, indices_b, vocab_size, top_n=10):
    """
    Returns dictionaries of top features for A and B with their scores.
    """
    flat_a = indices_a.flatten()
    flat_b = indices_b.flatten()
    
    # Histogram counts
    counts_a = torch.bincount(flat_a, minlength=vocab_size).float()
    counts_b = torch.bincount(flat_b, minlength=vocab_size).float()
    
    # Difference: (A - B)
    # Positive = More in A
    # Negative = More in B
    diff_scores = counts_a - counts_b
    
    # 1. Top features for Video A (Largest Positive)
    top_a_vals, top_a_inds = torch.topk(diff_scores, k=top_n)
    
    # 2. Top features for Video B (Largest Negative -> Smallest values)
    top_b_vals, top_b_inds = torch.topk(diff_scores, k=top_n, largest=False)
    
    # Pack results
    res_a = [{"idx": idx.item(), "score": val.item()} for idx, val in zip(top_a_inds, top_a_vals)]
    res_b = [{"idx": idx.item(), "score": abs(val.item())} for idx, val in zip(top_b_inds, top_b_vals)]
    
    # Calculate global diff score for graph
    global_diff = torch.sum(torch.abs(diff_scores)) / indices_a.shape[0]
    
    return res_a, res_b, global_diff.item()

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on {device}...")
    
    results_layers = []
    results_scores = []
    
    # Buffer to store the text report
    report_lines = []
    report_lines.append(f"Comparison Report: Video {video_id1} vs {video_id2}")
    report_lines.append(f"Timestep: {TIMESTEP} | Top-K: {K}")
    report_lines.append("=" * 60 + "\n")

    for layer_idx in sorted(LAYER_CHECKPOINTS.keys()):
        ckpt_path = LAYER_CHECKPOINTS[layer_idx]
        if not ckpt_path: continue

        print(f"Processing Layer {layer_idx}...")
        
        try:
            t_a = load_delta_tensor(DIR_A, layer_idx, TIMESTEP).to(device)
            t_b = load_delta_tensor(DIR_B, layer_idx, TIMESTEP).to(device)
            
            sae = LightweightSAE(t_a.shape[1], K)
            sae.load_weights(ckpt_path)
            sae.to(device)
            
            with torch.no_grad():
                inds_a = sae.forward_encode(t_a)
                inds_b = sae.forward_encode(t_b)
            
            vocab_size = sae.encoder.weight.shape[0]
            
            # Get Top 10 for both sides
            top_a, top_b, global_score = get_detailed_top_features(inds_a, inds_b, vocab_size, top_n=10)
            
            results_layers.append(layer_idx)
            results_scores.append(global_score)
            
            # --- ADD TO REPORT ---
            report_lines.append(f"### LAYER {layer_idx} (Global Diff: {global_score:.4f})")
            
            report_lines.append(f"  Distinct to Video {video_id1} (Base):")
            for item in top_a:
                report_lines.append(f"    - Feature {item['idx']:<5} (Diff: +{item['score']:.1f})")
                
            report_lines.append(f"  Distinct to Video {video_id2} (Target):")
            for item in top_b:
                report_lines.append(f"    - Feature {item['idx']:<5} (Diff: -{item['score']:.1f})")
            
            report_lines.append("-" * 40 + "\n")
            
        except Exception as e:
            print(f"  [Error] {e}")

    # --- SAVE TEXT REPORT ---
    report_path = os.path.join(output_dir, report_filename)
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"\n[SUCCESS] Text report saved to: {report_path}")

    # --- SAVE GRAPH ---
    if results_layers:
        plt.figure(figsize=(10, 6))
        plt.bar(results_layers, results_scores, color='salmon', edgecolor='black')
        plt.xticks(results_layers)
        plt.xlabel('Layer')
        plt.ylabel('Total Feature Divergence')
        plt.title(f'Semantic Difference: {video_id1} vs {video_id2}')
        plt.savefig(os.path.join(output_dir, graph_filename))
        print(f"[SUCCESS] Graph saved to: {os.path.join(output_dir, graph_filename)}")

if __name__ == "__main__":
    main()
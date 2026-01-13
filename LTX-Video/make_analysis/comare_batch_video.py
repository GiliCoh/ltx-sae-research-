import torch
import torch.nn as nn
import os
import numpy as np
import matplotlib.pyplot as plt
import json

# ==========================================
#        CONFIGURATION AREA
# ==========================================

# List of tuples: (Base Video ID, Target Video ID)
VIDEO_PAIRS = [
    (1781, 1786),
    (1782, 1787),
    (1783, 1788),
    (1784, 1789),
    (1785, 1790)
]
# Common Paths (Assuming structure is fixed)
BASE_DIR = "/mnt/new_groups/azencot_group/LTX-video/video/"
OUTPUT_DIR = "/home/gilio/LTX-Video/report/color"
REPORT_FILENAME = "batch_red_vs_blue_shirt_report.txt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Parameters
TIMESTEP = 0.42
K = 128
# Path to the JSON file containing SAE checkpoints
CHECKPOINTS_JSON_PATH = "/home/gilio/LTX-Video/steering_ltx/sae_check_point.json"

# ==========================================
#        CORE LOGIC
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

def parse_checkpoints_json(json_path):
    """
    Parses the JSON file and returns a dict mapping layer_idx (int) -> path (str).
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Checkpoint JSON not found at: {json_path}")
        
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    checkpoints = {}
    for item in data:
        group_name = item['group']  # e.g., "group_00"
        path = item['path']
        
        # Extract the number from "group_XX"
        try:
            layer_idx = int(group_name.split('_')[1])
            checkpoints[layer_idx] = path
        except (IndexError, ValueError):
            print(f"[Warn] Could not parse group name '{group_name}', skipping.")
            
    return checkpoints

def load_delta_tensor(video_id, layer_idx, target_t):
    dir_path = os.path.join(BASE_DIR, str(video_id))
    file_path = os.path.join(dir_path, f"group{layer_idx:02d}_deltas.pt")
    
    if not os.path.exists(file_path):
        return None 
        
    data = torch.load(file_path, map_location="cpu")
    deltas = data["deltas"]
    timesteps = data["meta"]["timesteps"]
    closest_idx = np.argmin([abs(t - target_t) for t in timesteps])
    tensor = deltas[closest_idx] 
    C, T, H, W = tensor.shape
    flattened = tensor.permute(1, 2, 3, 0).reshape(-1, C)
    return flattened.float()

def process_layer_batch(layer_idx, ckpt_path, pairs, device):
    """
    Accumulates differences across all pairs to find consistent features.
    """
    # Load SAE using a dummy tensor to get dimensions
    dummy_tensor = load_delta_tensor(pairs[0][0], layer_idx, TIMESTEP)
    if dummy_tensor is None: 
        print(f"  [Warn] Could not load data for initialization (Video {pairs[0][0]}).")
        return None, None
    
    input_dim = dummy_tensor.shape[1]
    sae = LightweightSAE(input_dim, K)
    try:
        sae.load_weights(ckpt_path)
        sae.to(device)
    except Exception as e:
        print(f"  [Error] Loading SAE weights: {e}")
        return None, None

    vocab_size = sae.encoder.weight.shape[0]
    
    # Accumulator: Sum of (Target - Base) across all pairs
    batch_diff_accumulator = torch.zeros(vocab_size, device=device)
    valid_pairs_count = 0

    for base_id, target_id in pairs:
        t_base = load_delta_tensor(base_id, layer_idx, TIMESTEP)
        t_target = load_delta_tensor(target_id, layer_idx, TIMESTEP)
        
        if t_base is None or t_target is None:
            continue
            
        t_base = t_base.to(device)
        t_target = t_target.to(device)
        
        with torch.no_grad():
            inds_base = sae.forward_encode(t_base)
            inds_target = sae.forward_encode(t_target)
            
        flat_base = inds_base.flatten()
        flat_target = inds_target.flatten()
        
        counts_base = torch.bincount(flat_base, minlength=vocab_size).float()
        counts_target = torch.bincount(flat_target, minlength=vocab_size).float()
        
        # Normalize by size
        counts_base /= (inds_base.shape[0])
        counts_target /= (inds_target.shape[0])
        
        # Diff for this specific pair
        diff = counts_target - counts_base
        
        # Add to global accumulator (Noise cancels out, Signal stacks up)
        batch_diff_accumulator += diff
        valid_pairs_count += 1

    if valid_pairs_count == 0:
        return None, None

    # Average over pairs
    batch_diff_accumulator /= valid_pairs_count
    
    return batch_diff_accumulator, valid_pairs_count

def get_top_features(accumulator, top_n=10):
    # Features strictly in TARGET (Positive)
    top_target_vals, top_target_inds = torch.topk(accumulator, k=top_n)
    
    # Features strictly in BASE (Negative)
    top_base_vals, top_base_inds = torch.topk(accumulator, k=top_n, largest=False)
    
    res_target = [{"idx": idx.item(), "score": val.item()} for idx, val in zip(top_target_inds, top_target_vals)]
    res_base = [{"idx": idx.item(), "score": abs(val.item())} for idx, val in zip(top_base_inds, top_base_vals)]
    
    return res_target, res_base

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Batch Analysis on {device}")
    
    # 1. Load Checkpoints from JSON
    try:
        layer_checkpoints = parse_checkpoints_json(CHECKPOINTS_JSON_PATH)
        print(f"Loaded {len(layer_checkpoints)} checkpoints from JSON.")
    except Exception as e:
        print(f"Critical Error: {e}")
        return

    print(f"Analyzing {len(VIDEO_PAIRS)} video pairs...")
    
    report_lines = []
    report_lines.append(f"Batch Concept Discovery Report")
    report_lines.append(f"Pairs: {len(VIDEO_PAIRS)} | Timestep: {TIMESTEP}")
    report_lines.append("=" * 60 + "\n")

    # 2. Iterate Layers
    for layer_idx in sorted(layer_checkpoints.keys()):
        ckpt_path = layer_checkpoints[layer_idx]
        print(f"Processing Layer {layer_idx}...")
        
        accumulator, count = process_layer_batch(layer_idx, ckpt_path, VIDEO_PAIRS, device)
        
        if accumulator is None:
            print(f"  [Skip] No valid data processed for Layer {layer_idx}")
            continue
            
        top_target, top_base = get_top_features(accumulator, top_n=10)
        
        report_lines.append(f"### LAYER {layer_idx} (Avg over {count} pairs)")
        report_lines.append(f"  [+] New Concept (Target):")
        for item in top_target:
            report_lines.append(f"      Feature {item['idx']:<5} (Score: +{item['score']:.4f})")
            
        report_lines.append(f"  [-] Removed Concept (Base):")
        for item in top_base:
            report_lines.append(f"      Feature {item['idx']:<5} (Score: -{item['score']:.4f})")
            
        report_lines.append("-" * 40 + "\n")

    report_path = os.path.join(OUTPUT_DIR, REPORT_FILENAME)
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    print(f"\n[SUCCESS] Report saved to: {report_path}")

if __name__ == "__main__":
    main()
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import numpy as np
import json
import re

# ==========================================
#        CONFIGURATION AREA
# ==========================================

# 1. INPUT: The single video you want to analyze right now
VIDEO_ID = 1789

# 2. Files and Paths
REPORT_PATH = "/home/gilio/LTX-Video/report/color/batch_red_vs_blue_shirt_report.txt"
CHECKPOINTS_JSON_PATH = "/home/gilio/LTX-Video/sae_check_point.json"
BASE_VIDEO_DIR = "/mnt/new_groups/azencot_group/LTX-video/video/"

# Output Directory
# It will create: output_dir / Layer_XX / Feature_YYYY / Video_ID
OUTPUT_ROOT_DIR = "/home/gilio/LTX-Video/report/auto_heatmaps"

# 3. Parameters
TIMESTEP = 0.42
TOP_N = 10  # Collect top 5 'New' AND top 5 'Removed' features (total up to 10 per layer)
K = 64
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
        # Fix for future PyTorch versions security warning
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        
        state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
        if "pre_bias" in state_dict: self.pre_bias = nn.Parameter(state_dict["pre_bias"])
        else: self.pre_bias = nn.Parameter(torch.zeros(self.input_dim))
        enc_weight = state_dict["encoder.weight"]
        n_dirs, d_model = enc_weight.shape
        if "latent_bias" in state_dict: self.latent_bias = nn.Parameter(state_dict["latent_bias"])
        else: self.latent_bias = nn.Parameter(torch.zeros(n_dirs))
        self.encoder = nn.Linear(d_model, n_dirs, bias=False)
        self.encoder.weight = nn.Parameter(enc_weight)

def parse_checkpoints_json(json_path):
    with open(json_path, 'r') as f: data = json.load(f)
    checkpoints = {}
    for item in data:
        try:
            layer_idx = int(item['group'].split('_')[1])
            checkpoints[layer_idx] = item['path']
        except: pass
    return checkpoints

def load_video_tensor(video_id, layer_idx, target_t):
    path = os.path.join(BASE_VIDEO_DIR, str(video_id), f"group{layer_idx:02d}_deltas.pt")
    if not os.path.exists(path): return None
    # Fix for future PyTorch versions security warning
    data = torch.load(path, map_location="cpu", weights_only=True)
    deltas = data["deltas"]
    timesteps = data["meta"]["timesteps"]
    closest_idx = np.argmin([abs(t - target_t) for t in timesteps])
    tensor = deltas[closest_idx] 
    return tensor.permute(1, 2, 3, 0).float() # [T, H, W, C]

def get_all_interesting_features(report_path, top_n=5):
    tasks = {}
    current_layer = None
    count_section = 0 
    with open(report_path, 'r') as f:
        for line in f:
            line = line.strip()
            match_layer = re.search(r"### LAYER (\d+)", line)
            if match_layer:
                current_layer = int(match_layer.group(1))
                if current_layer not in tasks: tasks[current_layer] = set()
                count_section = 0
                continue
            if "[+] New Concept" in line or "[-] Removed Concept" in line:
                count_section = 0
                continue
            if "Feature" in line and current_layer is not None:
                if count_section >= top_n: continue
                feat_match = re.search(r"Feature (\d+)", line)
                if feat_match:
                    feat_id = int(feat_match.group(1))
                    tasks[current_layer].add(feat_id)
                    count_section += 1
    return tasks

# UPDATED FUNCTION FOR BETTER VISUALIZATION
# UPDATED FUNCTION: Strict Post-Top-K Visualization
def generate_heatmap_frames(video_tensor, sae, feature_idx, save_dir, video_id, layer_idx):
    T, H, W, C = video_tensor.shape
    flat_vid = video_tensor.reshape(-1, C)
    
    # We need to compute EVERYTHING to know who wins the Top-K
    x_centered = flat_vid - sae.pre_bias
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Setup Figure once
    fig, ax = plt.subplots(figsize=(6, 5))
    im = None
    
    # Loop over frames
    for t in range(T):
        # 1. Get current frame data [N_patches, C]
        # We process frame by frame to save memory
        frame_flat = x_centered[t*H*W : (t+1)*H*W] 
        
        with torch.no_grad():
            # A. Compute ALL activations for this frame
            # [N_patches, D_features]
            logits = sae.encoder(frame_flat) + sae.latent_bias
            
            # B. Apply Top-K Masking (The Competition)
            # Find the top k values and indices
            top_vals, top_inds = torch.topk(logits, k=K, dim=-1)
            
            # Create a mask of zeros
            mask = torch.zeros_like(logits)
            # Scatter 1s where the top-k are
            mask.scatter_(-1, top_inds, 1.0)
            
            # C. Apply ReLU and Mask
            # If a feature is not in Top-K, it becomes 0.
            full_activations = torch.relu(logits) * mask
            
            # D. Extract ONLY our specific feature
            # [N_patches] -> [H, W]
            target_feat_activation = full_activations[:, feature_idx].reshape(H, W)
            
            # To Numpy
            frame_data = target_feat_activation.detach().cpu().numpy()

        # Update global max on first frame (or calculate globally before loop)
        if t == 0:
            global_max = frame_data.max()
            # Safety if feature is completely dead
            if global_max == 0: global_max = 1.0 
            im = ax.imshow(frame_data, cmap='inferno', vmin=0, vmax=global_max)
            ax.axis('off')
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label('Post-TopK Activation', rotation=270, labelpad=15)
        else:
            im.set_data(frame_data)
        
        title_text = f"Video {video_id} | L{layer_idx} | Feat {feature_idx}\nFrame {t:02d} (Post-TopK)"
        ax.set_title(title_text, fontsize=11)
        
        plt.savefig(os.path.join(save_dir, f"frame_{t:02d}.png"), bbox_inches='tight', dpi=100)

    plt.close(fig)

# ==========================================
#        MAIN LOOP
# ==========================================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Analyzing Single Video: {VIDEO_ID} on {device}")
    
    layer_features = get_all_interesting_features(REPORT_PATH, TOP_N)
    print(f"Loaded feature list from report. Layers to process: {len(layer_features)}")
    
    checkpoints = parse_checkpoints_json(CHECKPOINTS_JSON_PATH)
    
    for layer_idx, features in layer_features.items():
        if layer_idx not in checkpoints: continue
        
        print(f"\nProcessing Layer {layer_idx} ({len(features)} features)...")
        
        try:
            video_tensor = load_video_tensor(VIDEO_ID, layer_idx, TIMESTEP)
            if video_tensor is None:
                print(f"  [Error] Video file not found for Layer {layer_idx}")
                continue
            video_tensor = video_tensor.to(device)
            
            input_dim = video_tensor.shape[-1]
            sae = LightweightSAE(input_dim, k=128)
            sae.load_weights(checkpoints[layer_idx])
            sae.to(device)
            
        except Exception as e:
            print(f"  [Error] Setup failed for layer {layer_idx}: {e}")
            continue

        for feat_id in features:
            print(f"  -> Generating heatmaps for Feature {feat_id}...")
            save_path = os.path.join(OUTPUT_ROOT_DIR, f"Layer_{layer_idx:02d}", f"Feature_{feat_id}", f"Video_{VIDEO_ID}")
            
            # UPDATED CALL: Passing video_id and layer_idx
            generate_heatmap_frames(video_tensor, sae, feat_id, save_path, VIDEO_ID, layer_idx)

    print(f"\n[DONE] Results saved to: {OUTPUT_ROOT_DIR}")

if __name__ == "__main__":
    main()
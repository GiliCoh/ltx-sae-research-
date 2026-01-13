import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import os
import numpy as np
import json

# ==========================================
#        CONFIGURATION AREA
# ==========================================

# 1. What to visualize?
VIDEO_ID = 1785      # The video ID to analyze
FEATURE_ID = 14741      # The specific feature index found in the report
LAYER_IDX = 4           # The layer where this feature is located
TIMESTEP = 0.42         # The diffusion timestep (use 0.0 for the final clean image)
K = 128                 # The number of features to use

# 2. Paths
# Update to your JSON path
CHECKPOINTS_JSON_PATH = "/home/gilio/LTX-Video/sae_check_point.json"
BASE_DIR = "/mnt/new_groups/azencot_group/LTX-video/video/"
OUTPUT_DIR = f"/home/gilio/LTX-Video/report/group/group{LAYER_IDX:02d}/video_{VIDEO_ID}_feature_{FEATURE_ID}"

os.makedirs(OUTPUT_DIR, exist_ok=True)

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

def parse_checkpoints_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    checkpoints = {}
    for item in data:
        try:
            layer_idx = int(item['group'].split('_')[1])
            checkpoints[layer_idx] = item['path']
        except: pass
    return checkpoints

def load_video_tensor_time_preserved(video_id, layer_idx, target_t):
    """
    Loads the tensor preserving the Time dimension: [C, T, H, W] -> [T, H, W, C]
    """
    dir_path = os.path.join(BASE_DIR, str(video_id))
    file_path = os.path.join(dir_path, f"group{layer_idx:02d}_deltas.pt")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    data = torch.load(file_path, map_location="cpu")
    deltas = data["deltas"]
    timesteps = data["meta"]["timesteps"]
    
    # Find closest timestep
    closest_idx = np.argmin([abs(t - target_t) for t in timesteps])
    tensor = deltas[closest_idx] # Shape: [C, T, H, W]
    
    # Permute to [T, H, W, C] for iterating over frames
    return tensor.permute(1, 2, 3, 0).float()

def get_single_feature_activation(video_tensor, sae, feature_idx):
    """
    Calculates the activation of a SINGLE feature across the whole video.
    Returns: [T, H, W] heatmap tensor.
    """
    # 1. Extract specific feature weights
    # Encoder weights are [N_features, D_model]
    w = sae.encoder.weight[feature_idx] # Shape [C]
    b = sae.latent_bias[feature_idx]    # Shape scalar
    
    # 2. Flatten spatial dims for calculation: [T*H*W, C]
    T, H, W, C = video_tensor.shape
    flat_vid = video_tensor.reshape(-1, C)
    
    # 3. Calculate projection: ReLU( (X - pre_bias) @ w + b )
    # Center the data
    x_centered = flat_vid - sae.pre_bias
    
    # Dot product (much faster than full matrix mult)
    # [N, C] @ [C] -> [N]
    activation = torch.matmul(x_centered, w) + b
    
    # Apply ReLU (Negative values mean the feature is NOT active)
    activation = torch.relu(activation)
    
    # Reshape back to video
    return activation.reshape(T, H, W)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Generating Video Heatmaps on {device}...")
    print(f"Video: {VIDEO_ID} | Feature: {FEATURE_ID} | Layer: {LAYER_IDX}")

    # 1. Load Path
    checkpoints = parse_checkpoints_json(CHECKPOINTS_JSON_PATH)
    if LAYER_IDX not in checkpoints:
        print(f"Error: Layer {LAYER_IDX} not found in JSON.")
        return
    ckpt_path = checkpoints[LAYER_IDX]

    # 2. Load Data [T, H, W, C]
    try:
        video_tensor = load_video_tensor_time_preserved(VIDEO_ID, LAYER_IDX, TIMESTEP).to(device)
    except Exception as e:
        print(f"Error loading video: {e}")
        return
    
    T, H, W, C = video_tensor.shape
    print(f"Loaded video tensor: {T} frames, Resolution {H}x{W}")

    # 3. Load SAE
    sae = LightweightSAE(C, k=K) # k doesn't matter for single feature check
    sae.load_weights(ckpt_path)
    sae.to(device)
    
    # 4. Compute Heatmaps
    with torch.no_grad():
        heatmaps = get_single_feature_activation(video_tensor, sae, FEATURE_ID)
        # heatmaps shape: [T, H, W]

    # 5. Save Frames
    print(f"Saving frames to {OUTPUT_DIR}...")
    
    # Calculate global max for consistent color scaling across frames
    global_max = heatmaps.max().item()
    if global_max == 0:
        print("WARNING: This feature is completely dead (0 activation) in this video!")
    else:
        print(f"Max activation value: {global_max:.4f}")

    for t in range(T):
        frame_map = heatmaps[t].cpu().numpy()
        
        plt.figure(figsize=(6, 6))
        # Plot heatmap
        plt.imshow(frame_map, cmap='magma', vmin=0, vmax=global_max)
        plt.colorbar(label='Activation')
        plt.title(f"Frame {t:02d} | Feature {FEATURE_ID}\n(Layer {LAYER_IDX})")
        plt.axis('off')
        
        save_path = os.path.join(OUTPUT_DIR, f"frame_{t:03d}.png")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        
    print(f"\nDone! Check the folder: {OUTPUT_DIR}")
    print("You can combine these images into a GIF or video file.")

if __name__ == "__main__":
    main()
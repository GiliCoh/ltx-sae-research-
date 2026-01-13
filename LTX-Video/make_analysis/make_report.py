import torch
import torch.nn as nn
import os
import numpy as np
import json
import matplotlib.pyplot as plt
import time
import argparse
from collections import defaultdict

# ==========================================
#        CONFIGURATION AREA
# ==========================================

# Paths
BASE_DIR = "/mnt/new_groups/azencot_group/LTX-video/video/"
CHECKPOINTS_JSON_PATH = "/home/gilio/LTX-Video/sae_check_point.json"
# Parameters
K = 128

TOP_K_PLOT = -1  
BATCH_SIZE = 1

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
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu")
        except FileNotFoundError:
            print(f"[Warning] Checkpoint file missing: {ckpt_path}")
            return False
        except Exception as e:
            print(f"[Warning] Checkpoint corrupted: {e}")
            return False
            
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
        return True
        
    def forward_encode(self, x):
        x = x - self.pre_bias
        logits = self.encoder(x) + self.latent_bias
        values, indices = torch.topk(logits, k=self.k, dim=-1)
        return values, indices

def group_pairs_by_diff(json_path):
    if not os.path.exists(json_path):
        print(f"[Error] Pairs JSON not found at: {json_path}")
        return {}
        
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    grouped = defaultdict(list)
    for item in data:
        diff_type = item.get("diff", "unknown")
        grouped[diff_type].append((item["id_source"], item["id_target"]))
            
    return grouped

def parse_checkpoints_json(json_path):
    if not os.path.exists(json_path):
        print(f"[Error] Checkpoint JSON not found: {json_path}")
        return {}
    with open(json_path, 'r') as f:
        data = json.load(f)
    checkpoints = {}
    for item in data:
        try:
            layer_idx = int(item['group'].split('_')[1])
            checkpoints[layer_idx] = item['path']
        except: pass
    return checkpoints

def load_delta_tensor(video_id, layer_idx):
    dir_path = os.path.join(BASE_DIR, str(video_id))
    file_path = os.path.join(dir_path, f"group{layer_idx:02d}_deltas.pt")
    
    if not os.path.exists(dir_path) or not os.path.exists(file_path):
        return None 
        
    try:
        data = torch.load(file_path, map_location="cpu")
        deltas = data["deltas"] 
        tensor = deltas[0] 
        C, F, H, W = tensor.shape
        # משאירים ב-CPU עד שצריך לעבד, כדי לחסוך זיכרון
        flattened = tensor.permute(1, 2, 3, 0).reshape(-1, C)
        return flattened.float()
    except Exception as e:
        print(f"  [Warn] Corrupted file or load error {file_path}: {e}")
        return None

# ====================================================
#        UPDATED PROCESSING FUNCTION (BATCHED)
# ====================================================
def process_layer_dual_mode(layer_idx, ckpt_path, pairs, device):
    # 1. Initialization (Find dims)
    dummy_tensor = None
    for pid_src, pid_tgt in pairs:
        dummy_tensor = load_delta_tensor(pid_src, layer_idx)
        if dummy_tensor is not None:
            break
    
    if dummy_tensor is None:
        print(f"  [Skip] Layer {layer_idx}: No valid delta files found.")
        return None, None, 0
    
    input_dim = dummy_tensor.shape[1]
    sae = LightweightSAE(input_dim, K)
    
    if not sae.load_weights(ckpt_path):
        return None, None, 0
        
    sae.to(device)
    vocab_size = sae.encoder.weight.shape[0]
    
    # Accumulators
    acc_freq = torch.zeros(vocab_size, device=device) 
    acc_mass = torch.zeros(vocab_size, device=device) 
    valid_pairs_count = 0
    
    # Buffers for Batching
    batch_base_tensors = []
    batch_target_tensors = []
    batch_lengths = [] # To split them back later
    
    total_pairs = len(pairs)
    
    # Helper to process a batch
    def process_batch_buffers():
        nonlocal acc_freq, acc_mass
        
        if not batch_base_tensors: return
        
        # Concat all tensors in batch (Shape: [Sum_Tokens, Dim])
        big_base = torch.cat(batch_base_tensors, dim=0).to(device)
        big_target = torch.cat(batch_target_tensors, dim=0).to(device)
        
        with torch.no_grad():
            vals_base, inds_base = sae.forward_encode(big_base)
            vals_target, inds_target = sae.forward_encode(big_target)
        
        # Split back to per-video results to calculate stats correctly
        # (Needed because we average probabilities per video)
        split_inds_base = torch.split(inds_base, batch_lengths)
        split_vals_base = torch.split(vals_base, batch_lengths)
        split_inds_target = torch.split(inds_target, batch_lengths)
        split_vals_target = torch.split(vals_target, batch_lengths)
        
        for i in range(len(batch_lengths)):
            # Frequency
            ib = split_inds_base[i]
            it = split_inds_target[i]
            num = ib.shape[0]
            
            fb = torch.bincount(ib.flatten(), minlength=vocab_size).float() / num
            ft = torch.bincount(it.flatten(), minlength=vocab_size).float() / num
            acc_freq += (ft - fb)
            
            # Mass
            vb = split_vals_base[i]
            vt = split_vals_target[i]
            
            mb = torch.zeros(vocab_size, device=device)
            mt = torch.zeros(vocab_size, device=device)
            
            mb.index_add_(0, ib.flatten(), vb.flatten())
            mt.index_add_(0, it.flatten(), vt.flatten())
            
            acc_mass += (mt/num - mb/num)
            
    # --- Main Loop ---
    start_time = time.time()
    for i, (base_id, target_id) in enumerate(pairs):
        # Print Progress
        if i % 10 == 0 or i == total_pairs - 1:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            print(f"    > Processing: {i+1}/{total_pairs} pairs ({rate:.2f} pairs/sec)...", end="\r")

        # Load Data
        t_base = load_delta_tensor(base_id, layer_idx)
        t_target = load_delta_tensor(target_id, layer_idx)
        
        if t_base is None or t_target is None: 
            continue
            
        batch_base_tensors.append(t_base)
        batch_target_tensors.append(t_target)
        batch_lengths.append(t_base.shape[0])
        valid_pairs_count += 1
        
        # Execute Batch if full
        if len(batch_base_tensors) >= BATCH_SIZE:
            process_batch_buffers()
            batch_base_tensors, batch_target_tensors, batch_lengths = [], [], []
            
    # Process leftovers
    process_batch_buffers()
    print(f"    > Finished Layer {layer_idx}. Valid pairs: {valid_pairs_count}/{total_pairs}      ")

    if valid_pairs_count == 0: 
        return None, None, 0

    acc_freq /= valid_pairs_count
    acc_mass /= valid_pairs_count
    
    return acc_freq, acc_mass, valid_pairs_count

def get_top_features(accumulator, top_n=10):
    top_target_vals, top_target_inds = torch.topk(accumulator, k=top_n)
    top_base_vals, top_base_inds = torch.topk(accumulator, k=top_n, largest=False)
    
    res_target = [{"idx": i.item(), "score": v.item()} for i, v in zip(top_target_inds, top_target_vals)]
    res_base = [{"idx": i.item(), "score": abs(v.item())} for i, v in zip(top_base_inds, top_base_vals)]
    return res_target, res_base

# ==========================================
#        PLOTTING FUNCTION
# ==========================================
def save_feature_plot(output_dir, group_name, layer_idx, freq_tensor, mass_tensor, top_k=-1):
    safe_group_name = group_name.replace(" ", "_").replace("/", "-")
    plot_dir = os.path.join(output_dir, "plots", safe_group_name)
    os.makedirs(plot_dir, exist_ok=True)
    
    freq = freq_tensor.cpu().numpy()
    mass = mass_tensor.cpu().numpy()
    
    figsize = (16, 10) if top_k == -1 else (14, 10)
    fig, axes = plt.subplots(2, 1, figsize=figsize)
    
    def plot_on_axis(ax, data, title):
        if top_k == -1:
            sort_idx = np.argsort(data)
            values = data[sort_idx]
            colors = ['dodgerblue' if v > 0 else 'salmon' for v in values]
            ax.bar(range(len(values)), values, color=colors, width=1.0)
            ax.set_title(title + " (All Features Sorted)")
            ax.set_xlabel("Features (Sorted)")
            ax.set_xticks([]) 
        else:
            top_pos_indices = np.argsort(data)[-top_k:]
            top_neg_indices = np.argsort(data)[:top_k]
            combined_indices = np.concatenate([top_neg_indices, top_pos_indices])
            values = data[combined_indices]
            sort_sub_idx = np.argsort(values)
            values = values[sort_sub_idx]
            indices = combined_indices[sort_sub_idx]
            colors = ['dodgerblue' if v > 0 else 'salmon' for v in values]
            ax.bar(range(len(values)), values, color=colors)
            ax.set_xticks(range(len(values)))
            ax.set_xticklabels(indices, rotation=90, fontsize=8)
            ax.set_title(title + f" (Top {top_k} Pos/Neg)")
            ax.set_xlabel("Feature Index")

        ax.set_ylabel("Delta Score")
        ax.grid(True, axis='y', alpha=0.3, linestyle='--')

    plot_on_axis(axes[0], freq, f"Layer {layer_idx}: Frequency Delta")
    plot_on_axis(axes[1], mass, f"Layer {layer_idx}: Mass Delta")
    
    plt.suptitle(f"Feature Distribution: {group_name} - Layer {layer_idx}", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
        # Modified filename logic to support multiple plots
    suffix = "dist" if top_k == -1 else f"top{top_k}"
    save_path = os.path.join(plot_dir, f"layer_{layer_idx:02d}_{suffix}.png")
    plt.savefig(save_path)
    plt.close()

def save_report(output_dir, filename, results_dict, title_suffix, current_diff):
    path = os.path.join(output_dir, filename)
    lines = [f"Batch Report: {title_suffix}", f"Concept Diff: {current_diff}", "="*60, ""]
    
    for layer_idx in sorted(results_dict.keys()):
        data = results_dict[layer_idx]
        lines.append(f"### LAYER {layer_idx} (Avg over {data['count']} pairs)")
        lines.append(f"  [+] Added Features (Target):")
        for item in data['target']:
            lines.append(f"      Feat {item['idx']:<5} | Score: {item['score']:.5f}")
        lines.append(f"  [-] Removed Features (Source):")
        for item in data['base']:
            lines.append(f"      Feat {item['idx']:<5} | Score: {item['score']:.5f}")
        lines.append("-" * 40)
        
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved Report: {path}")

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Generate analysis report for LTX-Video concept pairs')
    parser.add_argument('concept', type=str, help='Concept name (e.g., "color", "shape", etc.)')
    args = parser.parse_args()
    
    concept = args.concept
    
    # Set up concept-dependent paths
    OUTPUT_DIR = f"/home/gilio/LTX-Video/report_final/{concept}_report/"
    PAIRS_JSON_FILE = f"/home/gilio/LTX-Video/make_prompt/pairs/pairs_{concept}.json"
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Analysis on {device}")
    print(f"Concept: {concept}")
    
    # 1. Load Checkpoints
    checkpoints = parse_checkpoints_json(CHECKPOINTS_JSON_PATH)
    if not checkpoints:
        return

    # 2. Load and Group Pairs AUTOMATICALLY
    grouped_pairs = group_pairs_by_diff(PAIRS_JSON_FILE)
    if not grouped_pairs:
        return
        
    print(f"Found {len(grouped_pairs)} unique difference types: {list(grouped_pairs.keys())}")
    
    # 3. Main Loop
    for diff_type, pairs in grouped_pairs.items():
        print("\n" + "#" * 50)
        print(f"PROCESSING GROUP: {diff_type} ({len(pairs)} pairs)")
        print("#" * 50)
        
        results_freq = {}
        results_mass = {}

        # Iterate Layers
        for layer_idx in sorted(checkpoints.keys()):
            print(f"  > Layer {layer_idx} started...") 
            
            ckpt = checkpoints[layer_idx]
            
            acc_freq, acc_mass, count = process_layer_dual_mode(layer_idx, ckpt, pairs, device)
            
            if count == 0: continue
            
            save_feature_plot(OUTPUT_DIR, diff_type, layer_idx, acc_freq, acc_mass, top_k=-1)
            save_feature_plot(OUTPUT_DIR, diff_type, layer_idx, acc_freq, acc_mass, top_k=50)

            ft_t, ft_b = get_top_features(acc_freq, top_n=30)
            results_freq[layer_idx] = {"target": ft_t, "base": ft_b, "count": count}
            
            mt_t, mt_b = get_top_features(acc_mass, top_n=30)
            results_mass[layer_idx] = {"target": mt_t, "base": mt_b, "count": count}
        
        print(f"\n  > Finished layers for {diff_type}. Saving reports...")

        safe_diff_name = diff_type.replace(" ", "_").replace("/", "-")
        save_report(OUTPUT_DIR, f"report_{safe_diff_name}_FREQ.txt", results_freq, "FREQUENCY (Count)", diff_type)
        save_report(OUTPUT_DIR, f"report_{safe_diff_name}_MASS.txt", results_mass, "MAGNITUDE (Global Mass)", diff_type)

    print("\n[DONE] All processing complete.")

if __name__ == "__main__":
    main()
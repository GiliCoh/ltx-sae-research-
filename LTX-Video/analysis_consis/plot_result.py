import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import json
import numpy as np
import os
import argparse
import glob



RESULTS_DIR = "/home/gilio/LTX-Video/analysis_consis/result/"

OUTPUT_FILENAME = "consistency_comparison_colormap.png"


COLORMAP_NAME = 'viridis' 

# ==========================================

def load_group_stats(json_path):
    """
    קורא קובץ JSON ומחזיר את הסטטיסטיקות
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[ERROR] Could not load {json_path}: {e}")
        return None

    scores_matrix = np.array(data["video_scores"])
    
    return {
        "id": data["group_id"],
        "k": data["k"],
        "timesteps": np.array(data["timesteps"]),
        "mean": np.mean(scores_matrix, axis=0),
        "std": np.std(scores_matrix, axis=0),
        "num_videos": scores_matrix.shape[0]
    }

def main():
    search_pattern = os.path.join(RESULTS_DIR, "stats_group*_k*.json")
    files = sorted(glob.glob(search_pattern))
    
    if not files:
        print(f"[ERROR] No files found in {RESULTS_DIR}")
        return

    all_stats = []
    print(f"[INFO] Loading {len(files)} files...")
    
    for fpath in files:
        stats = load_group_stats(fpath)
        if stats:
            all_stats.append(stats)
            
    all_stats.sort(key=lambda x: x['id'])
    
    if not all_stats:
        print("[ERROR] No valid data found.")
        return


    group_ids = [s['id'] for s in all_stats]
    min_id, max_id = min(group_ids), max(group_ids)
    
    norm = mcolors.Normalize(vmin=min_id, vmax=max_id)
    cmap = plt.get_cmap(COLORMAP_NAME)

    fig, ax = plt.subplots(figsize=(14, 9))
    
    for stats in all_stats:
        gid = stats['id']
        
        color = cmap(norm(gid))
        
        t = stats['timesteps']
        mu = stats['mean']
        sigma = stats['std']
        

        line = ax.plot(t, mu, color=color, linewidth=2.5, alpha=0.9)
        
        lower = np.clip(mu - sigma, 0.0, 1.0)
        upper = np.clip(mu + sigma, 0.0, 1.0)
        ax.fill_between(t, lower, upper, color=color, alpha=0.15)

    ax.set_title("SAE Consistency by Group ID", fontsize=20, pad=20)
    ax.set_xlabel("Diffusion Timestep (t) ", fontsize=15)
    ax.set_ylabel("Consistency Score (Overlap)", fontsize=15)
    
    ax.invert_xaxis()
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
    
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label('Group ID', fontsize=15, rotation=270, labelpad=20)
    
    cbar.set_ticks(group_ids)
    cbar.set_ticklabels(group_ids)


    output_path = os.path.join(RESULTS_DIR, OUTPUT_FILENAME)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"[SUCCESS] Color-coded graph saved to: {output_path}")

if __name__ == "__main__":
    main()
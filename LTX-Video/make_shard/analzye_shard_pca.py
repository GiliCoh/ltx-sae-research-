import numpy as np
import glob
import os
import json
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import re
import pandas as pd
import seaborn as sns

# ==========================================
# Configuration
# ==========================================
# Path to the directory containing the .npy and .index.jsonl files
SHARDS_DIR = "/groups/azencot_group/LTX-video/group_10_shard/shard"

# Path to your labels JSON
LABELS_JSON_PATH = "/home/gilio/LTX-Video/make_video/labeled_scenes_new_8.json"

# Settings
D_MODEL = 4096
MAX_POINTS_TO_PLOT = 5000 # Limit points to avoid clutter and slow t-SNE
# ==========================================

def load_scene_labels(json_path):
    """
    Loads the labeled_scenes JSON and creates a mapping:
    video_id (str) -> { 'dynamic': str, 'static': str }
    """
    print(f"[INFO] Loading labels from {json_path}...")
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        mapping = {}
        for entry in data:
            # Convert ID to string to ensure matching works
            vid_id = str(entry.get("id"))
            
            # Extract labels (taking the first one from the list if available)
            dyn_list = entry.get("labels_dynamic", [])
            stat_list = entry.get("labels_static", [])
            
            dyn_label = dyn_list[0] if dyn_list and len(dyn_list) > 0 else "unknown"
            stat_label = stat_list[0] if stat_list and len(stat_list) > 0 else "unknown"
            
            mapping[vid_id] = {
                "dynamic": dyn_label,
                "static": stat_label,
                "scene": entry.get("scene", "")
            }
        
        print(f"[INFO] Loaded labels for {len(mapping)} videos.")
        return mapping
    except Exception as e:
        print(f"[ERROR] Failed to load labels: {e}")
        return {}

def get_vectors_and_labels(shards_dir, label_mapping):
    """
    Iterates over NPY files, finds matching index.jsonl to get video_ids,
    and pairs vectors with labels.
    """
    npy_files = sorted(glob.glob(os.path.join(shards_dir, "train_*.data.fp16.npy")))
    
    vectors = []
    labels_dynamic = []
    labels_static = []
    
    total_vectors = 0
    
    print(f"[INFO] Found {len(npy_files)} shard files.")
    
    for npy_path in npy_files:
        if len(vectors) >= MAX_POINTS_TO_PLOT:
            break
            
        # Attempt to find the corresponding index.jsonl file
        # Standard naming from build_manifests: train_029.index.jsonl
        base_name = os.path.basename(npy_path).replace(".data.fp16.npy", "")
        # Try finding the jsonl in the same dir
        jsonl_path = os.path.join(shards_dir, f"{base_name}.index.jsonl")
        
        # If not found, try looking in the parent directory (sometimes structure varies)
        if not os.path.exists(jsonl_path):
            jsonl_path = os.path.join(os.path.dirname(shards_dir), f"{base_name}.index.jsonl")

        if not os.path.exists(jsonl_path):
            print(f"[WARN] Index file missing for {base_name}. Skipping this shard.")
            # Note: Without the index file, we don't know which row belongs to which video ID.
            continue
            
        try:
            # 1. Load the vectors (using memmap for speed)
            arr = np.memmap(npy_path, dtype=np.float16, mode='r')
            n_rows = arr.shape[0] // D_MODEL
            arr = arr[:n_rows*D_MODEL].reshape(n_rows, D_MODEL)
            
            # 2. Load the Manifest (Video IDs)
            video_ids = []
            with open(jsonl_path, 'r') as f:
                for line in f:
                    obj = json.loads(line)
                    if "__meta__" in obj: continue
                    # Extract video_id. Assuming manifest matches NPY row-for-row.
                    video_ids.append(str(obj.get("video_id")))
            
            # Safety check: lengths must match
            if len(video_ids) != n_rows:
                print(f"[WARN] Size mismatch in {base_name}: NPY has {n_rows}, JSONL has {len(video_ids)}. Using minimum.")
                min_len = min(len(video_ids), n_rows)
                arr = arr[:min_len]
                video_ids = video_ids[:min_len]

            # 3. Sampling strategy (Randomly pick 20% of this shard to save memory)
            indices = np.random.choice(len(video_ids), size=min(500, len(video_ids)), replace=False)
            
            for idx in indices:
                vid = video_ids[idx]
                vec = arr[idx].astype(np.float32)
                
                # Retrieve label
                meta = label_mapping.get(vid)
                if meta:
                    vectors.append(vec)
                    labels_dynamic.append(meta['dynamic'])
                    labels_static.append(meta['static'])
                    
        except Exception as e:
            print(f"[ERROR] Processing {base_name}: {e}")

    return np.array(vectors), labels_dynamic, labels_static

def plot_embedding(X_2d, labels, title, filename):
    """
    Plots the 2D projection with seaborn
    """
    plt.figure(figsize=(14, 10))
    
    # Create DataFrame for easier plotting with Seaborn
    df = pd.DataFrame({'x': X_2d[:,0], 'y': X_2d[:,1], 'label': labels})
    
    # Get top 15 most common labels to keep legend clean, group rest as "Other"
    top_labels = df['label'].value_counts().nlargest(15).index
    df.loc[~df['label'].isin(top_labels), 'label'] = 'Other'
    
    sns.scatterplot(
        data=df, x='x', y='y', hue='label', 
        palette='tab20', s=60, alpha=0.7
    )
    
    plt.title(title, fontsize=16)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plt.savefig(filename, dpi=150)
    print(f"[SUCCESS] Saved plot to {filename}")

def main():
    # 1. Load Labels
    label_map = load_scene_labels(LABELS_JSON_PATH)
    if not label_map:
        return

    # 2. Load Data (Vectors matched with Labels)
    X, dyn_labels, stat_labels = get_vectors_and_labels(SHARDS_DIR, label_map)
    
    print(f"[INFO] collected {X.shape[0]} vectors for visualization.")
    
    if X.shape[0] < 50:
        print("[ERROR] Not enough data points found. Check if .index.jsonl files exist.")
        return

    # 3. PCA Projection (Static vs Dynamic)
    print("[INFO] Computing PCA...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    # Plot based on DYNAMIC labels (Action)
    plot_embedding(X_pca, dyn_labels, 
                  "Latent Space PCA - Colored by Dynamic Action", 
                  os.path.join(SHARDS_DIR, "pca_dynamic.png"))

    # Plot based on STATIC labels (Subject)
    plot_embedding(X_pca, stat_labels, 
                  "Latent Space PCA - Colored by Static Subject", 
                  os.path.join(SHARDS_DIR, "pca_static.png"))

    # 4. t-SNE Projection (Better clusters, slower)
    if X.shape[0] < 10000:
        print("[INFO] Computing t-SNE (this might take a moment)...")
        tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        X_tsne = tsne.fit_transform(X)
        
        plot_embedding(X_tsne, dyn_labels, 
                      "Latent Space t-SNE - Colored by Dynamic Action", 
                      os.path.join(SHARDS_DIR, "tsne_dynamic.png"))

if __name__ == "__main__":
    main()
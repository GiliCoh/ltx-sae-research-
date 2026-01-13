"""
Benchmark Metric Evaluator
Computes quantitative metrics (LPIPS and X-CLIP) for generated videos.
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import imageio
import cv2

# LPIPS
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("[WARNING] lpips not available. Install with: pip install lpips")

# X-CLIP
try:
    from transformers import XCLIPModel, XCLIPProcessor
    XCLIP_AVAILABLE = True
except ImportError:
    XCLIP_AVAILABLE = False
    print("[WARNING] transformers not available. Install with: pip install transformers")


def load_master_index(master_index_path: str) -> Dict[int, Dict[str, Any]]:
    """
    Load master index JSON and create a fast lookup dictionary.
    
    Args:
        master_index_path: Path to master_index.json
    
    Returns:
        Dictionary mapping id -> {'prompt': str, 'seed': int, 'metadata': dict}
    """
    if not Path(master_index_path).exists():
        raise FileNotFoundError(f"Master index not found: {master_index_path}")
    
    with open(master_index_path, 'r') as f:
        index_data = json.load(f)
    
    prompt_map = {}
    for entry in index_data:
        vid_id = entry.get("id")
        if vid_id is not None:
            prompt_map[vid_id] = {
                "prompt": entry.get("prompt", ""),
                "seed": entry.get("seed"),
                "metadata": entry.get("metadata", {})
            }
    
    return prompt_map


def load_video_frames(video_path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
    """
    Load video frames from a video file.
    
    Args:
        video_path: Path to video file
        max_frames: Maximum number of frames to load (None = all)
    
    Returns:
        List of frames as numpy arrays (H, W, 3)
    """
    if not Path(video_path).exists():
        return []
    
    try:
        reader = imageio.get_reader(video_path)
        frames = []
        for i, frame in enumerate(reader):
            if max_frames and i >= max_frames:
                break
            # Convert to RGB if needed
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frames.append(frame)
        reader.close()
        return frames
    except Exception as e:
        print(f"[ERROR] Failed to load video {video_path}: {e}")
        return []


def compute_lpips_distance(
    lpips_model,
    video1_frames: List[np.ndarray],
    video2_frames: List[np.ndarray],
    device: str = "cuda"
) -> float:
    """
    Compute average LPIPS distance between two videos.
    
    Args:
        lpips_model: LPIPS model instance
        video1_frames: List of frames from first video
        video2_frames: List of frames from second video
        device: Device to run computation on
    
    Returns:
        Average LPIPS distance (lower is better)
    """
    if not LPIPS_AVAILABLE:
        raise ImportError("lpips library not available")
    
    if len(video1_frames) == 0 or len(video2_frames) == 0:
        return None
    
    # Use minimum length
    num_frames = min(len(video1_frames), len(video2_frames))
    
    distances = []
    for i in range(num_frames):
        frame1 = video1_frames[i]
        frame2 = video2_frames[i]
        
        # Convert to tensor and normalize to [-1, 1]
        # LPIPS expects images in range [-1, 1]
        frame1_tensor = torch.from_numpy(frame1).permute(2, 0, 1).float() / 255.0
        frame2_tensor = torch.from_numpy(frame2).permute(2, 0, 1).float() / 255.0
        
        # Normalize to [-1, 1]
        frame1_tensor = frame1_tensor * 2.0 - 1.0
        frame2_tensor = frame2_tensor * 2.0 - 1.0
        
        # Add batch dimension
        frame1_tensor = frame1_tensor.unsqueeze(0).to(device)
        frame2_tensor = frame2_tensor.unsqueeze(0).to(device)
        
        # Compute LPIPS
        with torch.no_grad():
            dist = lpips_model(frame1_tensor, frame2_tensor)
            distances.append(dist.item())
    
    return float(np.mean(distances))


def compute_xclip_score(
    xclip_model,
    xclip_processor,
    prompt: str,
    video_frames: List[np.ndarray],
    device: str = "cuda"
) -> float:
    """
    Compute X-CLIP video-text similarity score.
    
    Args:
        xclip_model: X-CLIP model instance
        xclip_processor: X-CLIP processor instance
        prompt: Text prompt
        video_frames: List of video frames
        device: Device to run computation on
    
    Returns:
        X-CLIP similarity score (higher is better)
    """
    if not XCLIP_AVAILABLE:
        raise ImportError("transformers library not available")
    
    if len(video_frames) == 0:
        return None
    
    try:
        # Process video and text
        inputs = xclip_processor(
            text=[prompt],
            videos=video_frames,
            return_tensors="pt",
            padding=True,
        ).to(device)
        
        # Compute similarity
        with torch.no_grad():
            outputs = xclip_model(**inputs)
            logits_per_video = outputs.logits_per_video
            score = logits_per_video[0, 0].item()
        
        return float(score)
    except Exception as e:
        print(f"[ERROR] X-CLIP computation failed: {e}")
        return None


def find_baseline_video(
    source_id: int,
    baseline_dir: str,
    seed: int,
    pair_dir_name: Optional[str] = None
) -> Optional[str]:
    """
    Find baseline video (original, unsteered) for a given source ID.
    Looks for strength=0.0 videos in the same concept/diff structure.
    
    Args:
        source_id: Source video ID
        baseline_dir: Directory containing baseline videos
        seed: Seed used for generation
        pair_dir_name: Name of the pair directory (e.g., "10040_to_10042")
    
    Returns:
        Path to baseline video or None if not found
    """
    baseline_dir = Path(baseline_dir)
    
    # If we have pair_dir_name, try to find baseline in the same structure
    # Look for: baseline_dir / concept / diff / top{k}_strength0.0 / pair_dir / source_id / video.mp4
    if pair_dir_name:
        # Search for strength=0.0 experiments in the same concept/diff
        for strength_dir in baseline_dir.rglob("*strength0.0"):
            pair_dir = strength_dir / pair_dir_name
            if pair_dir.exists():
                # Look for video in source_id subdirectory
                source_dir = pair_dir / str(source_id)
                if source_dir.exists():
                    video_files = list(source_dir.rglob("*.mp4"))
                    if video_files:
                        return str(video_files[0])
                # Also check directly in pair_dir
                video_files = list(pair_dir.rglob("*.mp4"))
                if video_files:
                    return str(video_files[0])
    
    # Fallback: Try different naming patterns
    patterns = [
        f"{source_id}.mp4",
        f"video_{source_id}.mp4",
        f"{source_id}_seed{seed}.mp4",
        f"output_{source_id}.mp4",
    ]
    
    for pattern in patterns:
        video_path = baseline_dir / pattern
        if video_path.exists():
            return str(video_path)
    
    # Try searching in subdirectories
    for video_path in baseline_dir.rglob(f"*{source_id}*.mp4"):
        return str(video_path)
    
    return None


def evaluate_video_metrics(
    steered_video_path: str,
    baseline_video_path: Optional[str],
    target_prompt: str,
    lpips_model,
    xclip_model,
    xclip_processor,
    device: str = "cuda",
    max_frames: int = 16
) -> Dict[str, Optional[float]]:
    """
    Evaluate metrics for a single video.
    
    Args:
        steered_video_path: Path to steered video
        baseline_video_path: Path to baseline video (for LPIPS)
        target_prompt: Target prompt (for X-CLIP)
        lpips_model: LPIPS model
        xclip_model: X-CLIP model
        xclip_processor: X-CLIP processor
        device: Device to run on
        max_frames: Maximum frames to use for evaluation
    
    Returns:
        Dictionary with 'lpips' and 'xclip' scores
    """
    metrics = {
        "lpips": None,
        "xclip": None
    }
    
    # Load steered video
    steered_frames = load_video_frames(steered_video_path, max_frames=max_frames)
    if len(steered_frames) == 0:
        return metrics
    
    # Compute X-CLIP (video-text similarity)
    if XCLIP_AVAILABLE and target_prompt:
        try:
            xclip_score = compute_xclip_score(
                xclip_model=xclip_model,
                xclip_processor=xclip_processor,
                prompt=target_prompt,
                video_frames=steered_frames,
                device=device
            )
            metrics["xclip"] = xclip_score
        except Exception as e:
            print(f"[WARNING] X-CLIP computation failed: {e}")
    
    # Compute LPIPS (video-video similarity)
    if LPIPS_AVAILABLE and baseline_video_path:
        baseline_frames = load_video_frames(baseline_video_path, max_frames=max_frames)
        if len(baseline_frames) > 0:
            try:
                lpips_score = compute_lpips_distance(
                    lpips_model=lpips_model,
                    video1_frames=steered_frames,
                    video2_frames=baseline_frames,
                    device=device
                )
                metrics["lpips"] = lpips_score
            except Exception as e:
                print(f"[WARNING] LPIPS computation failed: {e}")
    
    return metrics


def collect_and_evaluate_videos(
    benchmark_dir: str,
    master_index_path: str,
    baseline_dir: Optional[str] = None,
    device: str = "cuda",
    max_frames: int = 16,
    concept: Optional[str] = None
) -> pd.DataFrame:
    """
    Collect videos from benchmark directory and evaluate metrics.
    
    Args:
        benchmark_dir: Base directory containing benchmark results
        master_index_path: Path to master_index.json
        baseline_dir: Directory containing baseline videos (for LPIPS)
        device: Device to run evaluation on
        max_frames: Maximum frames to use for evaluation
        concept: Filter by concept (None = all)
    
    Returns:
        DataFrame with evaluation results
    """
    print(f"[EVALUATOR] Loading master index...")
    prompt_map = load_master_index(master_index_path)
    
    # Initialize models
    lpips_model = None
    if LPIPS_AVAILABLE:
        print(f"[EVALUATOR] Initializing LPIPS model...")
        lpips_model = lpips.LPIPS(net='alex').to(device)
        lpips_model.eval()
    
    xclip_model = None
    xclip_processor = None
    if XCLIP_AVAILABLE:
        print(f"[EVALUATOR] Initializing X-CLIP model...")
        xclip_model_name = "microsoft/xclip-base-patch32"
        xclip_processor = XCLIPProcessor.from_pretrained(xclip_model_name)
        xclip_model = XCLIPModel.from_pretrained(xclip_model_name).to(device)
        xclip_model.eval()
    
    benchmark_dir = Path(benchmark_dir)
    results = []
    
    # Walk through benchmark directory structure
    # Structure: benchmark_dir / concept / diff / top{k}_strength{s} / pair_id / video.mp4
    for concept_dir in benchmark_dir.iterdir():
        if not concept_dir.is_dir():
            continue
        
        concept_name = concept_dir.name
        
        if concept and concept_name != concept:
            continue
        
        print(f"\n[EVALUATOR] Processing concept: {concept_name}")
        
        for diff_dir in concept_dir.iterdir():
            if not diff_dir.is_dir():
                continue
            
            diff = diff_dir.name
            
            for exp_dir in diff_dir.iterdir():
                if not exp_dir.is_dir():
                    continue
                
                # Parse experiment name: "top1_strength0.5"
                exp_name = exp_dir.name
                if not exp_name.startswith("top"):
                    continue
                
                try:
                    parts = exp_name.replace("top", "").split("_strength")
                    top_k = int(parts[0])
                    strength = float(parts[1])
                except (ValueError, IndexError):
                    continue
                
                # Process each pair directory
                for pair_dir in exp_dir.iterdir():
                    if not pair_dir.is_dir():
                        continue
                    
                    # Load pair metadata
                    metadata_file = pair_dir / "pair_metadata.json"
                    if not metadata_file.exists():
                        continue
                    
                    try:
                        with open(metadata_file, 'r') as f:
                            metadata = json.load(f)
                    except:
                        continue
                    
                    source_id = metadata.get("source_id")
                    target_id = metadata.get("target_id")
                    target_prompt = metadata.get("target_prompt", "")
                    source_seed = metadata.get("source_seed")
                    
                    if source_id is None or target_id is None:
                        continue
                    
                    # Find steered video (search recursively in subdirectories)
                    video_files = list(pair_dir.rglob("*.mp4"))
                    # Filter out any videos in hidden directories or temp folders
                    video_files = [v for v in video_files if not any(part.startswith('.') for part in v.parts)]
                    if len(video_files) == 0:
                        print(f"  [WARNING] No video found in {pair_dir}")
                        continue
                    
                    # Prefer video in source_id subdirectory if it exists
                    source_video = None
                    for vf in video_files:
                        if str(source_id) in str(vf.parent):
                            source_video = vf
                            break
                    
                    steered_video_path = str(source_video if source_video else video_files[0])
                    
                    # Find baseline video
                    baseline_video_path = None
                    if baseline_dir:
                        baseline_video_path = find_baseline_video(
                            source_id=source_id,
                            baseline_dir=baseline_dir,
                            seed=source_seed,
                            pair_dir_name=pair_dir.name
                        )
                    
                    # Evaluate metrics
                    print(f"  Evaluating: {pair_dir.name} (top_k={top_k}, strength={strength:.1f})")
                    metrics = evaluate_video_metrics(
                        steered_video_path=steered_video_path,
                        baseline_video_path=baseline_video_path,
                        target_prompt=target_prompt,
                        lpips_model=lpips_model,
                        xclip_model=xclip_model,
                        xclip_processor=xclip_processor,
                        device=device,
                        max_frames=max_frames
                    )
                    
                    # Save metrics to JSON
                    metrics_file = pair_dir / "metrics.json"
                    with open(metrics_file, 'w') as f:
                        json.dump(metrics, f, indent=2)
                    
                    # Collect result
                    result = {
                        "concept": concept_name,
                        "diff": diff,
                        "top_k": top_k,
                        "strength": strength,
                        "pair_id": pair_dir.name,
                        "source_id": source_id,
                        "target_id": target_id,
                        "steered_video": steered_video_path,
                        "baseline_video": baseline_video_path,
                        "target_prompt": target_prompt,
                        "lpips": metrics.get("lpips"),
                        "xclip": metrics.get("xclip")
                    }
                    results.append(result)
    
    return pd.DataFrame(results)


def plot_pareto_frontier(
    df: pd.DataFrame,
    output_path: str,
    concept: Optional[str] = None
):
    """
    Generate scatter plot: LPIPS (Specificity) vs X-CLIP (Causality/Success).
    Color by top-k value to identify Pareto frontier.
    
    Args:
        df: DataFrame with evaluation results
        output_path: Path to save plot
        concept: Filter by concept (None = all)
    """
    if concept:
        df = df[df["concept"] == concept]
    
    # Filter out rows with missing metrics
    df_plot = df.dropna(subset=["lpips", "xclip"])
    
    if len(df_plot) == 0:
        print(f"[WARNING] No data to plot (missing metrics)")
        return
    
    # Create scatter plot
    plt.figure(figsize=(12, 8))
    
    # Color by top_k
    top_k_values = sorted(df_plot["top_k"].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(top_k_values)))
    color_map = dict(zip(top_k_values, colors))
    
    for top_k in top_k_values:
        df_k = df_plot[df_plot["top_k"] == top_k]
        plt.scatter(
            df_k["lpips"],
            df_k["xclip"],
            label=f"Top-K={top_k}",
            alpha=0.6,
            s=100,
            c=[color_map[top_k]]
        )
    
    plt.xlabel("LPIPS (Specificity - Lower is Better)", fontsize=12)
    plt.ylabel("X-CLIP (Causality/Success - Higher is Better)", fontsize=12)
    plt.title(f"Pareto Frontier: Specificity vs Causality" + (f" ({concept})" if concept else ""), fontsize=14)
    plt.legend(title="Top-K", loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[PLOT] Saved Pareto frontier plot to {output_path}")


def generate_metrics_report(
    df: pd.DataFrame,
    output_path: str,
    concept: Optional[str] = None
):
    """
    Generate a text report with metric statistics.
    
    Args:
        df: DataFrame with evaluation results
        output_path: Path to save report
        concept: Filter by concept (None = all)
    """
    if concept:
        df = df[df["concept"] == concept]
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("BENCHMARK METRICS REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        # Summary statistics
        f.write("SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total videos evaluated: {len(df)}\n")
        
        lpips_count = df["lpips"].notna().sum()
        xclip_count = df["xclip"].notna().sum()
        f.write(f"Videos with LPIPS scores: {lpips_count}\n")
        f.write(f"Videos with X-CLIP scores: {xclip_count}\n\n")
        
        # LPIPS statistics
        if lpips_count > 0:
            f.write("LPIPS (Specificity) Statistics\n")
            f.write("-" * 80 + "\n")
            f.write(f"Mean: {df['lpips'].mean():.4f}\n")
            f.write(f"Std: {df['lpips'].std():.4f}\n")
            f.write(f"Min: {df['lpips'].min():.4f}\n")
            f.write(f"Max: {df['lpips'].max():.4f}\n\n")
        
        # X-CLIP statistics
        if xclip_count > 0:
            f.write("X-CLIP (Causality/Success) Statistics\n")
            f.write("-" * 80 + "\n")
            f.write(f"Mean: {df['xclip'].mean():.4f}\n")
            f.write(f"Std: {df['xclip'].std():.4f}\n")
            f.write(f"Min: {df['xclip'].min():.4f}\n")
            f.write(f"Max: {df['xclip'].max():.4f}\n\n")
        
        # By top-k
        f.write("METRICS BY TOP-K\n")
        f.write("-" * 80 + "\n")
        topk_stats = df.groupby("top_k").agg({
            "lpips": ["mean", "std", "count"],
            "xclip": ["mean", "std", "count"]
        })
        f.write(topk_stats.to_string())
        f.write("\n\n")
        
        # By strength
        f.write("METRICS BY STRENGTH\n")
        f.write("-" * 80 + "\n")
        strength_stats = df.groupby("strength").agg({
            "lpips": ["mean", "std", "count"],
            "xclip": ["mean", "std", "count"]
        })
        f.write(strength_stats.to_string())
        f.write("\n\n")
        
        # Best configurations (Pareto optimal)
        f.write("BEST CONFIGURATIONS (Low LPIPS, High X-CLIP)\n")
        f.write("-" * 80 + "\n")
        df_valid = df.dropna(subset=["lpips", "xclip"])
        if len(df_valid) > 0:
            # Normalize scores for comparison
            df_valid = df_valid.copy()
            df_valid["lpips_norm"] = (df_valid["lpips"] - df_valid["lpips"].min()) / (df_valid["lpips"].max() - df_valid["lpips"].min() + 1e-8)
            df_valid["xclip_norm"] = (df_valid["xclip"] - df_valid["xclip"].min()) / (df_valid["xclip"].max() - df_valid["xclip"].min() + 1e-8)
            # Combined score: low LPIPS + high X-CLIP
            df_valid["combined_score"] = -df_valid["lpips_norm"] + df_valid["xclip_norm"]
            best = df_valid.nlargest(10, "combined_score")[["top_k", "strength", "lpips", "xclip", "combined_score"]]
            f.write(best.to_string())
            f.write("\n")


def analyze_benchmark_results(
    benchmark_dir: str,
    master_index_path: str,
    output_dir: str,
    baseline_dir: Optional[str] = None,
    device: str = "cuda",
    max_frames: int = 16,
    concept: Optional[str] = None
):
    """
    Main analysis function - evaluates metrics for all videos.
    
    Args:
        benchmark_dir: Base directory containing benchmark results
        master_index_path: Path to master_index.json
        output_dir: Directory to save analysis outputs
        baseline_dir: Directory containing baseline videos (for LPIPS)
        device: Device to run evaluation on
        max_frames: Maximum frames to use for evaluation
        concept: Filter by concept (None = all)
    """
    print(f"[EVALUATOR] Starting metric evaluation...")
    print(f"[EVALUATOR] Benchmark directory: {benchmark_dir}")
    print(f"[EVALUATOR] Master index: {master_index_path}")
    if baseline_dir:
        print(f"[EVALUATOR] Baseline directory: {baseline_dir}")
    
    # Collect and evaluate videos
    df = collect_and_evaluate_videos(
        benchmark_dir=benchmark_dir,
        master_index_path=master_index_path,
        baseline_dir=baseline_dir,
        device=device,
        max_frames=max_frames,
        concept=concept
    )
    
    if len(df) == 0:
        print("[WARNING] No videos evaluated!")
        return
    
    print(f"\n[EVALUATOR] Evaluated {len(df)} videos")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save raw data
    csv_path = output_dir / "metrics_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"[EVALUATOR] Saved metrics data to {csv_path}")
    
    # Generate report
    report_path = output_dir / "metrics_report.txt"
    generate_metrics_report(df, str(report_path), concept=concept)
    print(f"[EVALUATOR] Saved metrics report to {report_path}")
    
    # Generate Pareto frontier plot
    plot_path = output_dir / "pareto_frontier.png"
    plot_pareto_frontier(df, str(plot_path), concept=concept)
    
    # Per-concept analysis
    if not concept:
        for c in df["concept"].unique():
            concept_output_dir = output_dir / c
            concept_output_dir.mkdir(parents=True, exist_ok=True)
            
            report_path = concept_output_dir / "metrics_report.txt"
            generate_metrics_report(df, str(report_path), concept=c)
            
            plot_path = concept_output_dir / "pareto_frontier.png"
            plot_pareto_frontier(df, str(plot_path), concept=c)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate metrics (LPIPS and X-CLIP) for benchmark videos"
    )
    
    parser.add_argument(
        "--benchmark_dir",
        type=str,
        default="/home/gilio/LTX-Video/benchmark_results",
        help="Base directory containing benchmark results"
    )
    parser.add_argument(
        "--master_index",
        type=str,
        default="/home/gilio/LTX-Video/make_prompt/master_index.json",
        help="Path to master_index.json"
    )
    parser.add_argument(
        "--baseline_dir",
        type=str,
        default=None,
        help="Directory containing baseline videos (for LPIPS comparison)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/gilio/LTX-Video/benchmark_analysis",
        help="Directory to save analysis outputs"
    )
    parser.add_argument(
        "--concept",
        type=str,
        default=None,
        help="Filter by concept (default: all)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run evaluation on (cuda/cpu)"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=16,
        help="Maximum frames to use for evaluation"
    )
    
    args = parser.parse_args()
    
    analyze_benchmark_results(
        benchmark_dir=args.benchmark_dir,
        master_index_path=args.master_index,
        output_dir=args.output_dir,
        baseline_dir=args.baseline_dir,
        device=args.device,
        max_frames=args.max_frames,
        concept=args.concept
    )


if __name__ == "__main__":
    main()

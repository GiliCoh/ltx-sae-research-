"""
Benchmark Runner for Top-K Feature Steering Experiments
Orchestrates experiments across all concept pairs and configurations.
"""

import json
import argparse
import os
from pathlib import Path
from typing import List, Dict, Optional, Any
import subprocess
import sys
from datetime import datetime
import tempfile

try:
    from .benchmark_report_parser import find_report_file, parse_report
    from .benchmark_config_generator import generate_config_for_experiment
except ImportError:
    from benchmark_report_parser import find_report_file, parse_report
    from benchmark_config_generator import generate_config_for_experiment


# Concept categories mapping
CONCEPT_CATEGORIES = {
    "profession": "profession_report",
    "age": "age_report",
    "gender": "gender_report",
    "color": "color_report",
    "style": "style_report",
    "speed": "speed_report",
    "camera": "camera_report",
    "location": "location_report",
    "time": "time_report"
}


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
    
    print(f"[INDEX] Loaded {len(prompt_map)} entries from master index")
    return prompt_map


def load_pairs(pairs_file: str) -> List[Dict]:
    """
    Load pairs from JSON file.
    Supports both formats:
    - Dict format: [{"id_source": int, "id_target": int, "diff": str, ...}, ...]
    - Clean pairs format: [[id_source, id_target], ...]
    """
    with open(pairs_file, 'r') as f:
        data = json.load(f)
    
    # Check if it's clean pairs format (array of arrays)
    if data and isinstance(data[0], list):
        # Convert to dict format
        pairs = []
        for pair_list in data:
            if len(pair_list) >= 2:
                pairs.append({
                    "id_source": pair_list[0],
                    "id_target": pair_list[1]
                })
        return pairs
    else:
        # Already in dict format
        return data


def get_unique_diffs(pairs: List[Dict]) -> List[str]:
    """Extract unique concept differences from pairs."""
    diffs = set()
    for pair in pairs:
        diff = pair.get("diff", "")
        if diff:
            diffs.add(diff)
    return sorted(list(diffs))


def save_pair_metadata(
    output_dir: str,
    pair_id: str,
    source_id: int,
    target_id: int,
    source_prompt: str,
    target_prompt: str,
    source_seed: int,
    diff: Optional[str] = None
):
    """
    Save metadata for a pair experiment.
    
    Args:
        output_dir: Output directory
        pair_id: Unique identifier for this pair
        source_id: Source video ID
        target_id: Target video ID
        source_prompt: Source prompt (used for inference)
        target_prompt: Target prompt (for evaluation)
        source_seed: Source seed (used for inference)
        diff: Concept difference (optional)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = {
        "pair_id": pair_id,
        "source_id": source_id,
        "target_id": target_id,
        "source_prompt": source_prompt,
        "target_prompt": target_prompt,
        "source_seed": source_seed,
        "diff": diff
    }
    
    metadata_path = output_dir / "pair_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)


def run_inference_with_config(
    config_path: str,
    output_dir: str,
    base_script: str = "steeting_ltx_v1.py",
    **inference_kwargs
) -> bool:
    """
    Run inference using the generated config.
    
    Args:
        config_path: Path to steering config YAML
        output_dir: Output directory for results
        base_script: Path to the inference script
        **inference_kwargs: Additional arguments for inference
    
    Returns:
        True if successful, False otherwise
    """
    # Resolve script path
    script_path = Path(base_script)
    if not script_path.is_absolute():
        # If relative, assume it's in the same directory as this script
        script_path = Path(__file__).parent / base_script
    
    if not script_path.exists():
        print(f"[ERROR] Inference script not found: {script_path}")
        return False
    
    # Determine working directory: LTX-Video root (parent of steering_ltx)
    # This ensures ltx_video module can be imported
    current_file_dir = Path(__file__).parent
    ltx_video_root = current_file_dir.parent  # Go up from steering_ltx/ to LTX-Video/
    
    # Verify ltx_video module exists
    ltx_video_module = ltx_video_root / "ltx_video"
    if not ltx_video_module.exists():
        print(f"[WARNING] ltx_video module not found at {ltx_video_module}")
        print(f"[WARNING] Will try running from script directory: {script_path.parent}")
        working_dir = script_path.parent
    else:
        working_dir = ltx_video_root
    
    # Build command
    cmd = [
        sys.executable,
        str(script_path),
        "--steering_config", config_path,
        "--output_path", output_dir,
    ]
    
    # Add additional arguments
    for key, value in inference_kwargs.items():
        if value is not None:
            if isinstance(value, bool):
                if value:
                    cmd.append(f"--{key}")
            else:
                cmd.append(f"--{key}")
                cmd.append(str(value))
    
    print(f"[RUNNER] Executing: {' '.join(cmd)}")
    print(f"[RUNNER] Working directory: {working_dir}")
    
    # Set PYTHONPATH to include LTX-Video root for module imports
    env = os.environ.copy()
    pythonpath = str(ltx_video_root)
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] = f"{pythonpath}:{env['PYTHONPATH']}"
    else:
        env["PYTHONPATH"] = pythonpath
    print(f"[RUNNER] PYTHONPATH: {env['PYTHONPATH']}")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=working_dir,
            env=env,
            check=True,
            capture_output=True,
            text=True
        )
        print(f"[RUNNER] Success: {output_dir}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[RUNNER] Error running inference: {e}")
        print(f"[RUNNER] stdout: {e.stdout}")
        print(f"[RUNNER] stderr: {e.stderr}")
        return False


def run_benchmark_experiment(
    concept_category: str,
    pairs_file: str,
    report_base_dir: str,
    benchmark_output_dir: str,
    top_k_values: List[int],
    strength_values: List[float],
    sae_base_path: str,
    prompt_map: Dict[int, Dict[str, Any]],
    sae_map_file: Optional[str] = None,
    report_type: str = "FREQ",
    feature_type: str = "added",
    layer_selection: Optional[List[int]] = None,
    dry_run: bool = False,
    base_inference_kwargs: Optional[Dict] = None,
    limit: Optional[int] = None,
    diff_filter: Optional[List[str]] = None,
    inference_script: str = "steeting_ltx_v1.py"
):
    """
    Run benchmark experiments for a concept category.
    Now iterates through actual pairs and uses per-video prompts/seeds.
    
    Args:
        concept_category: Concept category name (e.g., "profession")
        pairs_file: Path to pairs JSON file
        report_base_dir: Base directory containing report folders
        benchmark_output_dir: Base directory for benchmark results
        top_k_values: List of top-k values to test
        strength_values: List of strength values to test
        sae_base_path: Base path for SAE checkpoints (used in YAML config)
        prompt_map: Dictionary mapping id -> {'prompt': str, 'seed': int, 'metadata': dict}
        sae_map_file: Path to JSON file containing SAE checkpoint paths per group (for SteeringManager)
        report_type: "FREQ" or "MASS"
        feature_type: "added", "removed", or "both"
        layer_selection: List of layer indices (None = all)
        dry_run: If True, only generate configs without running inference
        base_inference_kwargs: Base inference arguments (prompt/seed will be overridden per pair)
        limit: Limit the number of pairs to process (None = all)
        diff_filter: List of diff values to filter by (None = all)
    """
    print(f"\n{'='*60}")
    print(f"[BENCHMARK] Starting experiments for: {concept_category}")
    print(f"{'='*60}\n")
    
    # Load pairs
    pairs = load_pairs(pairs_file)
    original_count = len(pairs)
    print(f"[BENCHMARK] Loaded {original_count} pairs")
    
    # Apply filters
    if diff_filter is not None:
        # Normalize diff strings for flexible matching
        # Handles cases where CLI uses "adult_to_elderly_person" but JSON has "adult_to_elderly person"
        def normalize_diff(diff_str: str) -> tuple:
            """Normalize diff string: return both space and underscore versions."""
            if not diff_str:
                return ("", "")
            # Return both versions for flexible matching
            space_version = diff_str.replace("_", " ")
            underscore_version = diff_str.replace(" ", "_")
            return (space_version, underscore_version)
        
        # Create filter set with all variations (original, space, underscore)
        diff_filter_variations = set()
        for d in diff_filter:
            diff_filter_variations.add(d)  # Original
            space_v, underscore_v = normalize_diff(d)
            diff_filter_variations.add(space_v)
            diff_filter_variations.add(underscore_v)
        
        # Filter pairs: match if diff (in any variation) is in filter set
        filtered_pairs = []
        for p in pairs:
            pair_diff = p.get("diff", "")
            if not pair_diff:
                continue
            
            # Check if pair diff matches any variation of the filter
            pair_space, pair_underscore = normalize_diff(pair_diff)
            if (pair_diff in diff_filter_variations or 
                pair_space in diff_filter_variations or 
                pair_underscore in diff_filter_variations):
                filtered_pairs.append(p)
        
        pairs = filtered_pairs
        filtered_count = len(pairs)
        print(f"[BENCHMARK] Filtered by diff: {original_count} -> {filtered_count} pairs")
        if diff_filter:
            print(f"[BENCHMARK] Allowed diffs: {', '.join(diff_filter)}")
        if filtered_count == 0:
            print(f"[WARNING] No pairs match the diff filter. Skipping {concept_category}.")
            # Show available diffs for debugging
            available_diffs = sorted(set(p.get("diff", "") for p in load_pairs(pairs_file)))
            print(f"[DEBUG] Available diffs in file: {available_diffs[:5]}...")
            return
    
    if limit is not None and limit > 0:
        before_limit = len(pairs)
        pairs = pairs[:limit]
        print(f"[BENCHMARK] Limited pairs: {before_limit} -> {len(pairs)} pairs (limit={limit})")
    
    if len(pairs) == 0:
        print(f"[WARNING] No pairs to process after filtering. Skipping {concept_category}.")
        return
    
    print(f"[BENCHMARK] Processing {len(pairs)} pairs after filtering")
    
    # Get unique concept differences for report lookup
    diffs = get_unique_diffs(pairs)
    print(f"[BENCHMARK] Found {len(diffs)} unique concept differences")
    
    # Get report directory
    report_dir_name = CONCEPT_CATEGORIES.get(concept_category, f"{concept_category}_report")
    report_dir = Path(report_base_dir) / report_dir_name
    
    if not report_dir.exists():
        print(f"[ERROR] Report directory not found: {report_dir}")
        return
    
    # Create benchmark output directory
    benchmark_dir = Path(benchmark_output_dir) / concept_category
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    
    # Cache report paths by diff
    report_cache = {}
    for diff in diffs:
        report_path = find_report_file(
            report_dir=str(report_dir),
            concept_diff=diff,
            report_type=report_type
        )
        if report_path:
            report_cache[diff] = report_path
    
    if not report_cache:
        print(f"[ERROR] No reports found in {report_dir}")
        return
    
    # Initialize base inference kwargs
    if base_inference_kwargs is None:
        base_inference_kwargs = {}
    
    # Collect all inference jobs for batch processing
    batch_jobs = []
    experiments_run = 0
    experiments_failed = 0
    skipped_pairs = 0
    
    print(f"\n[BENCHMARK] Collecting inference jobs...")
    
    for pair_idx, pair in enumerate(pairs):
        source_id = pair.get("id_source")
        target_id = pair.get("id_target")
        diff = pair.get("diff", "")
        
        if source_id is None or target_id is None:
            print(f"[WARNING] Pair {pair_idx} missing id_source or id_target, skipping...")
            skipped_pairs += 1
            continue
        
        # Look up prompts and seeds from master index
        source_info = prompt_map.get(source_id)
        target_info = prompt_map.get(target_id)
        
        if source_info is None:
            print(f"[WARNING] Source ID {source_id} not found in master index, skipping pair...")
            skipped_pairs += 1
            continue
        
        if target_info is None:
            print(f"[WARNING] Target ID {target_id} not found in master index, skipping pair...")
            skipped_pairs += 1
            continue
        
        source_prompt = source_info.get("prompt", "")
        source_seed = source_info.get("seed")
        target_prompt = target_info.get("prompt", "")
        
        # Fallback to CLI prompt if master_index prompt is missing
        if not source_prompt:
            fallback_prompt = base_inference_kwargs.get("prompt")
            if fallback_prompt:
                print(f"[WARNING] Source ID {source_id} has empty prompt, using CLI fallback prompt")
                source_prompt = fallback_prompt
            else:
                print(f"[WARNING] Source ID {source_id} has empty prompt and no CLI fallback, skipping pair...")
                skipped_pairs += 1
                continue
        
        # Fallback to CLI seed if master_index seed is missing
        if source_seed is None:
            fallback_seed = base_inference_kwargs.get("seed")
            if fallback_seed is not None:
                print(f"[WARNING] Source ID {source_id} has no seed, using CLI fallback seed")
                source_seed = fallback_seed
            else:
                print(f"[WARNING] Source ID {source_id} has no seed and no CLI fallback, skipping pair...")
                skipped_pairs += 1
                continue
        
        # Get report path for this diff
        if not diff:
            # Try to infer diff from pair if not present
            print(f"[WARNING] Pair {pair_idx} has no diff, skipping...")
            skipped_pairs += 1
            continue
        
        report_path = report_cache.get(diff)
        if not report_path:
            print(f"[WARNING] Report not found for diff '{diff}', skipping pair {source_id}->{target_id}...")
            skipped_pairs += 1
            continue
        
        # Create pair identifier
        pair_id = f"{source_id}_to_{target_id}"
        
        print(f"\n[PAIR {pair_idx+1}/{len(pairs)}] {pair_id} (diff: {diff})")
        print(f"  Source prompt: {source_prompt[:60]}...")
        print(f"  Source seed: {source_seed}")
        print(f"  Target prompt: {target_prompt[:60]}...")
        
        # Store pair info for batch processing
        pair_info = {
            "pair_id": pair_id,
            "source_id": source_id,
            "target_id": target_id,
            "source_prompt": source_prompt,
            "target_prompt": target_prompt,
            "source_seed": source_seed,
            "diff": diff,
            "report_path": report_path
        }
        
        # For each (top_k, strength) combination
        for top_k in top_k_values:
            for strength in strength_values:
                exp_name = f"top{top_k}_strength{strength:.1f}"
                
                # Organize output by diff and experiment, then by pair
                exp_output_dir = benchmark_dir / diff / exp_name / pair_id
                exp_output_dir.mkdir(parents=True, exist_ok=True)
                
                # Generate config
                config_path = generate_config_for_experiment(
                    report_path=report_path,
                    top_k=top_k,
                    strength=strength,
                    output_dir=str(exp_output_dir),
                    sae_base_path=sae_base_path,
                    feature_type=feature_type,
                    layer_selection=layer_selection
                )
                
                # Save pair metadata (crucial for X-CLIP evaluation)
                save_pair_metadata(
                    output_dir=str(exp_output_dir),
                    pair_id=pair_id,
                    source_id=source_id,
                    target_id=target_id,
                    source_prompt=source_prompt,
                    target_prompt=target_prompt,
                    source_seed=source_seed,
                    diff=diff
                )
                
                if dry_run:
                    print(f"[DRY-RUN] Would run inference: {exp_name} for {pair_id}")
                    continue
                
                # Override inference kwargs with pair-specific values
                # Priority: CLI prompt/seed (if provided) > Master Index prompt/seed (default)
                pair_inference_kwargs = base_inference_kwargs.copy()
                
                # Use CLI prompt if provided, otherwise use master_index prompt
                if "prompt" in base_inference_kwargs and base_inference_kwargs["prompt"]:
                    pair_inference_kwargs["prompt"] = base_inference_kwargs["prompt"]
                    print(f"  [NOTE] Using CLI prompt override (not master_index prompt)")
                else:
                    pair_inference_kwargs["prompt"] = source_prompt
                
                # Use CLI seed if provided, otherwise use master_index seed
                if "seed" in base_inference_kwargs and base_inference_kwargs["seed"] is not None:
                    pair_inference_kwargs["seed"] = base_inference_kwargs["seed"]
                    print(f"  [NOTE] Using CLI seed override (not master_index seed)")
                else:
                    pair_inference_kwargs["seed"] = source_seed
                
                pair_inference_kwargs["id"] = source_id  # Use source ID for output naming
                
                # Add SAE map file if provided
                if sae_map_file:
                    pair_inference_kwargs["sae_map_file"] = sae_map_file
                
                # Instead of running immediately, collect job for batch processing
                batch_job = {
                    "id": source_id,
                    "prompt": pair_inference_kwargs["prompt"],
                    "seed": pair_inference_kwargs["seed"],
                    "config_path": config_path,
                    "output_path": str(exp_output_dir),
                    "height": pair_inference_kwargs.get("height", 704),
                    "width": pair_inference_kwargs.get("width", 1216),
                    "num_frames": pair_inference_kwargs.get("num_frames", 121),
                    "num_inference_steps": pair_inference_kwargs.get("num_inference_steps", 8),
                }
                
                if sae_map_file:
                    batch_job["sae_map_file"] = sae_map_file
                
                batch_jobs.append(batch_job)
                print(f"  [COLLECTED] {exp_name} for {pair_id}")
    
    # Process all jobs in batch mode
    if batch_jobs and not dry_run:
        print(f"\n{'='*60}")
        print(f"[BATCH] Processing {len(batch_jobs)} jobs in batch mode")
        print(f"{'='*60}")
        
        # Save batch jobs to temporary JSON file
        batch_file = benchmark_dir / f"batch_jobs_{concept_category}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(batch_file, 'w') as f:
            json.dump(batch_jobs, f, indent=2)
        
        print(f"[BATCH] Saved batch jobs to {batch_file}")
        
        # Call inference script once with batch file
        script_path = Path(__file__).parent / inference_script
        if not script_path.exists():
            print(f"[ERROR] Inference script not found: {script_path}")
            return
        
        # Determine working directory
        current_file_dir = Path(__file__).parent
        ltx_video_root = current_file_dir.parent
        ltx_video_module = ltx_video_root / "ltx_video"
        if not ltx_video_module.exists():
            working_dir = script_path.parent
        else:
            working_dir = ltx_video_root
        
        # Build batch command
        cmd = [
            sys.executable,
            str(script_path),
            "--batch_input_file", str(batch_file),
            "--pipeline_config", base_inference_kwargs.get("pipeline_config", "/home/gilio/LTX-Video/configs/ltxv-13b-0.9.7-distilled.yaml"),
        ]
        
        # Add common arguments
        for key, value in base_inference_kwargs.items():
            if key not in ["prompt", "seed", "id", "steering_config", "output_path"]:  # Skip job-specific args
                if value is not None:
                    if isinstance(value, bool):
                        if value:
                            cmd.append(f"--{key}")
                    else:
                        cmd.append(f"--{key}")
                        cmd.append(str(value))
        
        print(f"[BATCH] Executing: {' '.join(cmd)}")
        print(f"[BATCH] Working directory: {working_dir}")
        
        # Set PYTHONPATH
        env = os.environ.copy()
        pythonpath = str(ltx_video_root)
        if "PYTHONPATH" in env:
            env["PYTHONPATH"] = f"{pythonpath}:{env['PYTHONPATH']}"
        else:
            env["PYTHONPATH"] = pythonpath
        
        try:
            result = subprocess.run(
                cmd,
                cwd=working_dir,
                env=env,
                check=True,
                capture_output=False,  # Show output in real-time
                text=True
            )
            print(f"\n[BATCH] Batch processing completed successfully")
            experiments_run = len(batch_jobs)
        except subprocess.CalledProcessError as e:
            print(f"\n[BATCH] Batch processing failed: {e}")
            experiments_failed = len(batch_jobs)
        
        # Clean up batch file (optional - comment out if you want to keep it for debugging)
        # batch_file.unlink()
        print(f"[BATCH] Batch file kept at: {batch_file}")
    
    elif dry_run:
        print(f"\n[DRY-RUN] Would process {len(batch_jobs)} jobs in batch mode")
    
    print(f"\n{'='*60}")
    print(f"[BENCHMARK] Summary for {concept_category}:")
    print(f"  Total pairs: {len(pairs)}")
    print(f"  Skipped pairs: {skipped_pairs}")
    print(f"  Successful experiments: {experiments_run}")
    print(f"  Failed experiments: {experiments_failed}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run benchmark experiments for top-k feature steering"
    )
    
    # Paths
    parser.add_argument(
        "--pairs_dir",
        type=str,
        default="/home/gilio/LTX-Video/make_prompt/pairs",
        help="Directory containing pairs JSON files"
    )
    parser.add_argument(
        "--clean_pairs_dir",
        type=str,
        default="/home/gilio/LTX-Video/make_prompt/clean_pairs",
        help="Directory containing clean pairs JSON files (alternative to pairs_dir)"
    )
    parser.add_argument(
        "--master_index",
        type=str,
        default="/home/gilio/LTX-Video/make_prompt/master_index.json",
        help="Path to master_index.json file"
    )
    parser.add_argument(
        "--report_dir",
        type=str,
        default="/home/gilio/LTX-Video/report_final",
        help="Base directory containing report folders"
    )
    parser.add_argument(
        "--benchmark_output_dir",
        type=str,
        default="/home/gilio/LTX-Video/benchmark_results",
        help="Base directory for benchmark results"
    )
    parser.add_argument(
        "--sae_base_path",
        type=str,
        default="/home/gilio/LTX-Video/steering_ltx/sae_check_point.json",
        help="Base path for SAE checkpoints (used in YAML config)"
    )
    parser.add_argument(
        "--sae_map_file",
        type=str,
        default="/home/gilio/LTX-Video/sae_check_point.json",
        help="Path to JSON file containing SAE checkpoint paths per group (for SteeringManager)"
    )
    parser.add_argument(
        "--pipeline_config",
        type=str,
        default="/home/gilio/LTX-Video/configs/ltxv-13b-0.9.7-distilled.yaml",
        help="Path to pipeline config YAML file"
    )
    
    # Experiment parameters
    parser.add_argument(
        "--concepts",
        type=str,
        nargs="+",
        default=None,
        help="Concept categories to test (default: all)"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10, 20],
        help="Top-k values to test"
    )
    parser.add_argument(
        "--strength",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0, 3.0, 5.0, 6.0],
        help="Strength values to test"
    )
    parser.add_argument(
        "--report_type",
        type=str,
        default="FREQ",
        choices=["FREQ", "MASS"],
        help="Report type to use"
    )
    parser.add_argument(
        "--feature_type",
        type=str,
        default="added",
        choices=["added", "removed", "both"],
        help="Feature type to use"
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=None,
        help="Layer indices to use (default: all)"
    )
    
    # Execution options
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only generate configs without running inference"
    )
    parser.add_argument(
        "--inference_script",
        type=str,
        default="steeting_ltx_v1.py",
        help="Path to inference script"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of pairs to process (useful for quick debugging, e.g., --limit 1)"
    )
    parser.add_argument(
        "--diff_filter",
        type=str,
        nargs="+",
        default=None,
        help="Filter pairs by specific diff values (e.g., --diff_filter '+red' 'person_to_firefighter')"
    )
    
    # Inference arguments (passed through, but prompt/seed will be overridden per pair)
    parser.add_argument("--prompt", type=str, default=None, help="Fallback prompt (overridden by master_index)")
    parser.add_argument("--seed", type=int, default=None, help="Fallback seed (overridden by master_index)")
    parser.add_argument("--num_frames", type=int, default=121, help="Number of frames")
    parser.add_argument("--height", type=int, default=704, help="Height")
    parser.add_argument("--width", type=int, default=1216, help="Width")
    parser.add_argument("--num_inference_steps", type=int, default=8, help="Number of inference steps (default: 8 for distilled models)")
    args = parser.parse_args()
    
    # Load master index
    print(f"[MAIN] Loading master index from: {args.master_index}")
    try:
        prompt_map = load_master_index(args.master_index)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("[ERROR] Cannot proceed without master index. Exiting.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Failed to load master index: {e}")
        sys.exit(1)
    
    # Determine concepts to test
    if args.concepts:
        concepts = args.concepts
    else:
        concepts = list(CONCEPT_CATEGORIES.keys())
    
    # Prepare base inference kwargs
    base_inference_kwargs = {
        "pipeline_config": args.pipeline_config,
        "num_frames": args.num_frames,
        "height": args.height,
        "width": args.width,
        "num_inference_steps": args.num_inference_steps,
    }
    
    # Add CLI prompt/seed if provided (will override master_index values)
    if args.prompt:
        base_inference_kwargs["prompt"] = args.prompt
        print(f"[WARNING] CLI prompt provided: '{args.prompt}'")
        print(f"[WARNING] This will override master_index prompts for all pairs (not recommended for benchmarks)")
    if args.seed:
        base_inference_kwargs["seed"] = args.seed
        print(f"[WARNING] CLI seed provided: {args.seed}")
        print(f"[WARNING] This will override master_index seeds for all pairs (not recommended for benchmarks)")
    
    # Run experiments for each concept
    for concept in concepts:
        # Try pairs_dir first, then clean_pairs_dir
        pairs_file = Path(args.pairs_dir) / f"pairs_{concept}.json"
        if not pairs_file.exists():
            pairs_file = Path(args.clean_pairs_dir) / f"clean_pairs_{concept}.json"
        
        if not pairs_file.exists():
            print(f"[WARNING] Pairs file not found: {pairs_file}, skipping...")
            continue
        
        run_benchmark_experiment(
            concept_category=concept,
            pairs_file=str(pairs_file),
            report_base_dir=args.report_dir,
            benchmark_output_dir=args.benchmark_output_dir,
            top_k_values=args.top_k,
            strength_values=args.strength,
            sae_base_path=args.sae_base_path,
            prompt_map=prompt_map,
            sae_map_file=args.sae_map_file,
            report_type=args.report_type,
            feature_type=args.feature_type,
            layer_selection=args.layers,
            dry_run=args.dry_run,
            base_inference_kwargs=base_inference_kwargs,
            limit=args.limit,
            diff_filter=args.diff_filter,
            inference_script=args.inference_script
        )


if __name__ == "__main__":
    main()


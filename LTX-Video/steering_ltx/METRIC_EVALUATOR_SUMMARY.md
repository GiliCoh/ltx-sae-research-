# Metric Evaluator Upgrade Summary

## Overview
Upgraded `benchmark_analyzer.py` from a simple log aggregator to a full **Metric Evaluator** that computes quantitative metrics (LPIPS and X-CLIP) for every generated video.

## Implemented Metrics

### 1. LPIPS (Specificity/Preservation)
- **Purpose**: Measures how well background/style is preserved after steering
- **Implementation**: Uses `lpips` library (AlexNet backbone)
- **Logic**: 
  - Compares steered video vs baseline video (original, same seed, strength=0)
  - Computes average LPIPS distance across all frames
  - **Lower score = better preservation**
- **Function**: `compute_lpips_distance()`

### 2. X-CLIP (Causality/Success)
- **Purpose**: Measures how well the edit reflects the target concept
- **Implementation**: Uses `transformers` library (microsoft/xclip-base-patch32)
- **Logic**:
  - Computes video-text similarity between steered video and target prompt
  - Retrieves target prompt from `master_index.json` using `target_id`
  - **Higher score = more successful edit**
- **Function**: `compute_xclip_score()`

## Workflow

1. **Video Collection**: Iterates through benchmark output directory structure
   - Structure: `benchmark_dir / concept / diff / top{k}_strength{s} / pair_id / video.mp4`

2. **Metadata Loading**: 
   - Loads `pair_metadata.json` to get source_id, target_id, target_prompt
   - Loads `master_index.json` for prompt lookups

3. **Baseline Video Finding**:
   - Searches for baseline video (original, unsteered) using source_id
   - Supports multiple naming patterns

4. **Metric Computation**:
   - Loads video frames (up to `max_frames`)
   - Computes LPIPS (if baseline available)
   - Computes X-CLIP (using target prompt)

5. **Results Saving**:
   - Saves metrics to `metrics.json` in each experiment directory
   - Aggregates all results to CSV and generates reports

## Visualization

### Pareto Frontier Scatter Plot
- **X-Axis**: LPIPS (Specificity - Lower is Better)
- **Y-Axis**: X-CLIP (Causality/Success - Higher is Better)
- **Color/Hue**: Top-K value (to identify best performing K)
- **Purpose**: Identify the "sweet spot" where preservation and success are balanced

## Key Functions

### `collect_and_evaluate_videos()`
Main function that:
- Loads master index
- Initializes LPIPS and X-CLIP models
- Iterates through all videos
- Computes metrics for each video
- Saves metrics to JSON files

### `evaluate_video_metrics()`
Evaluates metrics for a single video:
- Loads video frames
- Computes LPIPS (if baseline available)
- Computes X-CLIP (using target prompt)
- Returns dictionary with scores

### `plot_pareto_frontier()`
Generates scatter plot:
- Filters valid metrics
- Colors by top-k value
- Creates publication-ready visualization

### `generate_metrics_report()`
Creates comprehensive text report:
- Summary statistics
- Metrics by top-k
- Metrics by strength
- Best configurations (Pareto optimal)

## Dependencies

Required Python packages:
```bash
pip install lpips
pip install transformers
pip install pandas
pip install matplotlib
pip install seaborn
pip install imageio
pip install opencv-python
pip install torch
```

## Usage

```bash
python benchmark_analyzer.py \
    --benchmark_dir /home/gilio/LTX-Video/benchmark_results \
    --master_index /home/gilio/LTX-Video/make_prompt/master_index.json \
    --baseline_dir /home/gilio/LTX-Video/baseline_videos \
    --output_dir /home/gilio/LTX-Video/benchmark_analysis \
    --device cuda \
    --max_frames 16 \
    --concept profession
```

## Output Structure

### Per-Experiment Directory
```
benchmark_results/profession/person_to_firefighter/top1_strength0.5/10058_to_10059/
├── video_output_*.mp4
├── pair_metadata.json
└── metrics.json          # NEW: Contains LPIPS and X-CLIP scores
```

### Analysis Directory
```
benchmark_analysis/
├── metrics_results.csv      # All metrics data
├── metrics_report.txt       # Comprehensive statistics
├── pareto_frontier.png      # Scatter plot visualization
└── profession/              # Per-concept analysis
    ├── metrics_report.txt
    └── pareto_frontier.png
```

## Metrics JSON Format

```json
{
  "lpips": 0.1234,
  "xclip": 2.5678
}
```

- `lpips`: Average LPIPS distance (lower = better preservation)
- `xclip`: X-CLIP similarity score (higher = better edit success)

## Error Handling

- Gracefully handles missing baseline videos (skips LPIPS)
- Handles missing target prompts (skips X-CLIP)
- Logs warnings for failed computations
- Continues processing even if individual videos fail

## Performance Considerations

- Uses GPU (CUDA) by default for faster computation
- Limits frame count (`max_frames`) to balance accuracy and speed
- Processes videos sequentially (can be parallelized if needed)
- Models are loaded once and reused for all videos

## Future Enhancements

Potential improvements:
- Parallel video processing
- Caching of baseline video frames
- Additional metrics (e.g., FVD, CLIPScore)
- Interactive visualization dashboard
- Batch processing optimization


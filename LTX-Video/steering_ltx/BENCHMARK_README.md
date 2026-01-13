# Top-K Feature Steering Benchmark

This benchmark system tests steering effectiveness using different top-k feature selections (1, 3, 5, 10, 20) from reports with varying strength values.

## Components

1. **benchmark_report_parser.py** - Parses report files and extracts top-k features by layer
2. **benchmark_config_generator.py** - Generates YAML steering configs from parsed features
3. **benchmark_runner.py** - Orchestrates experiments across all pairs and configurations
4. **benchmark_analyzer.py** - Metric evaluator that computes LPIPS (Specificity) and X-CLIP (Causality/Success) scores

## Quick Start

### 1. Test the Pipeline

```bash
cd /home/gilio/LTX-Video/steering_ltx
python test_benchmark.py
```

This will test:
- Report parsing
- Report file finding
- Config generation

### 2. Run a Single Concept Benchmark

```bash
python benchmark_runner.py \
    --concepts profession \
    --top_k 1 3 5 \
    --strength 1.0 2.0 3.0 \
    --report_type FREQ \
    --feature_type added \
    --master_index /home/gilio/LTX-Video/make_prompt/master_index.json
```

**Note**: The `--prompt` argument is not needed. The runner automatically fetches the correct prompt for each pair from `master_index.json` using the source ID.

### 3. Run Full Benchmark (All Concepts)

```bash
python benchmark_runner.py \
    --top_k 1 3 5 10 20 \
    --strength 0.5 1.0 2.0 3.0 5.0 6.0 \
    --report_type FREQ \
    --master_index /home/gilio/LTX-Video/make_prompt/master_index.json
```

**Note**: Each video uses its own prompt from the master index, ensuring scientifically valid comparisons.

### 4. Dry Run (Generate Configs Only)

```bash
python benchmark_runner.py \
    --concepts profession \
    --top_k 1 3 \
    --strength 2.0 \
    --dry_run
```

### 5. Quick Test with Limited Pairs

```bash
# Test with just 1 pair (useful for debugging)
python benchmark_runner.py \
    --concepts profession \
    --top_k 1 \
    --strength 2.0 \
    --limit 1 \
    --master_index /home/gilio/LTX-Video/make_prompt/master_index.json
```

### 6. Filter by Specific Diff Values

```bash
# Only process pairs with specific concept differences
python benchmark_runner.py \
    --concepts color \
    --top_k 1 3 5 \
    --strength 2.0 \
    --diff_filter '+red' '+blue' \
    --master_index /home/gilio/LTX-Video/make_prompt/master_index.json
```

### 7. Evaluate Metrics (LPIPS and X-CLIP)

```bash
python benchmark_analyzer.py \
    --benchmark_dir /home/gilio/LTX-Video/benchmark_results \
    --master_index /home/gilio/LTX-Video/make_prompt/master_index.json \
    --baseline_dir /home/gilio/LTX-Video/baseline_videos \
    --output_dir /home/gilio/LTX-Video/benchmark_analysis \
    --device cuda \
    --max_frames 16
```

This will:
- Compute LPIPS scores (Specificity - lower is better)
- Compute X-CLIP scores (Causality/Success - higher is better)
- Save metrics to `metrics.json` in each experiment directory
- Generate Pareto frontier scatter plots
- Create comprehensive metrics reports

## Parameters

### benchmark_runner.py

- `--pairs_dir`: Directory containing pairs JSON files (default: `/home/gilio/LTX-Video/make_prompt/pairs`)
- `--report_dir`: Base directory containing report folders (default: `/home/gilio/LTX-Video/report_final`)
- `--benchmark_output_dir`: Base directory for benchmark results (default: `/home/gilio/LTX-Video/benchmark_results`)
- `--sae_base_path`: Base path for SAE checkpoints (default: `/home/gilio/LTX-Video/steering_ltx/sae_check_point.json`)
- `--concepts`: Concept categories to test (default: all)
- `--top_k`: Top-k values to test (default: `1 3 5 10 20`)
  - **Multiple values supported**: You can specify multiple top-k values in one run, e.g., `--top_k 1 3 5`
  - Example: `--top_k 1 3` will test both top-1 and top-3 features
- `--strength`: Strength multiplier values to test (default: `0.5 1.0 2.0 3.0 5.0 6.0`)
  - **Multiple values supported**: You can specify multiple strength values, e.g., `--strength 1.0 2.0 5.0`
  - **Relative Steering**: Each feature's strength = (Original Score from Report) × (Strength Multiplier)
  - For "added" features: positive strength (adds the feature)
  - For "removed" features: negative strength (suppresses the feature)
- `--report_type`: Report type to use - `FREQ` or `MASS` (default: `FREQ`)
- `--feature_type`: Feature type to use - `added`, `removed`, or `both` (default: `added`)
- `--layers`: Layer indices to use (default: all layers)
- `--dry_run`: Only generate configs without running inference
- `--limit`: Limit the number of pairs to process (useful for quick debugging, e.g., `--limit 1`)
- `--diff_filter`: Filter pairs by specific diff values (e.g., `--diff_filter '+red' 'person_to_firefighter'`)
- `--master_index`: Path to master_index.json (required for per-pair prompts/seeds)
- `--prompt`: **Optional** fallback prompt (if not provided, prompts are fetched from master_index.json per pair)
- `--seed`: **Optional** fallback seed (if not provided, seeds are fetched from master_index.json per pair)
- `--num_frames`: Number of frames (default: 121)
- `--height`: Height (default: 704)
- `--width`: Width (default: 1216)

### benchmark_analyzer.py

- `--benchmark_dir`: Base directory containing benchmark results
- `--master_index`: Path to master_index.json (required for X-CLIP evaluation)
- `--baseline_dir`: Directory containing baseline videos (for LPIPS comparison)
- `--output_dir`: Directory to save analysis outputs
- `--concept`: Filter by concept (default: all)
- `--device`: Device to run evaluation on (cuda/cpu, default: cuda)
- `--max_frames`: Maximum frames to use for evaluation (default: 16)

## Output Structure

```
benchmark_results/
├── profession/
│   ├── person_to_firefighter/
│   │   ├── top1_strength0.5/
│   │   │   ├── config_top1_strength0.5.yaml
│   │   │   ├── video_output_*.mp4
│   │   │   └── metadata.json
│   │   ├── top1_strength1.0/
│   │   └── ...
│   └── person_to_police_officer/
│       └── ...
├── color/
└── ...
```

## Analysis Output

```
benchmark_results/
├── profession/
│   ├── person_to_firefighter/
│   │   ├── top1_strength0.5/
│   │   │   ├── 10058_to_10059/
│   │   │   │   ├── video_output_*.mp4
│   │   │   │   ├── pair_metadata.json
│   │   │   │   └── metrics.json        # LPIPS and X-CLIP scores
│   │   │   └── ...
│   │   └── ...
│   └── ...

benchmark_analysis/
├── metrics_results.csv      # All metrics data
├── metrics_report.txt       # Metrics statistics
├── pareto_frontier.png      # LPIPS vs X-CLIP scatter plot
└── profession/              # Per-concept analysis
    ├── metrics_report.txt
    └── pareto_frontier.png
```

## Example Workflow

1. **Generate configs for testing:**
   ```bash
   python benchmark_runner.py \
       --concepts profession \
       --top_k 1 3 \
       --strength 2.0 \
       --dry_run
   ```

2. **Run a small experiment:**
   ```bash
   python benchmark_runner.py \
       --concepts profession \
       --top_k 1 3 5 \
       --strength 1.0 2.0 \
       --master_index /home/gilio/LTX-Video/make_prompt/master_index.json
   ```
   
   **Note**: Each pair automatically uses its correct prompt and seed from the master index.

3. **Evaluate metrics:**
   ```bash
   python benchmark_analyzer.py \
       --benchmark_dir /home/gilio/LTX-Video/benchmark_results \
       --master_index /home/gilio/LTX-Video/make_prompt/master_index.json \
       --baseline_dir /home/gilio/LTX-Video/baseline_videos \
       --output_dir /home/gilio/LTX-Video/benchmark_analysis \
       --concept profession
   ```

5. **Run full benchmark:**
   ```bash
   python benchmark_runner.py \
       --top_k 1 3 5 10 20 \
       --strength 0.5 1.0 2.0 3.0 5.0 6.0 \
       --master_index /home/gilio/LTX-Video/make_prompt/master_index.json
   ```
   
   **Note**: The `--prompt` argument is not needed. Each video uses its own prompt from the master index.

## Metrics

### LPIPS (Specificity/Preservation)
- **What**: Learned Perceptual Image Patch Similarity
- **Measures**: How well background/style is preserved (lower is better)
- **Comparison**: Steered video vs Baseline video (same seed, strength=0)
- **Range**: Typically 0.0 to 1.0+

### X-CLIP (Causality/Success)
- **What**: Video-Text Similarity using X-CLIP model
- **Measures**: How well the edit reflects the target concept (higher is better)
- **Comparison**: Steered video vs Target text prompt
- **Range**: Typically -10 to +10 (cosine similarity)

### Pareto Frontier
The scatter plot (LPIPS vs X-CLIP) helps identify the "sweet spot" where:
- LPIPS is low (good preservation)
- X-CLIP is high (successful edit)
- Different top-k values are color-coded for comparison

## Performance Optimization

### Model Loading Overhead

**Current Limitation**: The inference script (`steering_ltx_global.py`) loads the model weights for each video generation. This means:
- Each video generation requires a full model load (~30-60 seconds per video)
- For large-scale experiments with many videos, this can be time-consuming

**Solutions**:
1. **Multiple Top-K in One Run**: Test multiple top-k values together to reduce total runs
   ```bash
   # Test top-k 1, 3, and 5 in a single run
   python benchmark_runner.py --concepts profession --top_k 1 3 5 --strength 2.0
   ```
2. **Parallel Processing**: Use SLURM job arrays to run multiple experiments in parallel
   ```bash
   # Example: Run 10 pairs in parallel
   sbatch --array=0-9 sae_main.sbatch
   ```
3. **Limit Testing**: Use `--limit` to test on a subset first
   ```bash
   python benchmark_runner.py --concepts profession --top_k 1 3 --strength 2.0 --limit 5
   ```

**Note**: While the model still loads for each video, grouping multiple top-k values in one run reduces the number of separate script executions needed.

## Notes

### Prompt and Seed Priority

The runner uses the following priority for prompts and seeds:

1. **CLI Override (if provided)**: If `--prompt` or `--seed` are provided via CLI, they override the master index values for all pairs. **Note**: This is typically NOT desired for benchmark runs, as it would use the same prompt/seed for all pairs.

2. **Master Index (Default)**: If `--prompt` or `--seed` are NOT provided, the runner automatically looks up the prompt and seed from `master_index.json` using the source ID for each pair. This ensures each video uses its correct original prompt and seed for scientifically valid comparisons.

**For normal benchmark runs**: Do NOT provide `--prompt` or `--seed`. The runner will automatically fetch the correct values from the master index for each pair. This is the desired behavior for full benchmarks.

### Other Notes

- The system preserves 0-based indexing: report layers (0-11) map directly to group indices (0-11) in the config
- Each experiment generates a unique config file
- Results are organized by concept, diff, experiment configuration, and pair ID
- Metrics are saved to `metrics.json` in each experiment directory
- The analyzer generates Pareto frontier plots and comprehensive metrics reports
- Requires `lpips` and `transformers` libraries for metric computation

## Troubleshooting

- **Report not found**: Check that report files follow the naming pattern `report_{diff}_{type}.txt`
- **Config generation fails**: Verify the report file format matches expected structure
- **Inference fails**: Check that all required arguments are provided (especially `--prompt`)
- **Import errors**: Make sure you're running from the `steering_ltx` directory or adjust Python path


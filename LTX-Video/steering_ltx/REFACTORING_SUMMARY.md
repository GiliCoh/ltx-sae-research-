# Benchmark Runner Refactoring Summary

## Overview
Refactored `benchmark_runner.py` to support dynamic, per-video prompts and seeds using a master lookup index. This ensures scientifically valid comparisons between original and steered videos.

## Key Changes

### 1. Master Index Loading
- **New Function**: `load_master_index(master_index_path: str)`
  - Loads `master_index.json` and creates a fast lookup dictionary
  - Returns: `Dict[int, Dict[str, Any]]` mapping `id -> {'prompt': str, 'seed': int, 'metadata': dict}`
  - Provides O(1) lookup for prompts and seeds

### 2. Enhanced Pairs Loading
- **Updated Function**: `load_pairs(pairs_file: str)`
  - Now supports both formats:
    - **Dict format**: `[{"id_source": int, "id_target": int, "diff": str, ...}, ...]`
    - **Clean pairs format**: `[[id_source, id_target], ...]`
  - Automatically detects and converts clean pairs format to dict format

### 3. Per-Pair Processing
- **Refactored**: `run_benchmark_experiment()`
  - **Before**: Iterated only over unique diffs, used single global prompt/seed
  - **After**: Iterates through actual pairs, uses per-video prompts/seeds
  
  **New Flow**:
  1. Load pairs from JSON file
  2. For each pair:
     - Extract `id_source` and `id_target`
     - Look up `source_prompt` and `source_seed` from master index
     - Look up `target_prompt` from master index (for evaluation)
     - Use `source_prompt` and `source_seed` for inference
     - Save `target_prompt` in metadata for X-CLIP evaluation

### 4. Metadata Saving
- **New Function**: `save_pair_metadata()`
  - Saves pair metadata to `pair_metadata.json` in each experiment directory
  - Contains:
    - `pair_id`: Unique identifier (e.g., "10058_to_10059")
    - `source_id`: Source video ID
    - `target_id`: Target video ID
    - `source_prompt`: Prompt used for inference
    - `target_prompt`: Target prompt (for future X-CLIP evaluation)
    - `source_seed`: Seed used for inference (ensures same noise pattern)
    - `diff`: Concept difference

### 5. Safety Checks
- Validates that `id_source` and `id_target` exist in master index
- Skips pairs with missing IDs and logs warnings
- Validates that prompts and seeds are present
- Tracks skipped pairs in summary

### 6. Output Directory Structure
**New structure**:
```
benchmark_results/
├── profession/
│   ├── person_to_firefighter/
│   │   ├── top1_strength0.5/
│   │   │   ├── 10058_to_10059/
│   │   │   │   ├── config_top1_strength0.5.yaml
│   │   │   │   ├── pair_metadata.json
│   │   │   │   └── video_output_*.mp4
│   │   │   ├── 10103_to_10104/
│   │   │   └── ...
│   │   └── top1_strength1.0/
│   │       └── ...
```

### 7. Command-Line Arguments
- **New**: `--master_index`: Path to master_index.json (required)
- **New**: `--clean_pairs_dir`: Alternative directory for clean pairs format
- **Updated**: `--prompt` and `--seed` are now optional fallbacks (overridden by master index)

## Usage Example

```bash
python benchmark_runner.py \
    --concepts profession \
    --top_k 1 3 5 \
    --strength 2.0 \
    --master_index /home/gilio/LTX-Video/make_prompt/master_index.json \
    --pairs_dir /home/gilio/LTX-Video/make_prompt/pairs \
    --num_frames 121 \
    --height 704 \
    --width 1216
```

## Benefits

1. **Scientific Validity**: Each video uses its correct original prompt and seed, ensuring fair comparison
2. **Evaluation Ready**: Target prompts saved in metadata for X-CLIP evaluation
3. **Flexible**: Supports both pairs formats (dict and clean pairs)
4. **Robust**: Comprehensive error handling and validation
5. **Traceable**: Each experiment directory contains complete metadata

## Testing

Run the test script to verify functionality:
```bash
cd /home/gilio/LTX-Video/steering_ltx
python test_runner_refactor.py
```

All tests should pass:
- ✅ Master Index Loading
- ✅ Pairs Loading (both formats)
- ✅ Metadata Saving

## Migration Notes

- **Breaking Change**: `--master_index` is now required (no default fallback)
- **Breaking Change**: `--prompt` and `--seed` are optional and will be overridden per pair
- **Output Structure**: Changed from `diff/exp_name/` to `diff/exp_name/pair_id/`


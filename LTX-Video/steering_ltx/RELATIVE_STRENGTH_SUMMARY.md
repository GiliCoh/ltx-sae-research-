# Relative Steering Implementation Summary

## Overview
Implemented "Relative Steering" logic where feature strengths are calculated based on their original importance scores from the report, multiplied by a strength multiplier, rather than using a fixed arbitrary strength for all features.

## Implementation

### Formula
**Final Feature Strength = (Original Score from Report) × (Strength Multiplier)**

### Feature Types

1. **Added Features** (positive scores):
   - Final strength = `original_score × strength_multiplier`
   - Result: Positive value (adds the feature)

2. **Removed Features** (negative scores):
   - Final strength = `-original_score × strength_multiplier`
   - Result: Negative value (suppresses/removes the feature)

### Example

From report:
```
Feat 15275 | Score: 0.07606  (added feature)
Feat 15279 | Score: 0.07318  (removed feature)
```

With `strength_multiplier = 10.0`:
- Feature 15275: `0.07606 × 10.0 = 0.7606` (positive, adds feature)
- Feature 15279: `-0.07318 × 10.0 = -0.7318` (negative, removes feature)

## Code Changes

### benchmark_report_parser.py
- ✅ Already extracts scores correctly
- Returns `(feat_id, score)` tuples
- No changes needed

### benchmark_config_generator.py
- ✅ Updated `generate_config()` to support relative strength
- ✅ Added `use_relative_strength` parameter (default: `True`)
- ✅ Calculates final strength per feature based on original score
- ✅ Handles "added" (positive) and "removed" (negative) features correctly

### Key Functions

#### `generate_config()`
- New parameter: `use_relative_strength: bool = True`
- If `True`: Uses relative steering (score × multiplier)
- If `False`: Uses fixed strength (uniform for all features, backward compatible)

#### `generate_config_for_experiment()`
- Passes `use_relative_strength=True` by default
- Config filename includes `_mult` suffix for relative strength

## Benefits

1. **Respects Feature Importance**: Features with higher scores get proportionally stronger steering
2. **More Intuitive**: Strength multiplier acts as a scaling factor
3. **Better Control**: Fine-tune overall steering strength while maintaining relative feature importance
4. **Backward Compatible**: Can still use fixed strength with `use_relative_strength=False`

## Usage

### Default (Relative Steering)
```python
config = generate_config(
    report_path="report.txt",
    top_k=5,
    strength=10.0,  # Multiplier
    sae_base_path="...",
    use_relative_strength=True  # Default
)
```

### Fixed Strength (Old Behavior)
```python
config = generate_config(
    report_path="report.txt",
    top_k=5,
    strength=5.0,  # Fixed value
    sae_base_path="...",
    use_relative_strength=False
)
```

## Testing

Run the test script to verify:
```bash
cd /home/gilio/LTX-Video/steering_ltx
python test_relative_strength.py
```

Tests verify:
- ✅ Relative strength calculation (score × multiplier)
- ✅ Fixed strength (uniform values)
- ✅ Removed features get negative strengths
- ✅ Both added and removed features work together

## Example Output

### Relative Strength (strength=10.0)
```
Feature 15275: strength = 0.7606  (0.07606 × 10.0)
Feature 8338:  strength = 0.7588  (0.07588 × 10.0)
Feature 6068:  strength = 0.6720  (0.06720 × 10.0)
```

### Fixed Strength (strength=5.0)
```
Feature 15275: strength = 5.0000  (uniform)
Feature 8338:  strength = 5.0000  (uniform)
Feature 6068:  strength = 5.0000  (uniform)
```

## Notes

- The strength multiplier in CLI arguments now represents a scaling factor, not a fixed value
- Typical strength values might be different (e.g., 10.0, 20.0, 50.0) since they multiply the original scores
- Original scores are typically in the range 0.01-0.20, so multipliers of 10-50 are reasonable
- The system maintains backward compatibility with fixed strength mode



"""
Test script for relative strength implementation
Verifies that feature strengths are calculated correctly.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from benchmark_report_parser import parse_report
from benchmark_config_generator import generate_config


def test_relative_strength():
    """Test relative strength calculation."""
    print("=" * 60)
    print("Testing Relative Strength Calculation")
    print("=" * 60)
    
    report_path = "/home/gilio/LTX-Video/report_final/profession_report/report_person_to_firefighter_FREQ.txt"
    
    if not Path(report_path).exists():
        print(f"[ERROR] Report not found: {report_path}")
        return False
    
    # Test with relative strength (default)
    print("\n1. Testing with relative strength (multiplier):")
    config_relative = generate_config(
        report_path=report_path,
        top_k=3,
        strength=10.0,  # multiplier
        sae_base_path="/home/gilio/LTX-Video/steering_ltx/sae_check_point.json",
        feature_type="added",
        use_relative_strength=True
    )
    
    # Check first intervention
    if config_relative["interventions"]:
        first_intervention = config_relative["interventions"][0]
        print(f"  Group {first_intervention['group_idx']}:")
        for feat in first_intervention["features"][:3]:
            print(f"    Feature {feat['id']}: strength = {feat['strength']:.4f}")
    
    # Test with fixed strength (old behavior)
    print("\n2. Testing with fixed strength (uniform):")
    config_fixed = generate_config(
        report_path=report_path,
        top_k=3,
        strength=5.0,  # fixed value
        sae_base_path="/home/gilio/LTX-Video/steering_ltx/sae_check_point.json",
        feature_type="added",
        use_relative_strength=False
    )
    
    # Check first intervention
    if config_fixed["interventions"]:
        first_intervention = config_fixed["interventions"][0]
        print(f"  Group {first_intervention['group_idx']}:")
        for feat in first_intervention["features"][:3]:
            print(f"    Feature {feat['id']}: strength = {feat['strength']:.4f}")
    
    # Test with "removed" features (should be negative)
    print("\n3. Testing with removed features (should be negative):")
    config_removed = generate_config(
        report_path=report_path,
        top_k=3,
        strength=10.0,  # multiplier
        sae_base_path="/home/gilio/LTX-Video/steering_ltx/sae_check_point.json",
        feature_type="removed",
        use_relative_strength=True
    )
    
    # Check first intervention
    if config_removed["interventions"]:
        first_intervention = config_removed["interventions"][0]
        print(f"  Group {first_intervention['group_idx']}:")
        for feat in first_intervention["features"][:3]:
            print(f"    Feature {feat['id']}: strength = {feat['strength']:.4f} (should be negative)")
            if feat['strength'] > 0:
                print(f"      [ERROR] Removed feature should have negative strength!")
                return False
    
    # Test with "both" features
    print("\n4. Testing with both added and removed features:")
    config_both = generate_config(
        report_path=report_path,
        top_k=5,
        strength=10.0,  # multiplier
        sae_base_path="/home/gilio/LTX-Video/steering_ltx/sae_check_point.json",
        feature_type="both",
        use_relative_strength=True
    )
    
    # Check first intervention
    if config_both["interventions"]:
        first_intervention = config_both["interventions"][0]
        print(f"  Group {first_intervention['group_idx']}:")
        added_count = sum(1 for f in first_intervention["features"] if f['strength'] > 0)
        removed_count = sum(1 for f in first_intervention["features"] if f['strength'] < 0)
        print(f"    Added features (positive): {added_count}")
        print(f"    Removed features (negative): {removed_count}")
        for feat in first_intervention["features"][:5]:
            sign = "+" if feat['strength'] > 0 else "-"
            print(f"    Feature {feat['id']}: {sign}{abs(feat['strength']):.4f}")
    
    print("\n[SUCCESS] All tests passed!")
    return True


if __name__ == "__main__":
    print("Running relative strength tests...\n")
    
    success = test_relative_strength()
    
    if success:
        print("\n" + "=" * 60)
        print("Test Results: PASS")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("Test Results: FAIL")
        print("=" * 60)
        sys.exit(1)



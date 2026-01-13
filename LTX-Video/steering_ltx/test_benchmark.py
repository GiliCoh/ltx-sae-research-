"""
Test script for benchmark pipeline
Tests a single experiment to verify the workflow.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from benchmark_report_parser import parse_report, find_report_file
from benchmark_config_generator import generate_config, save_config


def test_report_parser():
    """Test report parsing."""
    print("=" * 60)
    print("Testing Report Parser")
    print("=" * 60)
    
    report_path = "/home/gilio/LTX-Video/report_final/profession_report/report_person_to_firefighter_FREQ.txt"
    
    if not Path(report_path).exists():
        print(f"[ERROR] Report not found: {report_path}")
        return False
    
    # Test parsing
    parsed = parse_report(report_path, top_k=5, feature_type="added")
    
    print(f"\nParsed {len(parsed)} layers")
    for layer_idx in sorted(parsed.keys()):
        added = parsed[layer_idx]["added"]
        removed = parsed[layer_idx]["removed"]
        print(f"Layer {layer_idx}: {len(added)} added, {len(removed)} removed")
        if added:
            print(f"  Top added: {added[0]}")
    
    return True


def test_config_generator():
    """Test config generation."""
    print("\n" + "=" * 60)
    print("Testing Config Generator")
    print("=" * 60)
    
    report_path = "/home/gilio/LTX-Video/report_final/profession_report/report_person_to_firefighter_FREQ.txt"
    sae_base_path = "/home/gilio/LTX-Video/steering_ltx/sae_check_point.json"
    
    if not Path(report_path).exists():
        print(f"[ERROR] Report not found: {report_path}")
        return False
    
    # Test config generation
    config = generate_config(
        report_path=report_path,
        top_k=3,
        strength=2.0,
        sae_base_path=sae_base_path,
        feature_type="added"
    )
    
    print(f"\nGenerated config with {len(config['interventions'])} interventions")
    for intervention in config["interventions"]:
        group_idx = intervention["group_idx"]
        num_features = len(intervention["features"])
        print(f"  Group {group_idx}: {num_features} features")
        if intervention["features"]:
            print(f"    First feature: {intervention['features'][0]}")
    
    # Save test config
    test_output_dir = Path("/home/gilio/LTX-Video/steering_ltx/test_output")
    test_output_dir.mkdir(exist_ok=True)
    test_config_path = test_output_dir / "test_config.yaml"
    save_config(config, str(test_config_path))
    print(f"\nSaved test config to: {test_config_path}")
    
    return True


def test_find_report():
    """Test report finding."""
    print("\n" + "=" * 60)
    print("Testing Report Finder")
    print("=" * 60)
    
    report_dir = "/home/gilio/LTX-Video/report_final/profession_report"
    diff = "person_to_firefighter"
    
    report_path = find_report_file(report_dir, diff, "FREQ")
    
    if report_path:
        print(f"Found report: {Path(report_path).name}")
        return True
    else:
        print(f"Report not found for: {diff}")
        return False


if __name__ == "__main__":
    print("Running benchmark pipeline tests...\n")
    
    results = []
    results.append(("Report Parser", test_report_parser()))
    results.append(("Report Finder", test_find_report()))
    results.append(("Config Generator", test_config_generator()))
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{name}: {status}")
    
    all_passed = all(r[1] for r in results)
    print(f"\nOverall: {'PASS' if all_passed else 'FAIL'}")


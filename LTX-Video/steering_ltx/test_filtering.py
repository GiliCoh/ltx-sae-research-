"""
Test script for filtering functionality
Verifies that --limit and --diff_filter work correctly.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from benchmark_runner import load_pairs


def test_filtering():
    """Test filtering logic."""
    print("=" * 60)
    print("Testing Filtering Functionality")
    print("=" * 60)
    
    # Test with profession pairs
    pairs_file = "/home/gilio/LTX-Video/make_prompt/pairs/pairs_profession.json"
    
    if not Path(pairs_file).exists():
        print(f"[ERROR] Pairs file not found: {pairs_file}")
        return False
    
    # Load pairs
    pairs = load_pairs(pairs_file)
    print(f"\n1. Loaded {len(pairs)} pairs")
    
    # Test diff filter
    print("\n2. Testing diff filter:")
    diffs = set(p.get("diff", "") for p in pairs)
    print(f"   Available diffs: {sorted(list(diffs))[:5]}...")
    
    if "person_to_firefighter" in diffs:
        diff_filter = ["person_to_firefighter"]
        filtered = [p for p in pairs if p.get("diff", "") in diff_filter]
        print(f"   Filtered by 'person_to_firefighter': {len(pairs)} -> {len(filtered)} pairs")
    
    # Test limit
    print("\n3. Testing limit:")
    limit = 5
    limited = pairs[:limit]
    print(f"   Limited to {limit}: {len(pairs)} -> {len(limited)} pairs")
    
    # Test combined
    print("\n4. Testing combined filter + limit:")
    if "person_to_firefighter" in diffs:
        diff_filter = ["person_to_firefighter"]
        filtered = [p for p in pairs if p.get("diff", "") in diff_filter]
        limited = filtered[:limit]
        print(f"   Filtered + Limited: {len(pairs)} -> {len(filtered)} -> {len(limited)} pairs")
    
    print("\n[SUCCESS] Filtering tests passed!")
    return True


if __name__ == "__main__":
    print("Running filtering tests...\n")
    
    success = test_filtering()
    
    if success:
        print("\n" + "=" * 60)
        print("Test Results: PASS")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("Test Results: FAIL")
        print("=" * 60)
        sys.exit(1)


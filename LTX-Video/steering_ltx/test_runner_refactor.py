"""
Test script for refactored benchmark_runner.py
Tests master index loading and pair processing.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from benchmark_runner import load_master_index, load_pairs, save_pair_metadata


def test_master_index_loading():
    """Test master index loading."""
    print("=" * 60)
    print("Testing Master Index Loading")
    print("=" * 60)
    
    master_index_path = "/home/gilio/LTX-Video/make_prompt/master_index.json"
    
    if not Path(master_index_path).exists():
        print(f"[ERROR] Master index not found: {master_index_path}")
        return False
    
    try:
        prompt_map = load_master_index(master_index_path)
        
        # Test a few lookups
        test_ids = [10000, 10001, 10058, 10059]
        print(f"\nLoaded {len(prompt_map)} entries")
        print("\nSample lookups:")
        for vid_id in test_ids:
            if vid_id in prompt_map:
                info = prompt_map[vid_id]
                print(f"  ID {vid_id}:")
                print(f"    Prompt: {info['prompt'][:50]}...")
                print(f"    Seed: {info['seed']}")
            else:
                print(f"  ID {vid_id}: NOT FOUND")
        
        return True
    except Exception as e:
        print(f"[ERROR] Failed to load master index: {e}")
        return False


def test_pairs_loading():
    """Test pairs loading (both formats)."""
    print("\n" + "=" * 60)
    print("Testing Pairs Loading")
    print("=" * 60)
    
    # Test dict format
    pairs_file_dict = "/home/gilio/LTX-Video/make_prompt/pairs/pairs_profession.json"
    if Path(pairs_file_dict).exists():
        pairs = load_pairs(pairs_file_dict)
        print(f"\nDict format: Loaded {len(pairs)} pairs")
        if pairs:
            print(f"  First pair: {pairs[0]}")
    
    # Test clean pairs format
    pairs_file_clean = "/home/gilio/LTX-Video/make_prompt/clean_pairs/clean_pairs_profession.json"
    if Path(pairs_file_clean).exists():
        pairs = load_pairs(pairs_file_clean)
        print(f"\nClean pairs format: Loaded {len(pairs)} pairs")
        if pairs:
            print(f"  First pair: {pairs[0]}")
    
    return True


def test_metadata_saving():
    """Test metadata saving."""
    print("\n" + "=" * 60)
    print("Testing Metadata Saving")
    print("=" * 60)
    
    test_dir = Path("/home/gilio/LTX-Video/steering_ltx/test_output/metadata_test")
    test_dir.mkdir(parents=True, exist_ok=True)
    
    save_pair_metadata(
        output_dir=str(test_dir),
        pair_id="10058_to_10059",
        source_id=10058,
        target_id=10059,
        source_prompt="A person playing guitar",
        target_prompt="A firefighter playing guitar",
        source_seed=703908,
        diff="person_to_firefighter"
    )
    
    metadata_file = test_dir / "pair_metadata.json"
    if metadata_file.exists():
        print(f"\nSaved metadata to: {metadata_file}")
        import json
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        print(f"  Content: {json.dumps(metadata, indent=2)}")
        return True
    else:
        print(f"[ERROR] Metadata file not created")
        return False


if __name__ == "__main__":
    print("Running refactored benchmark_runner tests...\n")
    
    results = []
    results.append(("Master Index Loading", test_master_index_loading()))
    results.append(("Pairs Loading", test_pairs_loading()))
    results.append(("Metadata Saving", test_metadata_saving()))
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{name}: {status}")
    
    all_passed = all(r[1] for r in results)
    print(f"\nOverall: {'PASS' if all_passed else 'FAIL'}")


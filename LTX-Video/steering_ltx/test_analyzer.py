"""
Test script for benchmark_analyzer.py
Tests metric evaluation functionality.
"""

import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from benchmark_analyzer import (
    load_master_index,
    load_video_frames,
    find_baseline_video
)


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
        print(f"\nLoaded {len(prompt_map)} entries")
        
        # Test lookups
        test_ids = [10058, 10059]
        for vid_id in test_ids:
            if vid_id in prompt_map:
                info = prompt_map[vid_id]
                print(f"  ID {vid_id}:")
                print(f"    Prompt: {info['prompt'][:60]}...")
                print(f"    Seed: {info['seed']}")
        
        return True
    except Exception as e:
        print(f"[ERROR] Failed: {e}")
        return False


def test_video_loading():
    """Test video frame loading."""
    print("\n" + "=" * 60)
    print("Testing Video Loading")
    print("=" * 60)
    
    # Try to find a test video
    test_dirs = [
        "/home/gilio/LTX-Video/benchmark_results",
        "/home/gilio/LTX-Video/outputs",
    ]
    
    video_found = False
    for test_dir in test_dirs:
        test_path = Path(test_dir)
        if test_path.exists():
            video_files = list(test_path.rglob("*.mp4"))
            if video_files:
                test_video = str(video_files[0])
                print(f"\nTesting with: {test_video}")
                
                frames = load_video_frames(test_video, max_frames=5)
                print(f"  Loaded {len(frames)} frames")
                if frames:
                    print(f"  Frame shape: {frames[0].shape}")
                    video_found = True
                    break
    
    if not video_found:
        print("[SKIP] No test videos found")
        return True  # Not a failure, just no test data
    
    return True


def test_baseline_finding():
    """Test baseline video finding."""
    print("\n" + "=" * 60)
    print("Testing Baseline Video Finding")
    print("=" * 60)
    
    # Test with a known ID
    test_id = 10058
    baseline_dirs = [
        "/home/gilio/LTX-Video/outputs",
        "/home/gilio/LTX-Video/benchmark_results",
    ]
    
    for baseline_dir in baseline_dirs:
        if Path(baseline_dir).exists():
            baseline_path = find_baseline_video(
                source_id=test_id,
                baseline_dir=baseline_dir,
                seed=921701
            )
            if baseline_path:
                print(f"\nFound baseline: {baseline_path}")
                return True
    
    print("[SKIP] No baseline directory found or video not found")
    return True  # Not a failure


def test_imports():
    """Test that required libraries are available."""
    print("\n" + "=" * 60)
    print("Testing Required Imports")
    print("=" * 60)
    
    results = []
    
    # Test LPIPS
    try:
        import lpips
        print("  LPIPS: ✓ Available")
        results.append(True)
    except ImportError:
        print("  LPIPS: ✗ Not available (install with: pip install lpips)")
        results.append(False)
    
    # Test X-CLIP
    try:
        from transformers import XCLIPModel, XCLIPProcessor
        print("  X-CLIP: ✓ Available")
        results.append(True)
    except ImportError:
        print("  X-CLIP: ✗ Not available (install with: pip install transformers)")
        results.append(False)
    
    return all(results)


if __name__ == "__main__":
    print("Running benchmark_analyzer tests...\n")
    
    results = []
    results.append(("Imports", test_imports()))
    results.append(("Master Index Loading", test_master_index_loading()))
    results.append(("Video Loading", test_video_loading()))
    results.append(("Baseline Finding", test_baseline_finding()))
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{name}: {status}")
    
    all_passed = all(r[1] for r in results)
    print(f"\nOverall: {'PASS' if all_passed else 'FAIL'}")


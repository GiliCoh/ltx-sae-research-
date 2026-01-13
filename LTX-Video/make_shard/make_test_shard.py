#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
One-Shot Script: Reads ONE big manifest (test_allT), splits it by 't' in memory,
and creates physical shards (npy) + index files for each 't' separately.
"""
import os, sys, json, time, csv, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np

# Geometry (LTX)
D = 4096
# T, F, H, W will be inferred or standard
T_MAX = 8 

def log(msg): print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

# ----------------- READER & ROUTER -----------------
def build_routing_from_big_manifest(manifest_path: Path):
    """
    Reads the big manifest, buckets rows by 't', returns routing info.
    """
    log(f"Reading source manifest: {manifest_path}")
    
    # Mappings
    per_shard_rows = defaultdict(list)     # "test_t0": [rows...]
    per_video_routes = defaultdict(lambda: defaultdict(list)) # vid -> "test_t0" -> indices
    
    meta_header = None
    
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            rec = json.loads(s)
            
            if "__meta__" in rec:
                meta_header = rec
                continue
            
            # Extract info
            vid = int(rec["video_id"])
            t = int(rec["t"])
            f_idx = int(rec["frame"])
            h = int(rec["h"])
            w = int(rec["w"])
            
            shard_name = f"test_t{t}"
            
            # Current row index in this specific shard
            row_idx = len(per_shard_rows[shard_name])
            
            # Store row data
            per_shard_rows[shard_name].append((vid, t, f_idx, h, w))
            
            # Routing for worker
            per_video_routes[vid][shard_name].append((row_idx, t, f_idx, h, w))

    return per_shard_rows, per_video_routes, meta_header

# ----------------- WORKER LOGIC -----------------
# Globals for worker
_MM = {}
_SHARD_SHAPES = {}
_OUT_DIR = ""
_DTYPE = "fp32"
_DNP = np.float32
imported_torch = False

def _worker_init(init_pack):
    global _MM, _SHARD_SHAPES, _OUT_DIR, _DTYPE, _DNP, imported_torch
    _MM = {}
    _SHARD_SHAPES, _OUT_DIR, _DTYPE = init_pack["shard_shapes"], init_pack["out_dir"], init_pack["dtype"]
    _DNP = np.float16 if _DTYPE == "fp16" else np.float32
    imported_torch = False

def _open_mmap(shard_name: str):
    global _MM
    if shard_name in _MM: return _MM[shard_name]
    data_path = Path(_OUT_DIR) / f"{shard_name}.data.{_DTYPE}.npy"
    mm = np.memmap(data_path, dtype=_DNP, mode="r+", shape=(_SHARD_SHAPES[shard_name], D))
    _MM[shard_name] = mm
    return mm

# Safe torch load
_load_msg = False
def safe_torch_load(p):
    import torch
    global _load_msg
    try:
        return torch.load(str(p), map_location="cpu", weights_only=True)
    except:
        if not _load_msg: _load_msg=True; print("Fallback to normal load")
        return torch.load(str(p), map_location="cpu")

def find_tensor(obj):
    import torch
    if isinstance(obj, torch.Tensor) and obj.ndim==5 and obj.shape[-1]==D: return obj
    if isinstance(obj, dict):
        for v in obj.values():
            r = find_tensor(v)
            if r is not None: return r
    return None

def normalize_t5(t5):
    # Permute to [T, F, H, W, D]
    sizes = list(t5.shape)
    d_idx = sizes.index(D)
    # naive heuristic: usually T is smallest dim (7), F is 11, H/W are 22/38
    # If standard layout:
    if d_idx == 4: return t5 # Already last
    # Just generic permute
    import itertools
    idxs = [i for i in range(5) if i!=d_idx]
    # We assume standard LTX dims order helps, but let's trust the user knows logic
    # Here we just put D last.
    perm = idxs + [d_idx]
    return t5.permute(*perm).contiguous()

def _process_video(args):
    vid, data_root, routes_for_vid, delta_file = args
    global imported_torch
    if not imported_torch: import torch; imported_torch=True

    path = Path(data_root) / str(vid) / delta_file
    if not path.exists(): return (vid, "MISS", [])

    try:
        obj = safe_torch_load(path)
        t5 = find_tensor(obj)
        if t5 is None: return (vid, "BAD_SHAPE", [])
        
        # Normalize to [..., D] and CPU float
        arr = normalize_t5(t5)
        # We need [T, F, H, W, D] to index
        # Ensure shape matches somewhat? We skip checks for speed.
        
        TD = torch.float16 if _DTYPE == "fp16" else torch.float32
        
        wrote_shards = []
        for shard_name, ops in routes_for_vid.items():
            if not ops: continue
            
            # Vectors
            dst_rows = torch.tensor([x[0] for x in ops], dtype=torch.long)
            ts       = torch.tensor([x[1] for x in ops], dtype=torch.long)
            fs       = torch.tensor([x[2] for x in ops], dtype=torch.long)
            hs       = torch.tensor([x[3] for x in ops], dtype=torch.long)
            ws       = torch.tensor([x[4] for x in ops], dtype=torch.long)

            # Extract
            # Assuming arr is [T, F, H, W, D]
            batch = arr[ts, fs, hs, ws].to(TD).numpy()
            
            # Write
            mm = _open_mmap(shard_name)
            mm[dst_rows.numpy(), :] = batch
            wrote_shards.append(shard_name)
            
        return (vid, "OK", wrote_shards)
    except Exception as e:
        return (vid, f"ERR:{e}", [])

# ----------------- MAIN -----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_manifest", required=True, help="Path to test_allT.index.jsonl")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--delta_file", required=True)
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--jobs", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Read & Split in Memory
    per_shard_rows, per_video_routes, meta = build_routing_from_big_manifest(Path(args.source_manifest))
    
    shard_names = sorted(per_shard_rows.keys())
    log(f"Found {len(shard_names)} distinct time-steps: {shard_names}")
    
    # 2. Prepare Files (NPY + JSONL)
    dtype_np = np.float16 if args.dtype=="fp16" else np.float32
    shard_shapes = {}
    
    for name in shard_names:
        rows = per_shard_rows[name]
        n = len(rows)
        shard_shapes[name] = n
        
        # A. Create NPY
        npy_path = out_dir / f"{name}.data.{args.dtype}.npy"
        log(f"Creating {name} -> {n} rows")
        np.save(npy_path, np.zeros((n, D), dtype=dtype_np), allow_pickle=False)
        
        # B. Auto-Write the mini manifest (so training can find it later)
        jsonl_path = out_dir.parent / "manifest" / f"{name}.index.jsonl"
        jsonl_path.parent.mkdir(exist_ok=True)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            # Write meta if exists
            if meta:
                curr_meta = meta.copy()
                curr_meta["__meta__"]["variant"] = name
                f.write(json.dumps(curr_meta) + "\n")
            # Write rows
            for (vid, t, f_idx, h, w) in rows:
                rec = {"video_id": vid, "t": t, "frame": f_idx, "h": h, "w": w}
                f.write(json.dumps(rec) + "\n")
    
    # 3. Materialize
    all_videos = sorted(per_video_routes.keys())
    log(f"Starting extraction for {len(all_videos)} videos...")
    
    from multiprocessing import Pool
    init_pack = {"shard_shapes": shard_shapes, "out_dir": str(out_dir), "dtype": args.dtype}
    
    with Pool(args.jobs, initializer=_worker_init, initargs=(init_pack,)) as pool:
        for i, res in enumerate(pool.imap_unordered(_process_video, [(v, args.data_root, per_video_routes[v], args.delta_file) for v in all_videos], chunksize=1)):
            if i % 50 == 0:
                print(f".", end="", flush=True)
    
    print("\nDone.")

if __name__ == "__main__":
    main()
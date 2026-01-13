#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, shutil, sys
from pathlib import Path
import numpy as np

def human_bytes(n):
    for u in ["B","KB","MB","GB","TB"]:
        if n < 1024: return f"{n:.2f}{u}"
        n /= 1024
    return f"{n:.2f}PB"

def infer_src_data_path(dir_path: Path, shard_name: str):
    fp16 = dir_path / f"{shard_name}.data.fp16.npy"
    fp32 = dir_path / f"{shard_name}.data.fp32.npy"
    if fp16.exists(): return fp16, np.float16, "fp16"
    if fp32.exists(): return fp32, np.float32, "fp32"
    return None, None, None

def load_summary(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[WARN] cannot read summary {path}: {e}")
        return None

def main():
    ap = argparse.ArgumentParser("Fix raw-memmap shards -> valid .npy with header, and move to destination.")
    ap.add_argument("--src_dir", required=True, help="folder with shards (train_*.data.fp16.npy, *.summary.json, etc.)")
    ap.add_argument("--dst_dir", required=True, help="destination folder, e.g., /groups/azencot_group/ltx-shards-tlast")
    ap.add_argument("--D", type=int, default=4096, help="feature dimension (default 4096)")
    ap.add_argument("--pattern", default="*.summary.json", help="glob to find shard summaries")
    ap.add_argument("--chunk_rows", type=int, default=65536, help="rows per IO chunk")
    ap.add_argument("--overwrite", action="store_true", help="overwrite dst .npy if exists")
    ap.add_argument("--dry_run", action="store_true", help="print actions without writing")
    args = ap.parse_args()

    src = Path(args.src_dir)
    dst = Path(args.dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    summaries = sorted(src.glob(args.pattern))
    if not summaries:
        print(f"[ERR] no summaries found in {src} (pattern={args.pattern})"); sys.exit(2)

    ok, skipped = 0, 0
    for summ in summaries:
        info = load_summary(summ)
        if not info: 
            skipped += 1; 
            continue

        # Accept both keys: some writers use 'name', others infer from filename
        shard_name = info.get("name", summ.stem.replace(".summary",""))
        n = int(info.get("num_tokens", 0))
        if n <= 0:
            print(f"[WARN] {summ.name}: num_tokens=0 -> skip")
            skipped += 1
            continue

        data_path, dtype, suf = infer_src_data_path(src, shard_name)
        if data_path is None:
            print(f"[WARN] missing data for {shard_name} in {src} -> skip")
            skipped += 1
            continue

        out_npy = dst / f"{shard_name}.data.npy"  # 
        if out_npy.exists() and not args.overwrite:
            print(f"[SKIP] exists: {out_npy.name} (use --overwrite)")
        else:
            expected_bytes = n * args.D * np.dtype(dtype).itemsize
            actual_bytes   = data_path.stat().st_size
            if actual_bytes != expected_bytes:
                print(f"[WARN] size mismatch for {data_path.name}: expected {human_bytes(expected_bytes)}, got {human_bytes(actual_bytes)}. Continuing anyway…")

            print(f"[WRITE] {shard_name}: src={data_path.name} -> dst={out_npy} | rows={n}, D={args.D}, dtype={dtype}")
            if not args.dry_run:
            
                mm = np.memmap(data_path, dtype=dtype, mode="r", shape=(n, args.D))

                # write valid npy with header
                from numpy.lib.format import open_memmap
                out = open_memmap(out_npy, dtype=dtype, mode="w+", shape=(n, args.D))

                # copy in chunks
                step = max(1, args.chunk_rows)
                for i in range(0, n, step):
                    j = min(n, i + step)
                    out[i:j] = mm[i:j]
                del out  # flush

        # copy metadata files
        for ext in [".index.csv", ".index.parquet", ".summary.json"]:
            src_meta = src / f"{shard_name}{ext}"
            if src_meta.exists():
                dst_meta = dst / src_meta.name
                if dst_meta.exists() and not args.overwrite:
                    print(f"[SKIP] meta exists: {dst_meta.name}")
                else:
                    print(f"[COPY] {src_meta.name} -> {dst_meta}")
                    if not args.dry_run:
                        shutil.copy2(src_meta, dst_meta)

        ok += 1

    print(f"\n[DONE] converted/moved={ok}, skipped={skipped}, dst={dst}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, time, os, shutil
from pathlib import Path
import numpy as np

def human_bytes(n):
    for u in ["B","KB","MB","GB","TB","PB","EB"]:
        if n < 1024: return f"{n:.2f}{u}"
        n /= 1024
    return f"{n:.2f}ZB"

def load_summary_num_tokens(summary_path: Path) -> int | None:
    try:
        info = json.loads(summary_path.read_text(encoding="utf-8"))
        n = int(info.get("num_tokens", 0))
        return n if n > 0 else None
    except Exception:
        return None

def infer_name_and_dtype(raw_path: Path):
    # תומך בשמות: <name>.data.fp16.npy / <name>.data.fp32.npy
    s = raw_path.name
    if s.endswith(".data.fp16.npy"):
        return s[:-len(".data.fp16.npy")], np.float16, "fp16"
    if s.endswith(".data.fp32.npy"):
        return s[:-len(".data.fp32.npy")], np.float32, "fp32"
    raise ValueError(f"Unsupported raw filename pattern: {raw_path.name} (expected *.data.fp16.npy or *.data.fp32.npy)")

def compute_n_from_filesize(raw_path: Path, D: int, dtype) -> int | None:
    size = raw_path.stat().st_size
    item = np.dtype(dtype).itemsize
    if size % (D * item) != 0:
        return None
    return size // (D * item)

def open_memmap_npy(dst_path: Path, dtype, shape):
    from numpy.lib.format import open_memmap
    return open_memmap(dst_path, dtype=dtype, mode="w+", shape=shape)

def _same_path(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except Exception:
        try:
            return a.resolve() == b.resolve()
        except Exception:
            return str(a) == str(b)

def convert_single_file(raw_path: Path, D: int, chunk_rows: int, log_every_rows: int,
                        overwrite: bool, dry_run: bool, summary_path: Path | None, out_dir: Path | None):
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)

    shard_name, dtype, suf = infer_name_and_dtype(raw_path)
    if summary_path is None:
        summary_path = raw_path.with_name(f"{shard_name}.summary.json")

    out_dir = out_dir or raw_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npy = out_dir / f"{shard_name}.data.npy"

    print(f"[START] file={raw_path}")
    print(f"[INFO] shard_name={shard_name} | dtype={dtype} ({suf}) | D={D}")
    if summary_path.exists():
        print(f"[INFO] summary={summary_path.name} (found)")
    else:
        print(f"[WARN] summary not found; will infer N from file size")

    if out_npy.exists() and not overwrite:
        print(f"[SKIP] exists: {out_npy} (use --overwrite)")
        return

    n = load_summary_num_tokens(summary_path) if summary_path.exists() else None
    if n is None:
        n = compute_n_from_filesize(raw_path, D, dtype)
        print(f"[INFO] inferred N from file size: N={n}")
    if n is None or n <= 0:
        raise ValueError(f"Cannot infer num_tokens. Check --D and summary/file size. raw={raw_path}")

    expected_bytes = n * D * np.dtype(dtype).itemsize
    actual_bytes   = raw_path.stat().st_size
    if actual_bytes != expected_bytes:
        print(f"[WARN] size mismatch: expected {human_bytes(expected_bytes)}, got {human_bytes(actual_bytes)}. Continuing…")

    print(f"[WRITE] {raw_path.name} -> {out_npy.name} | rows={n:,} | chunk_rows={chunk_rows:,} | log_every_rows={log_every_rows:,}")
    if dry_run:
        print("[DRY-RUN] No data written.")
        return

    # קרא raw כ-memmap וכתוב NPY תקני
    t0 = time.time()
    mm = np.memmap(raw_path, dtype=dtype, mode="r", shape=(n, D))
    out = open_memmap_npy(out_npy, dtype=dtype, shape=(n, D))

    step = max(1, int(chunk_rows))
    next_log_at = log_every_rows
    rows_done = 0
    bytes_total = expected_bytes
    last_t = t0
    last_rows = 0

    for i in range(0, n, step):
        j = min(n, i + step)
        out[i:j] = mm[i:j]
        rows_done = j

        # progress logging
        if rows_done >= next_log_at or rows_done == n:
            now = time.time()
            dt_recent = max(1e-6, now - last_t)
            rows_recent = rows_done - last_rows
            rows_per_s = rows_recent / dt_recent
            mb_per_s = (rows_recent * D * np.dtype(dtype).itemsize) / (1024**2 * dt_recent)

            pct = 100.0 * rows_done / n
            bytes_done = rows_done * D * np.dtype(dtype).itemsize
            eta = (n - rows_done) / max(1e-6, rows_per_s)
            print(f"[PROG] {pct:6.2f}% | {rows_done:,}/{n:,} rows | {human_bytes(bytes_done)}/{human_bytes(bytes_total)} | "
                  f"{rows_per_s:,.0f} rows/s | {mb_per_s:,.1f} MB/s | ETA ~ {eta:,.1f}s")

            last_t = now
            last_rows = rows_done
            k = int(rows_done / log_every_rows) + 1
            next_log_at = min(n, k * log_every_rows)

    del out  # flush
    t1 = time.time()
    dur = t1 - t0
    throughput_mb_s = bytes_total / (1024**2) / max(1e-6, dur)
    print(f"[DONE] wrote {out_npy} | time={dur:,.2f}s | avg ~ {throughput_mb_s:,.1f} MB/s")

    # העתקת מטא — בטוחה גם כש-src==dst
    for ext in [".index.csv", ".index.parquet", ".summary.json"]:
        src_meta = raw_path.with_name(f"{shard_name}{ext}")
        if not src_meta.exists():
            continue
        dst_meta = out_dir / src_meta.name

        if _same_path(src_meta, dst_meta):
            print(f"[META] same file, skip: {dst_meta.name}")
            continue

        if dst_meta.exists() and not overwrite:
            print(f"[META] keep existing: {dst_meta.name}")
        else:
            shutil.copy2(src_meta, dst_meta)
            print(f"[META] copied: {src_meta.name} -> {dst_meta.name}")

def main():
    ap = argparse.ArgumentParser("Convert ONE raw memmap shard (*.data.fp16/fp32.npy) to valid NPY (*.data.npy) with progress logs.")
    ap.add_argument("--file", required=True, help="path to raw file: e.g., .../train_001.data.fp32.npy")
    ap.add_argument("--D", type=int, default=4096, help="feature dimension")
    ap.add_argument("--chunk_rows", type=int, default=131072, help="rows per IO chunk")
    ap.add_argument("--log_every_rows", type=int, default=1_048_576, help="log every N rows (default: ~1M)")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing *.data.npy")
    ap.add_argument("--dry_run", action="store_true", help="print actions without writing")
    ap.add_argument("--summary", default=None, help="optional path to matching *.summary.json; default: beside file")
    ap.add_argument("--out_dir", default=None, help="optional output directory; default: beside file")
    args = ap.parse_args()

    raw = Path(args.file)
    summary = Path(args.summary) if args.summary else None
    out_dir = Path(args.out_dir) if args.out_dir else None

    convert_single_file(raw_path=raw,
                        D=args.D,
                        chunk_rows=args.chunk_rows,
                        log_every_rows=args.log_every_rows,
                        overwrite=args.overwrite,
                        dry_run=args.dry_run,
                        summary_path=summary,
                        out_dir=out_dir)

if __name__ == "__main__":
    main()

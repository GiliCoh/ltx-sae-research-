#!/usr/bin/env python3
import argparse
import glob
import os
from pathlib import Path
import numpy as np

def list_inputs(pattern: str) -> list[Path]:
    # תומך גם בנתיבים מוחלטים עם וילדקארד
    paths = sorted(glob.glob(pattern))
    return [Path(p) for p in paths]

def make_out_name(src: Path) -> Path:
    # מסיר suffixים נפוצים ומשאיר רק .npy
    name = src.name
    # הסר רצפים מוכרים
    for tag in (".data.fp16", ".fp16", ".raw", ".bin"):
        name = name.replace(tag, "")
    # אם נשאר .npy כפול/מוזר, ננקה
    if not name.endswith(".npy"):
        name = name + ".npy"
    return Path(name)

def convert_file(src: Path, dst_dir: Path, D: int) -> tuple[bool, str]:
    try:
        size_bytes = os.path.getsize(src)
    except OSError as e:
        return False, f"[skip] {src} :: cannot stat file :: {e}"

    # FP16 = 2 bytes
    n_elems = size_bytes // 2
    if n_elems * 2 != size_bytes:
        return False, f"[skip] {src} :: size {size_bytes} is not multiple of 2 (not pure fp16 bytes?)"

    if n_elems % D != 0:
        return False, f"[skip] {src} :: length {n_elems} not divisible by D={D}"

    N = n_elems // D
    # קריאה מהירה כ-raw fp16 ואז reshape
    buf = np.fromfile(src, dtype=np.float16)
    try:
        arr = buf.reshape(N, D)
    except Exception as e:
        return False, f"[skip] {src} :: reshape ({N},{D}) failed :: {e}"

    # כתיבה כ-npy נקי (allow_pickle=False)
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_path = dst_dir / make_out_name(src)
    try:
        np.save(out_path, arr, allow_pickle=False)
    except Exception as e:
        return False, f"[skip] {src} :: save failed :: {e}"

    return True, f"[ok]  {src} -> {out_path}   shape=({N},{D}) dtype=float16"

def main():
    ap = argparse.ArgumentParser(description="Convert raw FP16 shards (no NPY header) to clean NPY [N, D].")
    ap.add_argument("--in_glob", required=True, help="glob לקבצי המקור, למשל: /path/*.data.fp16.npy")
    ap.add_argument("--out_dir", required=True, help="תיקיית יעד לשמירה (תיווצר אם לא קיימת)")
    ap.add_argument("--D", type=int, default=4096, help="רוחב הווקטור (ברירת מחדל: 4096)")
    args = ap.parse_args()

    inputs = list_inputs(args.in_glob)
    if not inputs:
        print("[convert] No files matched:", args.in_glob)
        return

    out_dir = Path(args.out_dir)
    total, ok_count = 0, 0
    for p in inputs:
        total += 1
        ok, msg = convert_file(p, out_dir, args.D)
        if ok:
            ok_count += 1
        print(msg)

    print(f"[convert] Done. seen={total}, written={ok_count}, D={args.D}")
    print(f"[convert] Training glob suggestion: {out_dir}/*.npy")

if __name__ == "__main__":
    main()

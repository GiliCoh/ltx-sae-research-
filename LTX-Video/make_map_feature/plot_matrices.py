#!/usr/bin/env python
import argparse
import os
import math

import numpy as np
import matplotlib.pyplot as plt


def save_log_heatmaps(
    mat_path: str,
    out_dir: str,
    prefix: str,
    chunk_size: int = 256,
):
    """
    Load a [n_features, n_labels] matrix and save log1p heatmaps
    in chunks of `chunk_size` features per PNG.
    """
    os.makedirs(out_dir, exist_ok=True)

    mat = np.load(mat_path)  # [n_features, n_labels]
    n_features, n_labels = mat.shape
    print(f"[info] loaded {mat_path} with shape {mat.shape}")

    n_chunks = math.ceil(n_features / chunk_size)

    for i in range(n_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, n_features)
        if start >= end:
            continue

        mat_show = mat[start:end]  # [chunk_size, n_labels]

        # log scale
        mat_log = np.log1p(mat_show.astype(np.float32))

        plt.figure(figsize=(10, 6))
        plt.imshow(mat_log, aspect="auto",interpolation="nearest")
        plt.colorbar(label="log(1 + count)")
        plt.xlabel("Label index")
        plt.ylabel(f"Feature index ({start}..{end-1})")
        plt.tight_layout()

        fname = f"{prefix}_log_f{start:05d}-{end-1:05d}.png"
        out_path = os.path.join(out_dir, fname)
        plt.savefig(out_path, dpi=200)
        plt.close()
        print(f"[save] {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mat_path",
        required=True,
        help="Path to static_counts.npy or dynamic_counts.npy",
    )
    p.add_argument(
        "--out_dir",
        required=True,
        help="Directory to save log heatmaps into",
    )
    p.add_argument(
        "--prefix",
        required=True,
        help="Prefix for PNG file names (e.g. static_counts or dynamic_counts)",
    )
    p.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="Number of features per PNG (rows)",
    )
    args = p.parse_args()

    save_log_heatmaps(
        mat_path=args.mat_path,
        out_dir=args.out_dir,
        prefix=args.prefix,
        chunk_size=args.chunk_size,
    )


if __name__ == "__main__":
    main()

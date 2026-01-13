#!/usr/bin/env python
"""
Compute per-feature uniformity metrics (Normalized Entropy, Gini impurity)
from static_counts.npy / dynamic_counts.npy that were produced by
build_feature_label_matrices.py.

Each counts file is of shape:
  [n_features, n_labels]

For each feature f we compute:
  - count_total[f]   = sum_l counts[f, l]
  - entropy_norm[f]  in [0, 1]
  - gini_impurity[f] in [0, 1]

Optionally logs histograms & tables to Weights & Biases.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False
    wandb = None  # type: ignore


def compute_feature_metrics(counts: np.ndarray, eps: float = 1e-8):
    """
    counts: np.ndarray of shape [n_features, n_labels]
        counts[f, l] = how many times feature f was active with label l.

    Returns:
        entropy_norm: [n_features] normalized entropy in [0, 1]
        gini_impurity: [n_features]
        totals: [n_features] total count per feature (sum over labels)
    """
    if counts.ndim != 2:
        raise ValueError(f"Expected 2D counts array, got shape {counts.shape}")

    n_features, n_labels = counts.shape
    totals = counts.sum(axis=1)  # [F]

    # probabilities p_{f,l}
    probs = np.zeros_like(counts, dtype=np.float64)

    valid = totals > 0
    if valid.any():
        # (counts + eps) / (total_f + eps * n_labels)
        norm_totals = totals[valid][:, None]
        probs[valid] = (counts[valid] + eps) / (norm_totals + eps * n_labels)

    # ----- Normalized Entropy -----
    # H_f = - sum_l p_{f,l} log p_{f,l}
    log_probs = np.zeros_like(probs)
    mask_nonzero = probs > 0
    log_probs[mask_nonzero] = np.log(probs[mask_nonzero])

    entropy = -(probs * log_probs).sum(axis=1)  # [F]
    H_max = np.log(n_labels) if n_labels > 0 else 1.0

    if H_max > 0:
        entropy_norm = entropy / H_max
    else:
        entropy_norm = np.zeros_like(entropy)

    # ----- Gini Impurity -----
    # G_f = 1 - sum_l p_{f,l}^2
    gini_impurity = 1.0 - (probs ** 2).sum(axis=1)

    return entropy_norm, gini_impurity, totals


def process_one_counts_file(
    counts_path: str,
    out_csv: str,
    label_type: str,
    wandb_run=None,
):
    """
    Load counts.npy, compute metrics, save CSV and (optionally) log to wandb.
    """
    print(f"[info] Loading counts from: {counts_path}")
    counts = np.load(counts_path)
    print(f"[info] counts.shape = {counts.shape} (features x labels)")

    entropy_norm, gini_impurity, totals = compute_feature_metrics(counts)

    n_features = counts.shape[0]
    df = pd.DataFrame(
        {
            "feature_id": np.arange(n_features, dtype=int),
            "count_total": totals,
            "entropy_norm": entropy_norm,
            "gini_impurity": gini_impurity,
        }
    )

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[info] Saved metrics CSV to: {out_csv}")
    # === NEW: basic PNG plots for this counts file ===
    base_dir = os.path.dirname(out_csv)
    prefix = label_type  # "static" or "dynamic"

    # 1) Histogram of normalized entropy
    plt.figure()
    plt.hist(df["entropy_norm"].values, bins=50)
    plt.xlabel("Normalized Entropy")
    plt.ylabel("Number of features")
    plt.title(f"{prefix} - Feature entropy distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, f"{prefix}_entropy_hist.png"))
    plt.close()

    # 2) Histogram of Gini impurity
    plt.figure()
    plt.hist(df["gini_impurity"].values, bins=50)
    plt.xlabel("Gini Impurity")
    plt.ylabel("Number of features")
    plt.title(f"{prefix} - Feature Gini distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, f"{prefix}_gini_hist.png"))
    plt.close()

    # 3) Scatter: entropy vs Gini (per feature)
    plt.figure()
    plt.scatter(
        df["entropy_norm"].values,
        df["gini_impurity"].values,
        s=4,
        alpha=0.4,
    )
    plt.xlabel("Normalized Entropy")
    plt.ylabel("Gini Impurity")
    plt.title(f"{prefix} - Entropy vs Gini (per feature)")
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir, f"{prefix}_entropy_vs_gini.png"))
    plt.close()

    # Log to wandb if requested
    if wandb_run is not None:
        prefix = f"{label_type}_"

        wandb_run.log(
            {
                prefix + "entropy_norm_mean": float(df["entropy_norm"].mean()),
                prefix + "entropy_norm_median": float(df["entropy_norm"].median()),
                prefix + "gini_impurity_mean": float(df["gini_impurity"].mean()),
                prefix + "gini_impurity_median": float(df["gini_impurity"].median()),
            }
        )

        wandb_run.log(
            {
                prefix + "entropy_norm_hist": wandb.Histogram(
                    df["entropy_norm"].values
                ),
                prefix + "gini_impurity_hist": wandb.Histogram(
                    df["gini_impurity"].values
                ),
            }
        )

        # full table for filtering
        table = wandb.Table(dataframe=df)
        wandb_run.log({prefix + "feature_uniformity_table": table})


def main():
    ap = argparse.ArgumentParser(
        "Compute feature uniformity metrics (Gini, normalized entropy) "
        "from static_counts.npy / dynamic_counts.npy."
    )
    ap.add_argument(
        "--matrices_dir",
        type=str,
        required=True,
        help="Directory where build_feature_label_matrices.py saved the npy files.",
    )
    ap.add_argument(
        "--label_type",
        type=str,
        default="both",
        choices=["static", "dynamic", "both"],
        help='Which counts to process: "static", "dynamic", or "both" (default).',
    )
    ap.add_argument(
        "--wandb_project",
        type=str,
        default=None,
        help="W&B project name (optional). If not given, no wandb logging.",
    )
    ap.add_argument(
        "--wandb_run_name",
        type=str,
        default="feature_uniformity_metrics",
        help="W&B run name (if wandb_project is provided).",
    )
    args = ap.parse_args()

    matrices_dir = args.matrices_dir
    static_counts_path = os.path.join(matrices_dir, "static_counts.npy")
    dynamic_counts_path = os.path.join(matrices_dir, "dynamic_counts.npy")

    # prepare wandb run
    wandb_run = None
    if args.wandb_project is not None:
        if not HAS_WANDB:
            raise ImportError(
                "wandb is not installed, but --wandb_project was provided. "
                "Install wandb or remove the flag."
            )
        print(
            f"[wandb] Initializing run: project={args.wandb_project}, "
            f"name={args.wandb_run_name}"
        )
        wandb_run = wandb.init(project=args.wandb_project, name=args.wandb_run_name)

    # static
    if args.label_type in ("static", "both"):
        if not os.path.exists(static_counts_path):
            print(f"[warn] static_counts.npy not found in {matrices_dir}, skipping.")
        else:
            out_csv_static = os.path.join(
                matrices_dir, "static_uniformity_metrics.csv"
            )
            process_one_counts_file(
                static_counts_path, out_csv_static, label_type="static", wandb_run=wandb_run
            )

    # dynamic
    if args.label_type in ("dynamic", "both"):
        if not os.path.exists(dynamic_counts_path):
            print(f"[warn] dynamic_counts.npy not found in {matrices_dir}, skipping.")
        else:
            out_csv_dynamic = os.path.join(
                matrices_dir, "dynamic_uniformity_metrics.csv"
            )
            process_one_counts_file(
                dynamic_counts_path,
                out_csv_dynamic,
                label_type="dynamic",
                wandb_run=wandb_run,
            )

    if wandb_run is not None:
        wandb_run.finish()

    print("[done] compute_feature_uniformity_metrics.py finished.")


if __name__ == "__main__":
    main()

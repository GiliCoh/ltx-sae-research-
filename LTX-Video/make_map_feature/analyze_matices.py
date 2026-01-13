#!/usr/bin/env python
"""
Analyze feature-label count matrices for a single SAE layer.

This script expects to run on top of the outputs of build_feature_label_matrices.py.

Inputs (in --matrices_dir):
    feature_totals.npy
    static_counts.npy / dynamic_counts.npy
    static_label_totals.npy / dynamic_label_totals.npy
    static_labels.json / dynamic_labels.json  (optional, only for nicer metadata)

Outputs (in --out_dir):
    feature_to_label.csv
    label_to_feature.csv
    concept_relevance.csv
    feature_summary_topk_labels.csv
    label_summary_topk_features.csv
"""

import argparse
import csv
import json
import os
from typing import Optional, List

import numpy as np


def load_label_names(path: str) -> Optional[List[str]]:
    """Try to load label names from a JSON file.

    We assume the JSON is either:
      - a list: ["label_a", "label_b", ...]
      - or a dict: {"0": "label_a", "1": "label_b", ...}

    If anything goes wrong, we simply return None and continue
    with numeric label IDs only.
    """
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict):
        # sort by key as int, if possible
        try:
            items = sorted(data.items(), key=lambda kv: int(kv[0]))
        except Exception:
            items = sorted(data.items(), key=lambda kv: kv[0])
        return [str(v) for _, v in items]
    return None


def compute_monosemanticity(p_l_given_f: np.ndarray) -> np.ndarray:
    """Compute monosemanticity for each feature.

    p_l_given_f has shape [num_features, num_labels] and each row
    is the conditional distribution P(label | feature).

    We use sum(p^2) as a simple "Gini-based" monosemanticity score:
        mono(f) = sum_l P(l|f)^2

    This is in [0, 1]. It is:
        - 1.0 if all mass on a single label
        - ~1/L if distribution is uniform across L labels
    """
    # (num_features,)
    mono = np.sum(p_l_given_f ** 2, axis=1)
    return mono


def compute_weight_from_frequency(feature_totals: np.ndarray) -> np.ndarray:
    """Compute a frequency-based weight for each feature.

    Idea:
      Features that fire extremely rarely should not dominate the scores,
      even if they look perfectly monosemantic from a single activation.

    We use a simple log-based normalization:
        W(f) = log(1 + N_f) / log(1 + N_max)

    where N_f is the total count for feature f.
    """
    N_f = feature_totals.astype(np.float64)
    N_max = float(np.max(N_f)) if N_f.size > 0 else 0.0
    if N_max <= 0.0:
        # Avoid division by zero: if nothing ever activates, fallback to ones
        return np.ones_like(N_f, dtype=np.float64)
    weights = np.log1p(N_f) / np.log1p(N_max)
    return weights


def write_feature_to_label_csv(
    out_path: str,
    counts: np.ndarray,
    feature_totals: np.ndarray,
    mono_f: np.ndarray,
    weight_f: np.ndarray,
    p_l_given_f: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> None:
    """Write feature_to_label.csv.

    Each row is a single (feature, label) pair, with:
      - raw counts
      - conditional probability P(label | feature)
      - per-feature monosemanticity & weight
      - normalized score_f2l
    """
    num_features, num_labels = counts.shape

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "feature_id",
            "label_id",
            "label_name",
            "count_fl",
            "feature_total",
            "p_l_given_f",
            "mono_f",
            "weight_f",
            "score_f2l",
        ]
        writer.writerow(header)

        for fi in range(num_features):
            N_f = float(feature_totals[fi])
            mono = float(mono_f[fi])
            w = float(weight_f[fi])

            for li in range(num_labels):
                c_fl = float(counts[fi, li])
                p = float(p_l_given_f[fi, li])
                score = p * mono * w

                label_name = (
                    label_names[li] if label_names is not None and li < len(label_names)
                    else ""
                )

                writer.writerow(
                    [
                        fi,
                        li,
                        label_name,
                        c_fl,
                        N_f,
                        p,
                        mono,
                        w,
                        score,
                    ]
                )


def write_label_to_feature_csv(
    out_path: str,
    counts: np.ndarray,
    label_totals: np.ndarray,
    mono_f: np.ndarray,
    p_f_given_l: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> None:
    """Write label_to_feature.csv.

    Each row is a single (label, feature) pair, with:
      - raw counts
      - conditional probability P(feature | label)
      - monosemanticity of the feature
      - normalized score_l2f = P(f|l) * mono_f
    """
    num_features, num_labels = counts.shape

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "label_id",
            "label_name",
            "feature_id",
            "count_fl",
            "label_total",
            "p_f_given_l",
            "mono_f",
            "score_l2f",
        ]
        writer.writerow(header)

        for li in range(num_labels):
            N_l = float(label_totals[li])
            label_name = (
                label_names[li] if label_names is not None and li < len(label_names)
                else ""
            )

            for fi in range(num_features):
                c_fl = float(counts[fi, li])
                p = float(p_f_given_l[fi, li])
                mono = float(mono_f[fi])
                score = p * mono

                writer.writerow(
                    [
                        li,
                        label_name,
                        fi,
                        c_fl,
                        N_l,
                        p,
                        mono,
                        score,
                    ]
                )


def write_concept_relevance_csv(
    out_path: str,
    counts: np.ndarray,
    feature_totals: np.ndarray,
    label_totals: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> None:
    """Write concept_relevance.csv.

    This implements a discrete analogue of the Concept Relevance Score
    from the paper you showed:

        s_all(f)   = N_f / N_total
        s_label(f,l) = C[f,l] / sum_f' C[f',l]
        R(f,l) = s_label(f,l) - s_all(f)

    where:
        N_f      = sum_l C[f,l]
        N_total  = sum_{f,l} C[f,l]
    """
    num_features, num_labels = counts.shape

    # Global importance of each feature across the whole dataset
    N_f = feature_totals.astype(np.float64)
    N_total = float(np.sum(N_f))
    if N_total <= 0.0:
        # Fallback: if something went terribly wrong, avoid division by zero.
        s_all_f = np.zeros_like(N_f)
    else:
        s_all_f = N_f / N_total

    # Per-label normalization
    # s_label_fl = C[f,l] / N_l
    label_totals = label_totals.astype(np.float64)
    denom = label_totals[None, :]  # shape [1, num_labels]
    # Avoid division by zero for labels that never appear
    with np.errstate(divide="ignore", invalid="ignore"):
        s_label_fl = np.where(
            denom > 0.0,
            counts.astype(np.float64) / denom,
            0.0,
        )

    # Broadcast s_all_f to [num_features, num_labels]
    s_all_matrix = s_all_f[:, None]
    R_fl = s_label_fl - s_all_matrix

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "label_id",
            "label_name",
            "feature_id",
            "count_fl",
            "feature_total",
            "label_total",
            "s_all_f",
            "s_label_fl",
            "R_fl",
        ]
        writer.writerow(header)

        for li in range(num_labels):
            N_l = float(label_totals[li])
            label_name = (
                label_names[li] if label_names is not None and li < len(label_names)
                else ""
            )

            for fi in range(num_features):
                c_fl = float(counts[fi, li])
                N_fi = float(N_f[fi])
                s_all = float(s_all_f[fi])
                s_lab = float(s_label_fl[fi, li])
                R = float(R_fl[fi, li])

                writer.writerow(
                    [
                        li,
                        label_name,
                        fi,
                        c_fl,
                        N_fi,
                        N_l,
                        s_all,
                        s_lab,
                        R,
                    ]
                )


def write_concept_relevance_summary_topk_csv(
    out_path: str,
    top_k: int,
    counts: np.ndarray,
    feature_totals: np.ndarray,
    label_totals: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> None:
    """Write a compact Top-K summary per label based on Concept Relevance R(f,l).

    For each label l we compute:
        s_all(f)      = N_f / N_total
        s_label(f,l)  = C[f,l] / sum_f' C[f',l]
        R(f,l)        = s_label(f,l) - s_all(f)

    Then for each label we keep the Top-K features with highest R(f,l),
    and store their IDs / counts / scores as semicolon-separated strings.
    """
    num_features, num_labels = counts.shape

    # Global importance of each feature
    N_f = feature_totals.astype(np.float64)           # [F]
    N_total = float(np.sum(N_f))
    if N_total <= 0.0:
        s_all_f = np.zeros_like(N_f)
    else:
        s_all_f = N_f / N_total                      # [F]

    # Per-label total and per-label importance
    label_totals = label_totals.astype(np.float64)    # [L]
    denom = label_totals[None, :]                     # [1, L]
    with np.errstate(divide="ignore", invalid="ignore"):
        s_label_fl = np.where(
            denom > 0.0,
            counts.astype(np.float64) / denom,       # [F, L]
            0.0,
        )

    # Concept relevance matrix R[f,l]
    s_all_matrix = s_all_f[:, None]                  # [F,1]
    R_fl = s_label_fl - s_all_matrix                 # [F,L]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "label_id",
            "label_name",
            "label_total",
            "top_feature_ids",
            "top_count_fl",
            "top_s_label_fl",
            "top_s_all_f",
            "top_R_fl",
        ]
        writer.writerow(header)

        for li in range(num_labels):
            N_l = float(label_totals[li])
            label_name = (
                label_names[li] if label_names is not None and li < len(label_names)
                else ""
            )

            # Take Top-K features for this label by R(f,l)
            R_col = R_fl[:, li]                      # [F]
            top_idx = np.argsort(R_col)[::-1][:top_k]

            top_f_ids = []
            top_counts = []
            top_s_label = []
            top_s_all = []
            top_R = []

            for fi in top_idx:
                R_val = float(R_col[fi])
                if R_val <= 0.0:
                    # If even the best R <= 0, nothing is really more active
                    # than global baseline; we can skip or keep as 0.
                    continue

                top_f_ids.append(str(fi))
                top_counts.append(str(float(counts[fi, li])))
                top_s_label.append(str(float(s_label_fl[fi, li])))
                top_s_all.append(str(float(s_all_f[fi])))
                top_R.append(str(R_val))

            writer.writerow(
                [
                    li,
                    label_name,
                    N_l,
                    ";".join(top_f_ids),
                    ";".join(top_counts),
                    ";".join(top_s_label),
                    ";".join(top_s_all),
                    ";".join(top_R),
                ]
            )


def write_feature_concept_relevance_summary_topk_csv(
    out_path: str,
    top_k: int,
    counts: np.ndarray,
    feature_totals: np.ndarray,
    label_totals: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> None:
    """Write a compact Top-K Concept Relevance summary per feature.

    For each feature f we compute:
        s_all(f)      = N_f / N_total
        s_label(f,l)  = C[f,l] / sum_f' C[f',l]
        R(f,l)        = s_label(f,l) - s_all(f)

    Then for each feature we keep the Top-K labels with highest R(f,l),
    and store their IDs / counts / scores as semicolon-separated strings.
    """
    num_features, num_labels = counts.shape

    # Global importance of each feature across the whole dataset
    N_f = feature_totals.astype(np.float64)           # [F]
    N_total = float(np.sum(N_f))
    if N_total <= 0.0:
        s_all_f = np.zeros_like(N_f)
    else:
        s_all_f = N_f / N_total                      # [F]

    # Per-label totals and per-label importance
    label_totals = label_totals.astype(np.float64)    # [L]
    denom = label_totals[None, :]                     # [1, L]
    with np.errstate(divide="ignore", invalid="ignore"):
        s_label_fl = np.where(
            denom > 0.0,
            counts.astype(np.float64) / denom,       # [F, L]
            0.0,
        )

    # Concept relevance matrix R[f,l]
    s_all_matrix = s_all_f[:, None]                  # [F,1]
    R_fl = s_label_fl - s_all_matrix                 # [F,L]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "feature_id",
            "feature_total",
            "top_label_ids",
            "top_label_names",
            "top_count_fl",
            "top_s_label_fl",
            "top_s_all_f",
            "top_R_fl",
        ]
        writer.writerow(header)

        for fi in range(num_features):
            N_fi = float(N_f[fi])

            # Take Top-K labels for this feature by R(f,l)
            R_row = R_fl[fi]                         # [L]
            top_idx = np.argsort(R_row)[::-1][:top_k]

            top_labels = []
            top_label_names = []
            top_counts = []
            top_s_label = []
            top_s_all = []
            top_R = []

            for li in top_idx:
                R_val = float(R_row[li])
                if R_val <= 0.0:
                    # If even the best R <= 0, feature is not more active
                    # than global baseline for this label; skip.
                    continue

                top_labels.append(str(li))
                if label_names is not None and li < len(label_names):
                    top_label_names.append(str(label_names[li]))
                else:
                    top_label_names.append("")

                top_counts.append(str(float(counts[fi, li])))
                top_s_label.append(str(float(s_label_fl[fi, li])))
                top_s_all.append(str(float(s_all_f[fi])))
                top_R.append(str(R_val))

            writer.writerow(
                [
                    fi,
                    N_fi,
                    ";".join(top_labels),
                    ";".join(top_label_names),
                    ";".join(top_counts),
                    ";".join(top_s_label),
                    ";".join(top_s_all),
                    ";".join(top_R),
                ]
            )


def write_feature_summary_topk_csv(
    out_path: str,
    top_k: int,
    counts: np.ndarray,
    feature_totals: np.ndarray,
    mono_f: np.ndarray,
    gini_f: np.ndarray,
    weight_f: np.ndarray,
    p_l_given_f: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> None:
    """Write a compact summary for each feature with only its Top-K labels.

    For each feature f we compute:
        score_f2l(f,l) = P(l|f) * mono_f * weight_f
    and keep only the Top-K labels by this score.

    We store the Top-K label IDs / names / counts / probabilities / scores as
    semicolon-separated strings for easy loading in pandas.
    """
    num_features, num_labels = counts.shape

    # Full matrix of scores once: shape [F, L]
    scores_f2l = p_l_given_f * mono_f[:, None] * weight_f[:, None]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "feature_id",
            "feature_total",
            "mono_f",
            "gini_f",
            "weight_f",
            "top_label_ids",
            "top_label_names",
            "top_count_fl",
            "top_p_l_given_f",
            "top_score_f2l",
        ]
        writer.writerow(header)

        for fi in range(num_features):
            N_f = float(feature_totals[fi])
            mono = float(mono_f[fi])
            gini = float(gini_f[fi])
            w = float(weight_f[fi])

            # Take Top-K labels for this feature (by score_f2l)
            scores_row = scores_f2l[fi]
            top_idx = np.argsort(scores_row)[::-1][:top_k]

            top_ids = []
            top_names = []
            top_counts = []
            top_probs = []
            top_scores = []

            for li in top_idx:
                score = float(scores_row[li])
                if score <= 0.0:
                    # If the best score is non-positive, we stop early
                    continue

                top_ids.append(str(li))

                if label_names is not None and li < len(label_names):
                    top_names.append(str(label_names[li]))
                else:
                    top_names.append("")

                # raw count C[f,l]
                top_counts.append(str(float(counts[fi, li])))

                # conditional probability and score
                top_probs.append(str(float(p_l_given_f[fi, li])))
                top_scores.append(str(score))

            writer.writerow(
                [
                    fi,
                    N_f,
                    mono,
                    gini,
                    w,
                    ";".join(top_ids),
                    ";".join(top_names),
                    ";".join(top_counts),
                    ";".join(top_probs),
                    ";".join(top_scores),
                ]
            )


def write_label_summary_topk_csv(
    out_path: str,
    top_k: int,
    counts: np.ndarray,
    label_totals: np.ndarray,
    mono_f: np.ndarray,
    p_f_given_l: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> None:
    """Write a compact summary for each label with only its Top-K features.

    For each label l we compute:
        score_l2f(f,l) = P(f|l) * mono_f
    and keep only the Top-K features by this score.

    We store the Top-K feature IDs / probabilities / scores as
    semicolon-separated strings for easy loading in pandas.
    """
    num_features, num_labels = counts.shape

    # scores_l2f[f,l] = P(f|l) * mono_f[f]
    scores_l2f = p_f_given_l * mono_f[:, None]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = [
            "label_id",
            "label_name",
            "label_total",
            "top_feature_ids",
            "top_p_f_given_l",
            "top_score_l2f",
        ]
        writer.writerow(header)

        for li in range(num_labels):
            N_l = float(label_totals[li])
            label_name = (
                label_names[li] if label_names is not None and li < len(label_names)
                else ""
            )

            scores_col = scores_l2f[:, li]
            top_idx = np.argsort(scores_col)[::-1][:top_k]

            top_f_ids = []
            top_probs = []
            top_scores = []

            for fi in top_idx:
                score = float(scores_col[fi])
                if score <= 0.0:
                    continue
                top_f_ids.append(str(fi))
                top_probs.append(str(float(p_f_given_l[fi, li])))
                top_scores.append(str(score))

            writer.writerow(
                [
                    li,
                    label_name,
                    N_l,
                    ";".join(top_f_ids),
                    ";".join(top_probs),
                    ";".join(top_scores),
                ]
            )


def main():
    ap = argparse.ArgumentParser(
        description="Analyze feature-label matrices for a single SAE layer."
    )
    ap.add_argument(
        "--matrices_dir",
        type=str,
        required=True,
        help="Directory containing *_counts.npy, feature_totals.npy, *_label_totals.npy",
    )
    ap.add_argument(
        "--label_type",
        type=str,
        choices=["static", "dynamic"],
        required=True,
        help='Which label matrix to use: "static" or "dynamic".',
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        required=True,
        help="Output directory for CSV files.",
    )
    ap.add_argument(
        "--top_k_summary",
        type=int,
        default=5,
        help="Top-K to keep in the summary CSVs (per feature / per label).",
    )
    args = ap.parse_args()

    matrices_dir = args.matrices_dir
    os.makedirs(args.out_dir, exist_ok=True)

    # ----- Select correct file names based on label_type -----
    if args.label_type == "static":
        counts_path = os.path.join(matrices_dir, "static_counts.npy")
        label_totals_path = os.path.join(matrices_dir, "static_label_totals.npy")
        label_names_path = os.path.join(matrices_dir, "static_labels.json")
    else:
        counts_path = os.path.join(matrices_dir, "dynamic_counts.npy")
        label_totals_path = os.path.join(matrices_dir, "dynamic_label_totals.npy")
        label_names_path = os.path.join(matrices_dir, "dynamic_labels.json")

    feature_totals_path = os.path.join(matrices_dir, "feature_totals.npy")

    if not os.path.isfile(counts_path):
        raise FileNotFoundError(f"Counts file not found: {counts_path}")
    if not os.path.isfile(feature_totals_path):
        raise FileNotFoundError(f"feature_totals.npy not found in {matrices_dir}")
    if not os.path.isfile(label_totals_path):
        raise FileNotFoundError(f"Label totals file not found: {label_totals_path}")

    # ----- Load data -----
    counts = np.load(counts_path)              # [num_features, num_labels]
    feature_totals = np.load(feature_totals_path)  # [num_features]
    label_totals = np.load(label_totals_path)      # [num_labels]
    label_names = load_label_names(label_names_path)

    num_features, num_labels = counts.shape
    if feature_totals.shape[0] != num_features:
        raise ValueError(
            f"feature_totals length {feature_totals.shape[0]} "
            f"does not match counts.shape[0] {num_features}"
        )
    if label_totals.shape[0] != num_labels:
        raise ValueError(
            f"label_totals length {label_totals.shape[0]} "
            f"does not match counts.shape[1] {num_labels}"
        )

    # ----- Compute P(l|f) -----
    # Avoid division by zero: if a feature never fires, its row will be all zeros.
    N_f = feature_totals.astype(np.float64)          # [num_features]
    denom_f = N_f[:, None]                           # [num_features, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        p_l_given_f = np.where(
            denom_f > 0.0,
            counts.astype(np.float64) / denom_f,
            0.0,
        )

    # ----- Monosemanticity & frequency weight -----
    mono_f = compute_monosemanticity(p_l_given_f)        # [num_features]
    weight_f = compute_weight_from_frequency(feature_totals)  # [num_features]

    # ----- Gini per feature -----
    # mono_f = sum_l p(l|f)^2  =>  Gini(f) = 1 - mono_f
    gini_f = 1.0 - mono_f

    # ----- Compute P(f|l) -----
    N_l = label_totals.astype(np.float64)       # [num_labels]
    denom_l = N_l[None, :]                      # [1, num_labels]
    with np.errstate(divide="ignore", invalid="ignore"):
        p_f_given_l = np.where(
            denom_l > 0.0,
            counts.astype(np.float64) / denom_l,
            0.0,
        )

    # ----- Write full CSVs -----
    f2l_path = os.path.join(args.out_dir, "feature_to_label.csv")
    l2f_path = os.path.join(args.out_dir, "label_to_feature.csv")
    cr_path = os.path.join(args.out_dir, "concept_relevance.csv")

    print(f"[info] Writing feature-to-label CSV to: {f2l_path}")
    write_feature_to_label_csv(
        f2l_path,
        counts=counts,
        feature_totals=feature_totals,
        mono_f=mono_f,
        weight_f=weight_f,
        p_l_given_f=p_l_given_f,
        label_names=label_names,
    )

    print(f"[info] Writing label-to-feature CSV to: {l2f_path}")
    write_label_to_feature_csv(
        l2f_path,
        counts=counts,
        label_totals=label_totals,
        mono_f=mono_f,
        p_f_given_l=p_f_given_l,
        label_names=label_names,
    )

    print(f"[info] Writing concept relevance CSV to: {cr_path}")
    write_concept_relevance_csv(
        cr_path,
        counts=counts,
        feature_totals=feature_totals,
        label_totals=label_totals,
        label_names=label_names,
    )

    # ----- Write compact Concept Relevance Top-K summary -----
    topk = int(args.top_k_summary)
    cr_summary_path = os.path.join(args.out_dir, "concept_relevance_summary_topk.csv")
    print(f"[info] Writing concept relevance summary (Top-{topk}) to: {cr_summary_path}")
    write_concept_relevance_summary_topk_csv(
        cr_summary_path,
        top_k=topk,
        counts=counts,
        feature_totals=feature_totals,
        label_totals=label_totals,
        label_names=label_names,
    )

    # ----- Write compact Top-K summaries -----
    feat_summary_path = os.path.join(args.out_dir, "feature_summary_topk_labels.csv")
    print(f"[info] Writing feature summary (Top-{topk}) to: {feat_summary_path}")
    write_feature_summary_topk_csv(
        feat_summary_path,
        top_k=topk,
        counts=counts,
        feature_totals=feature_totals,
        mono_f=mono_f,
        gini_f=gini_f,
        weight_f=weight_f,
        p_l_given_f=p_l_given_f,
        label_names=label_names,
    )

    # ----- Feature-level Concept Relevance Top-K summary -----
    cr_feat_summary_path = os.path.join(
        args.out_dir, "feature_concept_relevance_summary_topk.csv"
    )
    print(f"[info] Writing feature concept relevance summary (Top-{topk}) to: {cr_feat_summary_path}")
    write_feature_concept_relevance_summary_topk_csv(
        cr_feat_summary_path,
        top_k=topk,
        counts=counts,
        feature_totals=feature_totals,
        label_totals=label_totals,
        label_names=label_names,
    )

    label_summary_path = os.path.join(args.out_dir, "label_summary_topk_features.csv")
    print(f"[info] Writing label summary (Top-{topk}) to: {label_summary_path}")
    write_label_summary_topk_csv(
        label_summary_path,
        top_k=topk,
        counts=counts,
        label_totals=label_totals,
        mono_f=mono_f,
        p_f_given_l=p_f_given_l,
        label_names=label_names,
    )

    print("[done] Analysis complete.")


if __name__ == "__main__":
    main()

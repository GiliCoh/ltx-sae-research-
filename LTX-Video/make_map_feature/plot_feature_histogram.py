import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt


def load_label_names(matrices_dir: str, label_type: str):
    """
    טוען שמות לייבלים מתוך:
    static_labels.json / dynamic_labels.json
    אם אין – מחזיר None ונשתמש באינדקסים.
    """
    json_path = os.path.join(matrices_dir, f"{label_type}_labels.json")
    if os.path.isfile(json_path):
        with open(json_path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            items = sorted(data.items(), key=lambda x: int(x[0]))
            return [v for _, v in items]
    return None


def plot_single_feature(counts: np.ndarray,
                        feature_totals: np.ndarray,
                        label_names,
                        label_type: str,
                        feature_id: int,
                        out_dir: str,
                        top_k: int = None):
    """
    מצייר ושומר היסטוגרמה עבור feature יחיד.
    """
    num_features, num_labels = counts.shape
    if feature_id < 0 or feature_id >= num_features:
        raise ValueError(
            f"feature_id {feature_id} out of range [0, {num_features - 1}]"
        )

    c = counts[feature_id].astype(np.float64)
    total = float(feature_totals[feature_id])

    if top_k is not None and top_k > 0 and top_k < num_labels:
        idx_sorted = np.argsort(c)[::-1]          # מהגדול לקטן
        idx_top = idx_sorted[:top_k]
        c_plot = c[idx_top]
        labels_plot = [label_names[i] for i in idx_top]
    else:
        c_plot = c
        labels_plot = label_names

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(
        out_dir,
        f"feature_{feature_id}_{label_type}_hist.png",
    )

    plt.figure(figsize=(12, 6))
    x = np.arange(len(labels_plot))
    plt.bar(x, c_plot)
    plt.xticks(x, labels_plot, rotation=90)
    plt.xlabel("Labels")
    plt.ylabel("Counts (C[f,l])")
    plt.title(
        f"Feature {feature_id} ({label_type}) - label histogram (total={int(total)})"
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"Saved histogram for feature {feature_id} to: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot histogram(s) of label counts for one or more features."
    )
    parser.add_argument(
        "--matrices_dir",
        required=True,
        help="Directory containing *_counts.npy, feature_totals.npy, *_labels.json",
    )
    parser.add_argument(
        "--label_type",
        choices=["static", "dynamic"],
        default="static",
        help="Which counts matrix to use: static or dynamic",
    )
    parser.add_argument(
        "--feature_id",
        type=int,
        help="Single feature index to plot (optional if using --feature_ids)",
    )
    parser.add_argument(
        "--feature_ids",
        type=int,
        nargs="+",
        help="One or more feature indices to plot (e.g. --feature_ids 10 20 50)",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Directory to save the histogram PNG(s)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=20,
        help="Plot only top-K labels by count (default: 20). "
             "Use 0 or negative to plot all labels.",
    )
    args = parser.parse_args()

    # איסוף כל הפיצ'רים לרשימה אחת
    feature_ids = []
    if args.feature_id is not None:
        feature_ids.append(args.feature_id)
    if args.feature_ids is not None:
        feature_ids.extend(args.feature_ids)

    if not feature_ids:
        raise ValueError(
            "You must provide at least one feature via --feature_id or --feature_ids."
        )

    # הסרת כפילויות ושמירה על סדר
    seen = set()
    feature_ids_unique = []
    for fid in feature_ids:
        if fid not in seen:
            seen.add(fid)
            feature_ids_unique.append(fid)

    top_k = args.top_k
    if top_k is not None and top_k <= 0:
        top_k = None

    # טעינת הנתונים
    counts_path = os.path.join(args.matrices_dir,
                               f"{args.label_type}_counts.npy")
    feature_totals_path = os.path.join(args.matrices_dir, "feature_totals.npy")

    if not os.path.isfile(counts_path):
        raise FileNotFoundError(f"Missing file: {counts_path}")
    if not os.path.isfile(feature_totals_path):
        raise FileNotFoundError(f"Missing file: {feature_totals_path}")

    counts = np.load(counts_path)
    feature_totals = np.load(feature_totals_path)

    num_features, num_labels = counts.shape

    label_names = load_label_names(args.matrices_dir, args.label_type)
    if label_names is None:
        label_names = [str(i) for i in range(num_labels)]

    for fid in feature_ids_unique:
        plot_single_feature(
            counts=counts,
            feature_totals=feature_totals,
            label_names=label_names,
            label_type=args.label_type,
            feature_id=fid,
            out_dir=args.out_dir,
            top_k=top_k,
        )


if __name__ == "__main__":
    main()

import argparse
import os
import json
import numpy as np
import csv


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
        # תומך גם ב-list וגם ב-dict
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            # נניח שהמפתחות הם אינדקסים כמחרוזת
            items = sorted(data.items(), key=lambda x: int(x[0]))
            return [v for _, v in items]
    return None


def compute_metrics(feature_totals: np.ndarray,
                    counts: np.ndarray,
                    label_names,
                    top_k: int = 5):
    """
    מחזיר רשימת שורות (dict) עם המדדים לכל feature:
    - feature_id
    - feature_total
    - gini
    - entropy_norm
    - topk_labels
    - topk_counts
    - topk_label_counts
    """
    num_features, num_labels = counts.shape
    assert feature_totals.shape[0] == num_features, \
        "feature_totals length must match number of rows in counts"

    H_max = np.log(num_labels) if num_labels > 1 else 1.0
    rows = []

    for f in range(num_features):
        total = float(feature_totals[f])

        if total <= 0:
            gini = 0.0
            entropy_norm = 0.0
            top_labels = ["None"] * top_k
            top_counts = [0] * top_k
        else:
            c = counts[f].astype(np.float64)
            p = c / total

            # Gini: 1 - sum p^2
            gini = 1.0 - float((p ** 2).sum())

            # אנטרופיה מנורמלת
            mask = p > 0
            H = -float((p[mask] * np.log(p[mask])).sum())
            entropy_norm = float(H / H_max) if H_max > 0 else 0.0

            # Top-K לפי counts
            idx_sorted = np.argsort(c)[::-1]       # מהגדול לקטן
            idx_top = idx_sorted[:top_k]

            top_counts = [int(c[i]) for i in idx_top]
            if label_names is not None:
                top_labels = [str(label_names[i]) for i in idx_top]
            else:
                top_labels = [str(i) for i in idx_top]

        # label=count;label=count;...
        top_label_counts_pairs = [
            f"{lbl}={cnt}" for lbl, cnt in zip(top_labels, top_counts)
        ]

        row = {
            "feature_id": f,
            "feature_total": int(total),
            "gini": gini,
            "entropy_norm": entropy_norm,
            "topk_labels": ";".join(top_labels),
            "topk_counts": ";".join(str(x) for x in top_counts),
            "topk_label_counts": ";".join(top_label_counts_pairs),
        }
        rows.append(row)

    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Create a compact CSV with per-feature metrics."
    )
    parser.add_argument(
        "--matrices_dir",
        required=True,
        help="Directory containing feature_totals.npy and *_counts.npy (e.g. counts/)",
    )
    parser.add_argument(
        "--label_type",
        choices=["static", "dynamic"],
        default="static",
        help="Which counts matrix to use: static_counts.npy or dynamic_counts.npy",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Directory to write the output CSV into",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="How many top label/count pairs to keep",
    )
    args = parser.parse_args()

    feature_totals_path = os.path.join(args.matrices_dir, "feature_totals.npy")
    counts_path = os.path.join(args.matrices_dir,
                               f"{args.label_type}_counts.npy")

    if not os.path.isfile(feature_totals_path):
        raise FileNotFoundError(f"Missing file: {feature_totals_path}")
    if not os.path.isfile(counts_path):
        raise FileNotFoundError(f"Missing file: {counts_path}")

    feature_totals = np.load(feature_totals_path)
    counts = np.load(counts_path)

    label_names = load_label_names(args.matrices_dir, args.label_type)

    rows = compute_metrics(
        feature_totals=feature_totals,
        counts=counts,
        label_names=label_names,
        top_k=args.top_k,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(
        args.out_dir,
        f"feature_metrics_{args.label_type}.csv",
    )

    fieldnames = [
        "feature_id",
        "feature_total",
        "gini",
        "entropy_norm",
        "topk_labels",
        "topk_counts",
        "topk_label_counts",
    ]

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} features to: {out_csv}")


if __name__ == "__main__":
    main()

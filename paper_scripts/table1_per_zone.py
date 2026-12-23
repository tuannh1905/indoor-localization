"""
Tái tạo BẢNG I (Hiệu năng phân loại theo từng Zone — 5-Fold Block CV, RF-150 + Hybrid HMM, gamma = 0.65).

Cách chạy CLI:
  python paper_scripts/table1_per_zone.py --data data/rf_6zones.csv --out paper_outputs/table1_per_zone.csv
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_scripts._common import (
    DEFAULT_OUT_DIR,
    ZONE_NAMES_VN,
    compute_rf_fold_probs,
    eval_confusion_from_fold_probs,
    get_transition_matrix_T,
    load_dataset,
    metrics_from_cm,
)


def main():
    parser = argparse.ArgumentParser(description="Reproduce Table I: Per-Zone Classification Metrics")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv (or directory)")
    parser.add_argument(
        "--out",
        default=os.path.join(DEFAULT_OUT_DIR, "table1_per_zone.csv"),
        help="Output CSV path",
    )
    parser.add_argument("--gamma", type=float, default=0.65, help="Emission exponent gamma (default: 0.65)")
    args = parser.parse_args()

    df, csv_path = load_dataset(args.data)
    AT = get_transition_matrix_T()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    fold_probs = compute_rf_fold_probs(df, W=5, mode="max", use_diffs=True)
    cm = eval_confusion_from_fold_probs(fold_probs, AT=AT, gamma=args.gamma, use_hmm=True)
    m = metrics_from_cm(cm)

    rows = []
    for item in m["per_zone"]:
        z = item["zone_id"]
        rows.append({
            "Zone": ZONE_NAMES_VN[z],
            "Recall (%)": round(item["recall"], 1),
            "Precision (%)": round(item["precision"], 1),
            "F1-Score (%)": round(item["f1"], 1),
        })
    rows.append({
        "Zone": "Trung bình Macro",
        "Recall (%)": round(m["macro_recall"], 1),
        "Precision (%)": round(m["macro_precision"], 1),
        "F1-Score (%)": round(m["macro_f1"], 1),
    })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print("=" * 68)
    print(f"BẢNG I: HIỆU NĂNG PHÂN LOẠI THEO TỪNG ZONE (5-Fold Block CV, gamma={args.gamma:.2f})")
    print(f"Dataset: {csv_path} (N = {len(df)} frames) | Overall Acc = {m['accuracy']:.2f}% | Macro-F1 = {m['macro_f1']:.2f}%")
    print("=" * 68)
    print(out_df.to_string(index=False))
    print("-" * 68)
    wall_direct = int(cm[0:3, 5].sum() + cm[5, 0:4].sum())
    print(f"Direct cross-wall errors (Z0-Z2 <-> Z5): {wall_direct}")
    print(f"Saved CSV -> {args.out}")


if __name__ == "__main__":
    main()

"""
Tái tạo BẢNG III: Nghiên cứu Cắt bỏ (Ablation Study) gồm 3 nhóm:
  1. Toán tử trên cửa sổ trượt (W = 5, 6 ĐT + HMM): P25, Median, Mean, P75
  2. Cắt bỏ 3 hiệu cặp & cắt bỏ tầng HMM (W = 5, Max)
  3. Khảo sát kích thước cửa sổ trượt W = 1..7 (6 ĐT Max + HMM)

Cách chạy CLI:
  python paper_scripts/table3_ablation.py --data data/rf_6zones.csv --out paper_outputs/table3_ablation.csv
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_scripts._common import (
    DEFAULT_OUT_DIR,
    compute_rf_fold_probs,
    eval_confusion_from_fold_probs,
    get_transition_matrix_T,
    load_dataset,
    metrics_from_cm,
)


def main():
    parser = argparse.ArgumentParser(description="Reproduce Table III: Ablation Study (Operators, Diffs, HMM, Window W)")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv (or directory)")
    parser.add_argument(
        "--out",
        default=os.path.join(DEFAULT_OUT_DIR, "table3_ablation.csv"),
        help="Output CSV path",
    )
    parser.add_argument("--gamma", type=float, default=0.65, help="Emission exponent gamma (default: 0.65)")
    args = parser.parse_args()

    df, csv_path = load_dataset(args.data)
    AT = get_transition_matrix_T()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    experiments = [
        # Group 1: Window aggregation operators (W=5, 6F + HMM)
        ("1. Toán tử", "Phân vị thấp P25 (W=5, 6 ĐT + HMM)", 5, "p25", True, True),
        ("1. Toán tử", "Trung vị Median P50 (W=5, 6 ĐT + HMM)", 5, "median", True, True),
        ("1. Toán tử", "Trung bình cộng Mean (W=5, 6 ĐT + HMM)", 5, "mean", True, True),
        ("1. Toán tử", "Phân vị trên P75 (W=5, 6 ĐT + HMM)", 5, "p75", True, True),
        # Group 2: Remove diffs / Remove HMM
        ("2. Thành phần", "Chỉ 3 giá trị đỉnh (bỏ 3 hiệu cặp) + HMM", 5, "max", False, True),
        ("2. Thành phần", "6 đặc trưng (Max), bỏ tầng HMM", 5, "max", True, False),
        # Group 3: Window size sweep W = 1..7
        ("3. Cửa sổ W", "W = 1 (0.4 s)", 1, "max", True, True),
        ("3. Cửa sổ W", "W = 2 (0.8 s)", 2, "max", True, True),
        ("3. Cửa sổ W", "W = 3 (1.2 s)", 3, "max", True, True),
        ("3. Cửa sổ W", "W = 4 (1.6 s)", 4, "max", True, True),
        ("3. Cửa sổ W", "W = 5 (2.0 s, Cấu hình đề xuất)", 5, "max", True, True),
        ("3. Cửa sổ W", "W = 6 (2.4 s)", 6, "max", True, True),
        ("3. Cửa sổ W", "W = 7 (2.8 s)", 7, "max", True, True),
    ]

    rows = []
    for grp, label, W, mode, use_diffs, use_hmm in experiments:
        fold_probs = compute_rf_fold_probs(df, W=W, mode=mode, use_diffs=use_diffs)
        cm = eval_confusion_from_fold_probs(fold_probs, AT=AT, gamma=args.gamma, use_hmm=use_hmm)
        m = metrics_from_cm(cm)
        rows.append({
            "Nhóm": grp,
            "Cấu hình cắt bỏ": label,
            "Số ĐT": 6 if use_diffs else 3,
            "Acc. (%)": round(m["accuracy"], 2),
            "F1 (%)": round(m["macro_f1"], 2),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print("=" * 82)
    print(f"BẢNG III: NGHIÊN CỨU CẮT BỎ (ABLATION STUDY — 5-Fold Block CV, RF-150, gamma={args.gamma:.2f})")
    print(f"Dataset: {csv_path} (N = {len(df)} frames)")
    print("=" * 82)
    print(out_df.to_string(index=False))
    print("-" * 82)
    print(f"Saved CSV -> {args.out}")


if __name__ == "__main__":
    main()

"""
Tái tạo BẢNG II: So sánh Gaussian HMM Truyền thống với Hybrid RF-HMM theo Hệ số Làm dịu gamma
(5-Fold Contiguous Block CV, N = 900 khung).

Cách chạy CLI:
  python paper_scripts/table2_hmm_and_gamma.py --data data/rf_6zones.csv --out paper_outputs/table2_hmm_and_gamma.csv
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
    eval_gaussian_hmm_5fold,
    get_transition_matrix_T,
    load_dataset,
    metrics_from_cm,
)


def main():
    parser = argparse.ArgumentParser(description="Reproduce Table II: Gaussian HMM vs Hybrid RF-HMM across gamma")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv (or directory)")
    parser.add_argument(
        "--out",
        default=os.path.join(DEFAULT_OUT_DIR, "table2_hmm_and_gamma.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()

    df, csv_path = load_dataset(args.data)
    AT = get_transition_matrix_T()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    rows = []

    # 1. Traditional Generative Gaussian HMM Baselines
    cm_g_raw = eval_gaussian_hmm_5fold(df, AT, W=1, use_diffs=False, use_hyst=False)
    m_g_raw = metrics_from_cm(cm_g_raw)
    rows.append({
        "Cấu hình mô hình (cùng ma trận A 6x6)": "Gaussian HMM truyền thống (3 ĐT thô, W=1)",
        "Acc. (%)": round(m_g_raw["accuracy"], 2),
        "Macro-F1 (%)": round(m_g_raw["macro_f1"], 2),
    })

    cm_g_6f = eval_gaussian_hmm_5fold(df, AT, W=5, use_diffs=True, use_hyst=True)
    m_g_6f = metrics_from_cm(cm_g_6f)
    rows.append({
        "Cấu hình mô hình (cùng ma trận A 6x6)": "Gaussian HMM truyền thống (6 ĐT, W=5)",
        "Acc. (%)": round(m_g_6f["accuracy"], 2),
        "Macro-F1 (%)": round(m_g_6f["macro_f1"], 2),
    })

    # 2. Hybrid RF-HMM sweep across gamma
    fold_probs = compute_rf_fold_probs(df, W=5, mode="max", use_diffs=True)
    gammas = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.75, 0.85, 1.00, 1.25, 1.50]
    for g in gammas:
        cm_g = eval_confusion_from_fold_probs(fold_probs, AT=AT, gamma=g, use_hmm=True)
        mg = metrics_from_cm(cm_g)
        tag = ""
        if abs(g - 0.60) < 1e-9:
            tag = ", Tối ưu cân bằng"
        elif abs(g - 0.65) < 1e-9:
            tag = ", Triển khai"
        elif abs(g - 1.00) < 1e-9:
            tag = ", Không làm dịu"
        rows.append({
            "Cấu hình mô hình (cùng ma trận A 6x6)": f"Hybrid RF-HMM (gamma = {g:.2f}{tag})",
            "Acc. (%)": round(mg["accuracy"], 2),
            "Macro-F1 (%)": round(mg["macro_f1"], 2),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print("=" * 72)
    print("BẢNG II: SO SÁNH GAUSSIAN HMM TRUYỀN THỐNG VỚI HYBRID RF-HMM THEO GAMMA")
    print(f"Dataset: {csv_path} (N = {len(df)} frames, 5-Fold Contiguous Block CV)")
    print("=" * 72)
    print(out_df.to_string(index=False))
    print("-" * 72)
    print(f"Saved CSV -> {args.out}")


if __name__ == "__main__":
    main()

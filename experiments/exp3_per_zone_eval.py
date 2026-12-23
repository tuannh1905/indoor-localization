"""
Experiment 3 — Đánh giá Hiệu năng theo từng Zone & Ma trận nhầm lẫn 6x6 (BẢNG I & Hình 4a).
Chạy 5-Fold Contiguous Temporal Block CV cho RF-150 + 6 đặc trưng (W=5) + Hybrid HMM (gamma=0.65).

CLI:
  python experiments/exp3_per_zone_eval.py --data data/rf_6zones.csv --gamma 0.65 --out-dir outputs
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.metrics_and_models import (
    ZONE_LABELS,
    ZONE_SHORT,
    compute_classification_metrics,
    evaluate_rf_hmm_cm,
    get_hmm_transition_matrix,
    load_rssi_csv,
    run_rf_5fold_block_cv,
)


def build_per_zone_table(metrics):
    """Format Table I (Recall, Precision, F1-Score per zone and Macro Average)."""
    rows = []
    for item in metrics["per_zone"]:
        z = item["zone_id"]
        rows.append({
            "Zone": ZONE_LABELS[z],
            "Recall (%)": round(item["recall"], 1),
            "Precision (%)": round(item["precision"], 1),
            "F1-Score (%)": round(item["f1"], 1),
        })
    rows.append({
        "Zone": "Trung bình Macro",
        "Recall (%)": round(metrics["macro_recall"], 1),
        "Precision (%)": round(metrics["macro_precision"], 1),
        "F1-Score (%)": round(metrics["macro_f1"], 1),
    })
    return pd.DataFrame(rows)


def plot_confusion_matrix(cm, gamma, out_png):
    """Plot row-normalized 6x6 confusion matrix heatmap with counts and percentages."""
    cm_pct = 100.0 * cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=200)
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)

    for i in range(6):
        for j in range(6):
            color = "white" if cm_pct[i, j] >= 52 else "#0F172A"
            weight = "bold" if i == j else "normal"
            ax.text(j, i, f"{cm_pct[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center",
                    color=color, fontsize=8.2, fontweight=weight)

    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(ZONE_SHORT, fontweight="bold")
    ax.set_yticklabels(ZONE_SHORT, fontweight="bold")
    ax.set_xlabel("Zone dự đoán (Predicted)")
    ax.set_ylabel("Zone thực tế (Ground Truth)")
    ax.set_title(f"Ma trận nhầm lẫn 6×6 (5-Fold Block CV, γ = {gamma:.2f})")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Tỷ lệ theo hàng (%)")

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Experiment 3: Per-zone metrics (Table I) & Confusion Matrix")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv or directory")
    parser.add_argument("--gamma", type=float, default=0.65, help="HMM emission exponent gamma (default: 0.65)")
    parser.add_argument("--window", type=int, default=5, help="Sliding window size W (default: 5)")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save CSV & PNG outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df, csv_path = load_rssi_csv(args.data)
    _, AT = get_hmm_transition_matrix()

    fold_probs = run_rf_5fold_block_cv(df, window=args.window, agg="max", include_diffs=True)
    cm = evaluate_rf_hmm_cm(fold_probs, AT=AT, gamma=args.gamma, use_hmm=True)
    metrics = compute_classification_metrics(cm)
    table_df = build_per_zone_table(metrics)

    csv_out = os.path.join(args.out_dir, "table1_per_zone.csv")
    png_out = os.path.join(args.out_dir, "exp3_confusion_matrix.png")
    table_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    plot_confusion_matrix(cm, args.gamma, png_out)

    print(f"=== EXPERIMENT 3 (BẢNG I): HIỆU NĂNG TỪNG ZONE ({csv_path}, N={len(df)}) ===")
    print(f"Overall Accuracy = {metrics['accuracy']:.2f}% | Macro-F1 = {metrics['macro_f1']:.2f}% | Lỗi xuyên tường trực tiếp = {metrics['direct_wall_errors']}")
    print(table_df.to_string(index=False))
    print("\nConfusion Matrix (rows=true Z0..Z5, cols=pred Z0..Z5):")
    print(cm)
    print(f"Saved table -> {csv_out}")
    print(f"Saved chart -> {png_out}")


if __name__ == "__main__":
    main()

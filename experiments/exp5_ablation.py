"""
Experiment 5 — Nghiên cứu Cắt bỏ (Ablation Study — BẢNG III).
Đánh giá 3 nhóm bằng 5-Fold Contiguous Block CV (RF-150, gamma=0.65):
  1. Toán tử lọc trên cửa sổ trượt (W=5): P25, Median, Mean, P75, Max
  2. Cắt bỏ 3 hiệu cặp (3 ĐT vs 6 ĐT) và cắt bỏ tầng HMM
  3. Kích thước cửa sổ trượt W = 1..7

CLI:
  python experiments/exp5_ablation.py --data data/rf_6zones.csv --gamma 0.65 --out-dir outputs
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
    compute_classification_metrics,
    evaluate_rf_hmm_cm,
    get_hmm_transition_matrix,
    load_rssi_csv,
    run_rf_5fold_block_cv,
)


def run_ablation_suite(df, gamma=0.65):
    """Execute all 13 controlled ablation configurations on identical 5-Fold Block CV."""
    _, AT = get_hmm_transition_matrix()
    specs = [
        # Group 1: Window operators
        ("1. Toán tử", "P25 (W=5)", 5, "p25", True, True),
        ("1. Toán tử", "Median P50 (W=5)", 5, "median", True, True),
        ("1. Toán tử", "Mean (W=5)", 5, "mean", True, True),
        ("1. Toán tử", "P75 (W=5)", 5, "p75", True, True),
        # Group 2: Feature diffs & HMM removal
        ("2. Thành phần", "Chỉ 3 đỉnh Max (bỏ hiệu cặp) + HMM", 5, "max", False, True),
        ("2. Thành phần", "6 ĐT Max (bỏ tầng HMM)", 5, "max", True, False),
        # Group 3: Window size sweep W=1..7
        ("3. Cửa sổ W", "W = 1 (0.4 s)", 1, "max", True, True),
        ("3. Cửa sổ W", "W = 2 (0.8 s)", 2, "max", True, True),
        ("3. Cửa sổ W", "W = 3 (1.2 s)", 3, "max", True, True),
        ("3. Cửa sổ W", "W = 4 (1.6 s)", 4, "max", True, True),
        ("3. Cửa sổ W", "W = 5 (2.0 s, Đề xuất)", 5, "max", True, True),
        ("3. Cửa sổ W", "W = 6 (2.4 s)", 6, "max", True, True),
        ("3. Cửa sổ W", "W = 7 (2.8 s)", 7, "max", True, True),
    ]

    rows = []
    for grp, label, W, agg, include_diffs, use_hmm in specs:
        fold_probs = run_rf_5fold_block_cv(df, window=W, agg=agg, include_diffs=include_diffs)
        cm = evaluate_rf_hmm_cm(fold_probs, AT=AT, gamma=gamma, use_hmm=use_hmm)
        m = compute_classification_metrics(cm)
        rows.append({
            "Nhóm": grp,
            "Cấu hình cắt bỏ": label,
            "Số ĐT": 6 if include_diffs else 3,
            "Acc. (%)": round(m["accuracy"], 2),
            "F1 (%)": round(m["macro_f1"], 2),
        })
    return pd.DataFrame(rows)


def plot_ablation_charts(df_abl, out_png):
    """Plot two-panel summary of the computed ablation results: (a) Operators & Components, (b) Window W=1..7."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=200)

    # Panel (a): Operators & Component Ablation
    sub1 = df_abl[df_abl["Nhóm"] != "3. Cửa sổ W"].copy()
    best_row = df_abl[df_abl["Cấu hình cắt bỏ"].str.contains("W = 5")].copy()
    best_row["Cấu hình cắt bỏ"] = "6 ĐT Max + HMM (Đề xuất)"
    sub1 = pd.concat([sub1, best_row], ignore_index=True)

    y_pos = np.arange(len(sub1))
    colors = ["#94A3B8"] * (len(sub1) - 1) + ["#1D4ED8"]
    bars = ax1.barh(y_pos, sub1["Acc. (%)"], color=colors, alpha=0.88)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sub1["Cấu hình cắt bỏ"], fontsize=8.5)
    ax1.set_xlim(65, 85)
    ax1.set_xlabel("Accuracy (%)")
    ax1.set_title("(a) Cắt bỏ Toán tử, Hiệu cặp & Tầng HMM")
    ax1.grid(axis="x", ls="--", alpha=0.35)
    for bar, val in zip(bars, sub1["Acc. (%)"]):
        ax1.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.0, fontweight="bold")

    # Panel (b): Window size sweep W = 1..7
    sub2 = df_abl[df_abl["Nhóm"] == "3. Cửa sổ W"].reset_index(drop=True)
    ws = list(range(1, len(sub2) + 1))
    ax2.plot(ws, sub2["Acc. (%)"], color="#1D4ED8", lw=2.2, marker="o", ms=6.0, label="Accuracy (%)")
    ax2.plot(ws, sub2["F1 (%)"], color="#0D9488", lw=1.6, ls="--", marker="s", ms=4.5, label="Macro-F1 (%)")
    ax2.axvline(5, color="#16A34A", ls=":", lw=1.4, label="Cửa sổ chọn W = 5 (2.0 s)")
    for w_i, acc_v in zip(ws, sub2["Acc. (%)"]):
        ax2.text(w_i, acc_v + 0.28, f"{acc_v:.2f}%", ha="center", fontsize=7.6, fontweight="bold" if w_i == 5 else "normal")
    ax2.set_xticks(ws)
    ax2.set_xticklabels([f"W={w}\n({w*0.4:.1f}s)" for w in ws], fontsize=8.2)
    ax2.set_ylim(76.5, 83.2)
    ax2.set_ylabel("Độ chính xác / Macro-F1 (%)")
    ax2.set_title("(b) Ảnh hưởng của kích thước cửa sổ trượt W")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Experiment 5: Full Ablation Study (Table III)")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv or directory")
    parser.add_argument("--gamma", type=float, default=0.65, help="HMM emission exponent gamma (default: 0.65)")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save CSV & PNG outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df, csv_path = load_rssi_csv(args.data)
    table_df = run_ablation_suite(df, gamma=args.gamma)

    csv_out = os.path.join(args.out_dir, "table3_ablation.csv")
    png_out = os.path.join(args.out_dir, "exp5_ablation_study.png")
    table_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    plot_ablation_charts(table_df, png_out)

    print(f"=== EXPERIMENT 5 (BẢNG III): ABLATION STUDY ({csv_path}, N={len(df)}, gamma={args.gamma:.2f}) ===")
    print(table_df.to_string(index=False))
    print(f"Saved table -> {csv_out}")
    print(f"Saved chart -> {png_out}")


if __name__ == "__main__":
    main()

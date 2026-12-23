"""
Tái tạo Hình 4 (fig4_cm_and_pareto.png):
  (a) Ma trận nhầm lẫn 6x6 (5-Fold Contiguous Block CV, RF-150 + Hybrid HMM, gamma = 0.65)
  (b) So sánh Accuracy & Macro-F1 của Hybrid RF-HMM theo gamma với 2 baseline Gaussian HMM truyền thống

Cách chạy CLI:
  python paper_scripts/fig4_cm_and_gamma.py --data data/rf_6zones.csv --out paper_figures/fig4_cm_and_pareto.png
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_scripts._common import (
    DEFAULT_FIG_DIR,
    ZONE_TAG,
    compute_rf_fold_probs,
    eval_confusion_from_fold_probs,
    eval_gaussian_hmm_5fold,
    get_transition_matrix_T,
    load_dataset,
    metrics_from_cm,
    set_paper_plot_style,
)


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 4: Confusion Matrix & Gamma vs Gaussian HMM")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv (or directory)")
    parser.add_argument(
        "--out",
        default=os.path.join(DEFAULT_FIG_DIR, "fig4_cm_and_pareto.png"),
        help="Output PNG path",
    )
    parser.add_argument("--gamma", type=float, default=0.65, help="Deployed gamma for Confusion Matrix (default: 0.65)")
    args = parser.parse_args()

    set_paper_plot_style()
    df, csv_path = load_dataset(args.data)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    AT = get_transition_matrix_T()
    print(f"[Fig 4] Loaded {len(df)} frames from: {csv_path}")

    # 5-Fold RF probabilities (6 features, W=5)
    fold_probs = compute_rf_fold_probs(df, W=5, mode="max", use_diffs=True)
    cm_dep = eval_confusion_from_fold_probs(fold_probs, AT=AT, gamma=args.gamma, use_hmm=True)
    m_dep = metrics_from_cm(cm_dep)
    print(f"[Fig 4] Deployed gamma={args.gamma:.2f}: Acc={m_dep['accuracy']:.2f}%, Macro-F1={m_dep['macro_f1']:.2f}%")

    # Traditional Gaussian HMM baselines
    ghmm_raw_acc = metrics_from_cm(eval_gaussian_hmm_5fold(df, AT, W=1, use_diffs=False, use_hyst=False))["accuracy"]
    ghmm_6f_acc = metrics_from_cm(eval_gaussian_hmm_5fold(df, AT, W=5, use_diffs=True, use_hyst=True))["accuracy"]

    # Sweep gamma
    gammas = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.75, 0.85, 1.00, 1.25, 1.50]
    accs, mf1s = [], []
    for g in gammas:
        cm_g = eval_confusion_from_fold_probs(fold_probs, AT=AT, gamma=g, use_hmm=True)
        mg = metrics_from_cm(cm_g)
        accs.append(mg["accuracy"])
        mf1s.append(mg["macro_f1"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 4.35), gridspec_kw={"width_ratios": [1.02, 1.15]})
    fig.patch.set_facecolor("white")

    # --- Panel (a): Confusion Matrix ---
    cm_pct = 100.0 * cm_dep / cm_dep.sum(axis=1, keepdims=True)
    im = ax1.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")

    for i in range(6):
        for j in range(6):
            val_p = cm_pct[i, j]
            val_c = cm_dep[i, j]
            txt_c = "white" if val_p >= 52 else "#0F172A"
            weight = "bold" if i == j else "normal"
            ax1.text(j, i, f"{val_p:.1f}%\n({val_c})", ha="center", va="center",
                     color=txt_c, fontsize=7.9, fontweight=weight)

    ax1.add_patch(patches.Rectangle((4.5, -0.5), 1.0, 3.0, fill=False, edgecolor="#16A34A", linewidth=2.0, linestyle="--"))
    ax1.add_patch(patches.Rectangle((-0.5, 4.5), 4.0, 1.0, fill=False, edgecolor="#16A34A", linewidth=2.0, linestyle="--"))
    ax1.text(1.5, 4.46, "0 lỗi xuyên tường trực tiếp (Z5 ↔ Z0–Z2)", ha="center", va="center", fontsize=7.2, fontweight="bold",
             color="#15803D", bbox=dict(boxstyle="round,pad=0.14", fc="#F0FDF4", ec="#86EFAC", lw=0.75))

    ax1.set_xticks(range(6))
    ax1.set_yticks(range(6))
    ax1.set_xticklabels(ZONE_TAG, fontweight="bold")
    ax1.set_yticks(range(6))
    ax1.set_yticklabels(ZONE_TAG, fontweight="bold")
    ax1.set_xlabel("Zone dự đoán (Predicted)")
    ax1.set_ylabel("Zone thực tế (Ground Truth)")
    ax1.set_title(f"(a) Ma trận nhầm lẫn 6×6 (5-Fold Block CV, γ = {args.gamma:.2f})".replace(".", ","))
    ax1.spines["top"].set_visible(True)
    ax1.spines["right"].set_visible(True)
    cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("Tỷ lệ nhận diện theo hàng (%)", fontsize=8.0)

    # --- Panel (b): Accuracy & Macro-F1 vs gamma compared to Traditional Gaussian HMM ---
    ax2.axvspan(0.57, 0.68, color="#DBEAFE", alpha=0.65, zorder=1, label="Vùng cân bằng chọn (γ ∈ [0,60; 0,65])")

    ax2.plot(gammas, accs, color="#1D4ED8", linewidth=2.2, marker="o", markersize=5.8, zorder=4, label="Hybrid RF–HMM: Accuracy (%)")
    ax2.plot(gammas, mf1s, color="#0D9488", linewidth=1.6, linestyle="--", marker="s", markersize=4.2, alpha=0.85, zorder=4, label="Hybrid RF–HMM: Macro-F1 (%)")

    ax2.axhline(ghmm_6f_acc, color="#DC2626", linestyle="-.", linewidth=1.6, zorder=3,
                label=f"Gaussian HMM truyền thống (6 ĐT, W=5): {ghmm_6f_acc:.2f}%".replace(".", ","))
    ax2.axhline(ghmm_raw_acc, color="#94A3B8", linestyle=":", linewidth=1.5, zorder=3,
                label=f"Gaussian HMM truyền thống (3 ĐT thô, W=1): {ghmm_raw_acc:.2f}%".replace(".", ","))

    ax2.scatter([args.gamma], [m_dep["accuracy"]], s=95, color="#1E3A8A", edgecolor="white", linewidth=1.4, zorder=6)
    lbl_pt = f"γ = {args.gamma:.2f} (Triển khai)\n{m_dep['accuracy']:.2f}%".replace(".", ",")
    ax2.annotate(
        lbl_pt, xy=(args.gamma, m_dep["accuracy"]), xytext=(0.82, 82.8),
        arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.1),
        fontsize=7.8, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.22", fc="#EFF6FF", ec="#93C5FD", lw=0.85),
    )

    ax2.set_xlim(0.05, 1.56)
    ax2.set_ylim(67.5, 85.2)
    ax2.set_xlabel("Hệ số mũ làm dịu γ")
    ax2.set_ylabel("Độ chính xác / Macro-F1 (%)")
    ax2.set_title("(b) So sánh Hybrid RF–HMM theo γ với Gaussian HMM truyền thống")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.96, fontsize=7.3)

    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight")
    plt.close()
    print(f"[Fig 4] Saved -> {args.out}")


if __name__ == "__main__":
    main()

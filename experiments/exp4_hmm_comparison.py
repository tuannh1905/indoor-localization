"""
Experiment 4 — So sánh Gaussian HMM Truyền thống với Hybrid RF-HMM theo hệ số gamma (BẢNG II & Hình 4b).
Chạy 5-Fold Contiguous Temporal Block CV trên cùng ma trận chuyển trạng thái A (6x6).

CLI:
  python experiments/exp4_hmm_comparison.py --data data/rf_6zones.csv --out-dir outputs
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.metrics_and_models import (
    compute_classification_metrics,
    evaluate_rf_hmm_cm,
    get_hmm_transition_matrix,
    load_rssi_csv,
    run_gaussian_hmm_5fold_cm,
    run_rf_5fold_block_cv,
)


GAMMA_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65, 0.75, 0.85, 1.00, 1.25, 1.50]


def run_hmm_comparison(df, gammas=GAMMA_GRID):
    """Evaluate 2 Gaussian HMM baselines and Hybrid RF-HMM across the gamma sweep."""
    _, AT = get_hmm_transition_matrix()
    rows = []

    # Baseline 1: Traditional Gaussian HMM (3 raw features, W=1)
    m_g_raw = compute_classification_metrics(
        run_gaussian_hmm_5fold_cm(df, AT, window=1, include_diffs=False, use_hyst=False)
    )
    rows.append({
        "Cấu hình mô hình": "Gaussian HMM truyền thống (3 ĐT thô, W=1)",
        "Acc. (%)": round(m_g_raw["accuracy"], 2),
        "Macro-F1 (%)": round(m_g_raw["macro_f1"], 2),
    })

    # Baseline 2: Traditional Gaussian HMM (6 features, W=5)
    m_g_6f = compute_classification_metrics(
        run_gaussian_hmm_5fold_cm(df, AT, window=5, include_diffs=True, use_hyst=True)
    )
    rows.append({
        "Cấu hình mô hình": "Gaussian HMM truyền thống (6 ĐT, W=5)",
        "Acc. (%)": round(m_g_6f["accuracy"], 2),
        "Macro-F1 (%)": round(m_g_6f["macro_f1"], 2),
    })

    # Hybrid RF-HMM sweep across gamma
    fold_probs = run_rf_5fold_block_cv(df, window=5, agg="max", include_diffs=True)
    sweep_accs, sweep_f1s = [], []
    for g in gammas:
        mg = compute_classification_metrics(evaluate_rf_hmm_cm(fold_probs, AT=AT, gamma=g, use_hmm=True))
        sweep_accs.append(mg["accuracy"])
        sweep_f1s.append(mg["macro_f1"])
        rows.append({
            "Cấu hình mô hình": f"Hybrid RF-HMM (gamma = {g:.2f})",
            "Acc. (%)": round(mg["accuracy"], 2),
            "Macro-F1 (%)": round(mg["macro_f1"], 2),
        })

    return pd.DataFrame(rows), {
        "gammas": list(gammas),
        "accs": sweep_accs,
        "f1s": sweep_f1s,
        "ghmm_raw_acc": m_g_raw["accuracy"],
        "ghmm_6f_acc": m_g_6f["accuracy"],
    }


def plot_gamma_comparison(curves, out_png):
    """Plot Hybrid RF-HMM Accuracy & Macro-F1 across gamma vs Gaussian HMM baselines."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
    ax.axvspan(0.57, 0.68, color="#DBEAFE", alpha=0.6, label="Vùng cân bằng chọn (γ ∈ [0.60, 0.65])")
    ax.plot(curves["gammas"], curves["accs"], color="#1D4ED8", lw=2.2, marker="o", ms=5.5, label="Hybrid RF-HMM: Accuracy (%)")
    ax.plot(curves["gammas"], curves["f1s"], color="#0D9488", lw=1.6, ls="--", marker="s", ms=4.2, label="Hybrid RF-HMM: Macro-F1 (%)")
    ax.axhline(curves["ghmm_6f_acc"], color="#DC2626", ls="-.", lw=1.6, label=f"Gaussian HMM (6 ĐT, W=5): {curves['ghmm_6f_acc']:.2f}%")
    ax.axhline(curves["ghmm_raw_acc"], color="#94A3B8", ls=":", lw=1.5, label=f"Gaussian HMM (3 ĐT thô, W=1): {curves['ghmm_raw_acc']:.2f}%")

    ax.set_xlabel("Hệ số mũ làm dịu γ")
    ax.set_ylabel("Độ chính xác / Macro-F1 (%)")
    ax.set_title("So sánh Hybrid RF-HMM theo γ với Gaussian HMM truyền thống")
    ax.set_ylim(67.5, 85.2)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Experiment 4: Gaussian HMM vs Hybrid RF-HMM gamma sweep (Table II)")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv or directory")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save CSV & PNG outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df, csv_path = load_rssi_csv(args.data)
    table_df, curves = run_hmm_comparison(df)

    csv_out = os.path.join(args.out_dir, "table2_hmm_and_gamma.csv")
    png_out = os.path.join(args.out_dir, "exp4_hmm_gamma_comparison.png")
    table_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    plot_gamma_comparison(curves, png_out)

    print(f"=== EXPERIMENT 4 (BẢNG II): GAUSSIAN HMM VS HYBRID RF-HMM ({csv_path}, N={len(df)}) ===")
    print(table_df.to_string(index=False))
    print(f"Saved table -> {csv_out}")
    print(f"Saved chart -> {png_out}")


if __name__ == "__main__":
    main()

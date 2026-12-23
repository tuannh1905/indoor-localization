"""
Tái tạo Hình 2 (fig2_envmax_preprocessing.png):
  Minh họa lọc suy hao đa đường trên dữ liệu thực tại Zone Z1:
  so sánh tín hiệu gốc từng khung (rssi_max) với đường RSSI cực đại trên cửa sổ trượt (W = 5).

Cách chạy CLI:
  python paper_scripts/fig2_preprocessing.py --data data/rf_6zones.csv --out paper_figures/fig2_envmax_preprocessing.png
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_scripts._common import (
    DEFAULT_FIG_DIR,
    extract_features,
    load_dataset,
    set_paper_plot_style,
)


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 2: Sliding Max preprocessing demo")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv (or directory)")
    parser.add_argument(
        "--out",
        default=os.path.join(DEFAULT_FIG_DIR, "fig2_envmax_preprocessing.png"),
        help="Output PNG path",
    )
    parser.add_argument("--zone", type=int, default=1, help="Zone ID to visualize (default: 1)")
    parser.add_argument("--frames", type=int, default=75, help="Number of frames to plot (default: 75)")
    parser.add_argument("--window", type=int, default=5, help="Sliding window size W (default: 5)")
    args = parser.parse_args()

    set_paper_plot_style()
    df, csv_path = load_dataset(args.data)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"[Fig 2] Loaded {len(df)} frames from: {csv_path}")

    sub_z = df[df["zone_id"] == args.zone].iloc[: args.frames].reset_index(drop=True)
    t_sec = np.arange(len(sub_z)) * 0.4
    raw_max = sub_z["rssi_max_A1"].to_numpy(dtype=float)
    win_max_a1 = extract_features(
        sub_z[["rssi_max_A1", "rssi_max_A2", "rssi_max_A3"]].to_numpy(dtype=float),
        W=args.window,
        mode="max",
        use_diffs=True,
    )[:, 0]

    fig, ax1 = plt.subplots(figsize=(6.0, 3.6))
    fig.patch.set_facecolor("white")

    ax1.plot(t_sec, raw_max, color="#60A5FA", linewidth=1.35, alpha=0.92, marker="o", markersize=3.0,
             label="Tín hiệu gốc từng khung (rssi_max)")
    ax1.plot(t_sec, win_max_a1, color="#1D4ED8", linewidth=2.4,
             label=f"RSSI cực đại cửa sổ trượt (W = {args.window})")
    ax1.fill_between(t_sec, raw_max, win_max_a1, color="#DBEAFE", alpha=0.45)

    ax1.set_xlabel(f"Thời gian đo thực tế trong Zone Z{args.zone} (giây)")
    ax1.set_ylabel("Cường độ tín hiệu Anchor A1 (dBm)")
    ax1.set_title(f"Lọc suy hao đa đường bằng RSSI cực đại trên cửa sổ trượt (W = {args.window})")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.96, fontsize=8.2)

    fade_idx = int(np.nanargmin(raw_max))
    ax1.annotate(
        "Suy hao đột ngột do đa đường / che cơ thể\n(Cửa sổ Max vẫn giữ ổn định tín hiệu)",
        xy=(t_sec[fade_idx], raw_max[fade_idx]),
        xytext=(3.2, -71.5),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.2, connectionstyle="arc3,rad=0.12"),
        fontsize=7.7, color="#991B1B", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", fc="#FEF2F2", ec="#FCA5A5", lw=0.85),
    )

    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight")
    plt.close()
    print(f"[Fig 2] Saved -> {args.out}")


if __name__ == "__main__":
    main()

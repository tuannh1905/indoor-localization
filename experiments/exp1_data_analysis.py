"""
Experiment 1 — Phân tích dữ liệu & Phân bố tín hiệu BLE RSSI trên 6 Zone.
Tính toán thống kê thiếu gói, trung vị, độ lệch chuẩn theo từng Zone/Anchor
và vẽ biểu đồ phân bố rssi_max + mặt bằng 6 Zone trực tiếp từ dữ liệu.

CLI:
  python experiments/exp1_data_analysis.py --data data/rf_6zones.csv --out-dir outputs
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from experiments.metrics_and_models import ANCHOR_MAX_COLS, ZONE_LABELS, ZONE_SHORT, load_rssi_csv


def compute_dataset_summary(df):
    """Compute per-zone median and std of rssi_max across A1, A2, A3 plus missing rates."""
    rows = []
    for z in range(6):
        sub = df[df["zone_id"] == z]
        row = {"Zone": ZONE_LABELS[z], "Frames": len(sub)}
        for aid, col in zip(["A1", "A2", "A3"], ANCHOR_MAX_COLS):
            vals = sub[col].dropna()
            row[f"{aid}_med (dBm)"] = round(float(vals.median()), 1)
            row[f"{aid}_std (dB)"] = round(float(vals.std()), 2)
        rows.append(row)
    summary_df = pd.DataFrame(rows)
    missing = {col: round(100.0 * float(df[col].isna().mean()), 2) for col in ANCHOR_MAX_COLS}
    return summary_df, missing


def plot_floorplan_and_rssi(df, out_png):
    """Plot 6-zone floorplan + HMM connectivity alongside real per-zone rssi_max boxplots."""
    zone_colors = ["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=200)

    # Panel (a): Floorplan & HMM adjacency graph
    ax1.set_xlim(-0.2, config.ROOM_WIDTH + 0.25)
    ax1.set_ylim(config.ROOM_LENGTH + 0.25, -0.2)
    ax1.set_aspect("equal")
    ax1.add_patch(patches.Rectangle((0, 0), config.ROOM_WIDTH, config.ROOM_LENGTH, fc="#F8FAFC", ec="#1E293B", lw=1.6))

    for z in range(6):
        zr = config.ZONE6_RECTS[z]
        ax1.add_patch(patches.Rectangle((zr["x"], zr["y"]), zr["w"], zr["h"], fc=zone_colors[z], alpha=0.16, ec=zone_colors[z], ls="--"))

    for obs in config.OBSTACLES:
        fc = "#DC2626" if obs["kind"] == "wall" else "#CBD5E1"
        ax1.add_patch(patches.Rectangle((obs["x"], obs["y"]), obs["w"], obs["h"], fc=fc, ec="#334155", alpha=0.8))

    ax1.plot([config.WC_DOOR["x1"], config.WC_DOOR["x2"]], [config.WC_DOOR["y"], config.WC_DOOR["y"]], color="#16A34A", lw=3.2)

    edges = set()
    for zi, nbrs in config.ZONE6_ADJACENCY.items():
        for zj in nbrs:
            e = tuple(sorted((zi, zj)))
            if e not in edges:
                edges.add(e)
                x1, y1 = config.ZONE6_CENTERS[zi]
                x2, y2 = config.ZONE6_CENTERS[zj]
                ax1.plot([x1, x2], [y1, y2], color="#334155", ls=":", lw=1.3)

    for z, (cx, cy) in config.ZONE6_CENTERS.items():
        ax1.scatter([cx], [cy], s=170, color=zone_colors[z], ec="white", lw=1.5, zorder=5)
        ax1.text(cx, cy, f"Z{z}", ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=6)

    for aid, info in config.ANCHORS.items():
        ax_p, ay_p = info["pos"]
        ax1.scatter([ax_p], [ay_p], s=120, marker="^", color="#E11D48", ec="#0F172A", zorder=7)
        ax1.text(ax_p, ay_p - 0.16, aid, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#BE123C")

    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_title("(a) Mặt bằng 6 Zone & Đồ thị chuyển HMM")
    ax1.grid(True, ls="--", alpha=0.25)

    # Panel (b): Per-zone rssi_max distribution
    x_pos = np.arange(6)
    w = 0.25
    colors = ["#2563EB", "#059669", "#D97706"]
    for k, (col, c, lbl) in enumerate(zip(ANCHOR_MAX_COLS, colors, ["Anchor A1", "Anchor A2", "Anchor A3"])):
        data_z = [df[df["zone_id"] == z][col].dropna().to_numpy() for z in range(6)]
        ax2.boxplot(
            data_z, positions=x_pos + (k - 1) * w, widths=w * 0.8, patch_artist=True, showfliers=False,
            medianprops=dict(color="#0F172A", lw=1.3),
            boxprops=dict(facecolor=c, edgecolor=c, alpha=0.6),
            whiskerprops=dict(color=c), capprops=dict(color=c),
        )
        ax2.plot([], [], color=c, lw=5, alpha=0.65, label=lbl)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(ZONE_SHORT)
    ax2.set_ylabel("rssi_max (dBm)")
    ax2.set_title(f"(b) Phân bố rssi_max theo 6 Zone (N = {len(df)})")
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Experiment 1: Dataset statistics & RSSI distribution")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv or directory")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save CSV & PNG outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df, csv_path = load_rssi_csv(args.data)
    summary_df, missing = compute_dataset_summary(df)

    csv_out = os.path.join(args.out_dir, "exp1_dataset_summary.csv")
    png_out = os.path.join(args.out_dir, "exp1_floorplan_and_rssi.png")
    summary_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    plot_floorplan_and_rssi(df, png_out)

    print(f"=== EXPERIMENT 1: PHÂN TÍCH DỮ LIỆU ({csv_path}, N={len(df)}) ===")
    print("Tỷ lệ mất gói (missing %):", missing)
    print(summary_df.to_string(index=False))
    print(f"Saved table -> {csv_out}")
    print(f"Saved chart -> {png_out}")


if __name__ == "__main__":
    main()

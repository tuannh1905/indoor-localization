"""
Tái tạo Hình 1 (fig1_floorplan_and_data.png):
  (a) Mặt bằng 6 Zone (5.32 m x 3.28 m), 3 Anchor, vật cản, tường WC & đồ thị HMM
  (b) Phân bố cường độ đỉnh on-chip rssi_max của 3 Anchor trên 6 Zone (N = 900 khung)

Cách chạy CLI:
  python paper_scripts/fig1_floorplan_and_data.py --data data/rf_6zones.csv --out paper_figures/fig1_floorplan_and_data.png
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
import config
from paper_scripts._common import (
    DEFAULT_FIG_DIR,
    ZONE_COLORS,
    ZONE_SHORT_PLOT,
    load_dataset,
    set_paper_plot_style,
)


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 1: Floorplan & RSSI distribution")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv (or directory containing it)")
    parser.add_argument(
        "--out",
        default=os.path.join(DEFAULT_FIG_DIR, "fig1_floorplan_and_data.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()

    set_paper_plot_style()
    df, csv_path = load_dataset(args.data)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    # Print quick dataset stats for verification
    print(f"[Fig 1] Loaded {len(df)} frames from: {csv_path}")
    for col in ("rssi_max_A1", "rssi_max_A2", "rssi_max_A3"):
        miss_pct = 100.0 * df[col].isna().mean()
        print(f"  {col}: missing = {miss_pct:.2f}%")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.patch.set_facecolor("white")

    # --- Panel (a): Floorplan ---
    ax1.set_xlim(-0.22, config.ROOM_WIDTH + 0.30)
    ax1.set_ylim(config.ROOM_LENGTH + 0.28, -0.25)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Trục X (m)")
    ax1.set_ylabel("Trục Y (m)")
    ax1.set_title("(a) Mặt bằng 6 Zone (5.32 m × 3.28 m) & Đồ thị HMM")

    ax1.add_patch(patches.Rectangle(
        (0, 0), config.ROOM_WIDTH, config.ROOM_LENGTH,
        facecolor="#F8FAFC", edgecolor="#1E293B", linewidth=1.8, zorder=1
    ))

    for z in range(6):
        zr = config.ZONE6_RECTS[z]
        ax1.add_patch(patches.Rectangle(
            (zr["x"], zr["y"]), zr["w"], zr["h"],
            facecolor=ZONE_COLORS[z], alpha=0.16,
            edgecolor=ZONE_COLORS[z], linewidth=1.2, linestyle="--", zorder=2
        ))

    for obs in config.OBSTACLES:
        kind = obs["kind"]
        if kind == "wall":
            fc, ec, hatch = "#DC2626", "#991B1B", None
        elif kind == "furniture":
            fc, ec, hatch = "#CBD5E1", "#475569", "///"
        elif kind == "appliance":
            fc, ec, hatch = "#94A3B8", "#334155", None
        elif kind == "shaft":
            fc, ec, hatch = "#64748B", "#1E293B", "xxx"
        else:
            fc, ec, hatch = "#E2E8F0", "#64748B", None
        ax1.add_patch(patches.Rectangle(
            (obs["x"], obs["y"]), obs["w"], obs["h"],
            facecolor=fc, edgecolor=ec, linewidth=0.9, hatch=hatch,
            alpha=0.82 if kind == "wall" else 0.72, zorder=4
        ))

    ax1.text(3.465, 1.02, "Tủ\nđồ", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1E293B", zorder=6)
    ax1.text(3.465, 2.98, "Tủ\nlạnh", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=6)
    ax1.text(4.53, 2.98, "Tủ bếp", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1E293B", zorder=6)
    ax1.text(4.85, 0.17, "KT", ha="center", va="center", fontsize=6.5, fontweight="bold", color="white", zorder=6)

    ax1.plot([config.WC_DOOR["x1"], config.WC_DOOR["x2"]], [config.WC_DOOR["y"], config.WC_DOOR["y"]],
             color="#16A34A", linewidth=3.5, solid_capstyle="butt", zorder=6)
    ax1.text(4.285, 1.83, "Cửa WC", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#15803D", zorder=7)

    drawn_edges = set()
    for zi, nbrs in config.ZONE6_ADJACENCY.items():
        for zj in nbrs:
            e = tuple(sorted((zi, zj)))
            if e in drawn_edges:
                continue
            drawn_edges.add(e)
            x1, y1 = config.ZONE6_CENTERS[zi]
            x2, y2 = config.ZONE6_CENTERS[zj]
            ax1.plot([x1, x2], [y1, y2], color="#334155", linewidth=1.35, linestyle=":", alpha=0.85, zorder=5)

    for z, (cx, cy) in config.ZONE6_CENTERS.items():
        ax1.scatter([cx], [cy], s=185, color=ZONE_COLORS[z], edgecolor="white", linewidth=1.6, zorder=7)
        ax1.text(cx, cy, f"Z{z}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=8)

    anchor_offsets = {"A1": (-0.08, -0.22), "A2": (0.28, -0.14), "A3": (0.28, 0.16)}
    for aid, info in config.ANCHORS.items():
        ax_p, ay_p = info["pos"]
        ax1.scatter([ax_p], [ay_p], s=140, marker="^", color="#E11D48", edgecolor="#1E293B", linewidth=1.0, zorder=9)
        dx, dy = anchor_offsets[aid]
        ax1.text(ax_p + dx, ay_p + dy, aid, ha="center", va="center", fontsize=8.5, fontweight="bold",
                 color="#BE123C", bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#FDA4AF", lw=0.8), zorder=10)

    legend_handles = [
        patches.Patch(facecolor="#DC2626", edgecolor="#991B1B", alpha=0.82, label="Tường gạch WC"),
        patches.Patch(facecolor="#CBD5E1", edgecolor="#475569", hatch="///", alpha=0.72, label="Nội thất / Vật cản"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#E11D48", markeredgecolor="#1E293B", markersize=8, label="Anchor ESP32"),
        plt.Line2D([0], [0], color="#334155", linestyle=":", linewidth=1.5, label="Cạnh chuyển HMM"),
    ]
    ax1.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.0, -0.27), ncol=2, frameon=True, framealpha=0.95, fontsize=7.6)
    ax1.spines["top"].set_visible(True)
    ax1.spines["right"].set_visible(True)
    ax1.grid(True, linestyle="--", alpha=0.25)

    # --- Panel (b): Per-Zone RSSI_MAX Distribution ---
    anchor_cols = ["rssi_max_A1", "rssi_max_A2", "rssi_max_A3"]
    anchor_colors = ["#2563EB", "#059669", "#D97706"]
    anchor_labels = ["Anchor A1 (Hành lang)", "Anchor A2 (Dưới-Trái)", "Anchor A3 (Trên-Trái)"]

    x_base = np.arange(6)
    width = 0.25
    for k, (col, col_c, lbl) in enumerate(zip(anchor_cols, anchor_colors, anchor_labels)):
        data_z = [df[df["zone_id"] == z][col].dropna().to_numpy() for z in range(6)]
        pos = x_base + (k - 1) * width
        ax2.boxplot(
            data_z, positions=pos, widths=width * 0.82, patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#0F172A", linewidth=1.4),
            whiskerprops=dict(color=col_c, linewidth=1.0),
            capprops=dict(color=col_c, linewidth=1.0),
            boxprops=dict(facecolor=col_c, edgecolor=col_c, alpha=0.62, linewidth=1.0),
        )
        ax2.plot([], [], color=col_c, linewidth=6, alpha=0.65, label=lbl)

    ax2.set_xticks(x_base)
    ax2.set_xticklabels(ZONE_SHORT_PLOT, fontsize=8.0)
    ax2.set_ylabel("Cường độ đỉnh on-chip rssi_max (dBm)")
    ax2.set_ylim(-84, -33.5)
    ax2.set_title(f"(b) Phân bố rssi_max theo 6 Zone (N = {len(df)} khung thật)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=8.0)
    ax2.annotate(
        "Suy hao tường gạch\n(tách biệt rõ Z5)",
        xy=(5.0, -76.5), xytext=(3.45, -81.8),
        arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.0),
        fontsize=7.7, fontweight="bold", color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#14B8A6", lw=0.8),
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(args.out, bbox_inches="tight")
    plt.close()
    print(f"[Fig 1] Saved -> {args.out}")


if __name__ == "__main__":
    main()

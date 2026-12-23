"""
Tái tạo Hình 3 (fig3_system_workflow.png):
  Sơ đồ kiến trúc tổng thể và luồng xử lý thời gian thực 4 tầng của hệ thống định vị 6-Zone.

Cách chạy CLI:
  python paper_scripts/fig3_system_workflow.py --out paper_figures/fig3_system_workflow.png
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_scripts._common import DEFAULT_FIG_DIR, set_paper_plot_style


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 3: End-to-End 4-Stage Workflow")
    parser.add_argument(
        "--out",
        default=os.path.join(DEFAULT_FIG_DIR, "fig3_system_workflow.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()

    set_paper_plot_style()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    fig, ax = plt.subplots(figsize=(11.8, 4.1))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 11.85)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_c="#0F172A", body_c="#334155", title_fs=8.8, body_fs=7.5):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=3
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_c, zorder=4)
        ax.text(x + w / 2, y + (h - 0.34) / 2, body, ha="center", va="center",
                fontsize=body_fs, color=body_c, linespacing=1.36, zorder=4)

    def draw_arrow(x1, y1, x2, y2, label=None, lx=None, ly=None, color="#334155"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.8",
            color=color, linewidth=1.5, zorder=5
        )
        ax.add_patch(arr)
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 + 0.16 if ly is None else ly
            ax.text(tx, ty, label, ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color=color, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)

    stage_specs = [
        (0.10, 0.18, 2.72, 3.62, "TẦNG 1: PHẦN CỨNG & FIRMWARE", "#FEF2F2", "#FECACA", "#991B1B"),
        (3.00, 0.18, 2.35, 3.62, "TẦNG 2: TIỀN XỬ LÝ", "#EFF6FF", "#BFDBFE", "#1E40AF"),
        (5.53, 0.18, 2.25, 3.62, "TẦNG 3: HỌC MÁY", "#ECFDF5", "#A7F3D0", "#065F46"),
        (7.96, 0.18, 3.78, 3.62, "TẦNG 4: LỌC HYBRID HMM & CHỐT TÂM", "#F5F3FF", "#DDD6FE", "#5B21B6"),
    ]
    for sx, sy, sw, sh, stitle, sfc, sec, stc in stage_specs:
        ax.add_patch(FancyBboxPatch(
            (sx, sy), sw, sh, boxstyle="round,pad=0.04,rounding_size=0.16",
            facecolor=sfc, edgecolor=sec, linewidth=1.2, linestyle="--", zorder=1
        ))
        ax.text(sx + sw / 2, sy + sh - 0.14, stitle, ha="center", va="top",
                fontsize=7.6, fontweight="bold", color=stc, zorder=2)

    # Stage 1
    draw_box(0.27, 2.15, 2.38, 1.15, "3 Anchor ESP32 (iBeacon)",
             "A1, A2, A3 phát +3 dBm\nChu kỳ lệch pha: 25–41 ms\n(không Wi-Fi, tránh va chạm)",
             "#FFFFFF", "#E11D48", title_c="#BE123C")
    draw_box(0.27, 0.42, 2.38, 1.32, "Tag ESP32-S3 (Scanner)",
             "ESP_COEX_PREFER_BT\nCửa sổ 400 ms (2.5 Hz)\nTính on-chip: rssi_max\nMQTT 1 chiều (không ACK)",
             "#FFFFFF", "#E11D48", title_c="#BE123C")
    draw_arrow(1.46, 2.15, 1.46, 1.76, "BLE Adv.", lx=1.97, ly=1.95, color="#BE123C")

    # Stage 2
    draw_box(3.16, 0.65, 2.02, 2.55, "Trích xuất 6 Đặc trưng",
             "Cửa sổ trượt $W = 5$ (2.0 s)\nSàn mất gói: $-92$ dBm\n(mất $\\geq 2$ khung liên tiếp)\n\nVector 6 đặc trưng:\n$[m_1, m_2, m_3,$\n$m_1-m_2, m_1-m_3, m_2-m_3]^\\top$",
             "#FFFFFF", "#2563EB", title_c="#1D4ED8", body_fs=7.4)
    draw_arrow(2.67, 1.08, 3.14, 1.55, "JSON\n(MQTT)", lx=2.90, ly=0.78, color="#1D4ED8")

    # Stage 3
    draw_box(5.69, 0.85, 1.93, 2.15, "Random Forest",
             "150 cây quyết định\nmax_depth = 10\nmin_samples_leaf = 3\n\nXuất phân bố xác suất:\n$P_{\\mathrm{RF}}(z \\mid \\mathbf{x}_t),\\; z \\in \\{0..5\\}$\n(13.3 ms / khung)",
             "#FFFFFF", "#059669", title_c="#047857", body_fs=7.4)
    draw_arrow(5.20, 1.92, 5.67, 1.92, "$\\mathbf{x}_t \\in \\mathbb{R}^6$", lx=5.44, ly=2.16, color="#047857")

    # Stage 4
    draw_box(8.14, 2.05, 3.04, 1.32, "Hybrid RF–HMM (6×6)",
             "Ma trận $A$ đối xứng ($p_{\\mathrm{stay}}=0.72$, cấm xuyên WC)\nDự báo: $\\mathbf{b}_t^- = A^\\top \\mathbf{b}_{t-1}$\nCập nhật: $\\mathbf{b}_t(z) \\propto \\mathbf{b}_t^-(z)\\, P_{\\mathrm{RF}}(z)^\\gamma\\; (\\gamma=0.65)$",
             "#FFFFFF", "#7C3AED", title_c="#6D28D9", body_fs=7.2)
    draw_box(8.14, 0.42, 3.04, 1.25, "Hậu xử lý Chống nhảy biên & Chốt tâm",
             "Chuyển ngay nếu $\\Delta b \\geq 0.35$\nXác nhận 2 khung (0.8 s) nếu $\\Delta b \\geq 0.12$\n$\\rightarrow$ Nhãn Zone $\\hat{z}_t$ & tọa độ tâm cố định",
             "#FFFFFF", "#7C3AED", title_c="#6D28D9", body_fs=7.2)
    draw_arrow(7.64, 2.45, 8.12, 2.65, "$P_{\\mathrm{RF}}$", lx=7.88, ly=2.86, color="#6D28D9")
    draw_arrow(9.66, 2.05, 9.66, 1.69, "$\\mathbf{b}_t(z)$", lx=10.02, ly=1.87, color="#6D28D9")

    loop_arc = FancyArrowPatch(
        (11.24, 2.42), (11.24, 2.98),
        connectionstyle="arc3,rad=0.65",
        arrowstyle="-|>,head_length=5,head_width=3.2",
        color="#7C3AED", linewidth=1.3, linestyle="--", zorder=6
    )
    ax.add_patch(loop_arc)
    ax.text(11.55, 2.70, "$\\mathbf{b}_{t-1}$", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#6D28D9", zorder=7)

    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight")
    plt.close()
    print(f"[Fig 3] Saved -> {args.out}")


if __name__ == "__main__":
    main()

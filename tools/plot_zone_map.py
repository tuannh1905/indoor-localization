"""
XUẤT SƠ ĐỒ CHIA 12 ZONES THỰC TẾ (ĐƠN VỊ: CM) ĐỂ ĐÁNH DẤU SÀN & THU DỮ LIỆU
Lưu ảnh độ phân giải cao tại: reports/zone_map_12zones.png
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Rectangle

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT_DIR, "reports", "zone_map_12zones.png")


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.8))

    # 1. Vẽ nền 12 Zone chữ nhật
    for zid, zr in config.ZONE_RECTS.items():
        if zid <= 8:
            face = "#ecfeff" if zid % 2 == 0 else "#f0f9ff"
            edge = "#0284c7"
        elif zid in (9, 10):
            face = "#fefce8"
            edge = "#d97706"
        else:
            face = "#e0f2fe"
            edge = "#0369a1"

        ax.add_patch(
            Rectangle(
                (zr["x"], zr["y"]),
                zr["w"],
                zr["h"],
                facecolor=face,
                edgecolor=edge,
                linestyle="--",
                linewidth=1.1,
                alpha=0.85,
                zorder=1,
            )
        )

    # 2. Vẽ vật cản / tường không đi vào
    for obs in config.OBSTACLES:
        if obs["kind"] == "wall":
            col, hatch, alpha = "#334155", None, 0.96
        elif obs["kind"] == "shaft":
            col, hatch, alpha = "#fecaca", "///", 0.95
        elif obs["kind"] == "appliance":
            col, hatch, alpha = "#dbeafe", None, 0.95
        else:
            col, hatch, alpha = "#cbd5e1", "///" if obs.get("hatch") else None, 0.95

        ax.add_patch(
            Rectangle(
                (obs["x"], obs["y"]),
                obs["w"],
                obs["h"],
                facecolor=col,
                edgecolor="#1e293b",
                linewidth=1.0,
                hatch=hatch,
                alpha=alpha,
                zorder=3,
            )
        )

    # Nhãn vật cản gọn gàng
    ax.text(3.465, 1.02, "Tủ\n47×205", ha="center", va="center", fontsize=8, fontweight="bold", color="#1e293b", zorder=4)
    ax.text(3.465, 2.98, "Tủ\nlạnh", ha="center", va="center", fontsize=8, fontweight="bold", color="#1e293b", zorder=4)
    ax.text(4.535, 2.98, "Tủ bếp (157×60 cm)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1e293b", zorder=4)
    ax.text(4.84, 0.45, "Hộp KT", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991b1b", zorder=4)

    # Cửa WC mở vào trong
    d = config.WC_DOOR
    door_w = d["x2"] - d["x1"]
    ax.plot([d["x1"], d["x1"] + door_w * 0.74], [d["y"], d["y"] - door_w * 0.67], color="#0e7490", linewidth=2.0, zorder=4)
    ax.add_patch(Arc((d["x1"], d["y"]), 2 * door_w, 2 * door_w, angle=0, theta1=-42, theta2=0, color="#0e7490", linewidth=1.0, zorder=4))

    # Viền bao phòng ngoài
    ax.add_patch(
        Rectangle((0.0, 0.0), config.ROOM_WIDTH, config.ROOM_LENGTH, facecolor="none", edgecolor="#0f172a", linewidth=2.0, zorder=5)
    )

    # 3. Đánh dấu tâm 12 Zones + tọa độ cm
    for zid, (zx, zy) in config.ZONE_CENTERS.items():
        ax.scatter([zx], [zy], s=95, color="#0284c7" if zid <= 8 else ("#d97706" if zid in (9, 10) else "#0369a1"), zorder=6, edgecolors="white", linewidths=1.2)
        cx_cm, cy_cm = int(round(zx * 100)), int(round(zy * 100))
        if zid == 6:
            y_off, va = -0.16, "bottom"
        elif zid in (9, 10):
            y_off, va = -0.11, "bottom"
        else:
            y_off, va = 0.17, "top"
        ax.text(
            zx,
            zy + y_off,
            f"Z{zid}\n({cx_cm}, {cy_cm}) cm",
            ha="center",
            va=va,
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#94a3b8", alpha=0.92),
            zorder=7,
        )

    # 4. Vẽ 3 Anchor
    for aid in config.ANCHOR_IDS:
        ax_m, ay_m = config.ANCHORS[aid]["pos"]
        ax.scatter([ax_m], [ay_m], marker="^", s=200, color="#dc2626", edgecolors="white", linewidths=1.5, zorder=8)
        ox = 0.14 if ax_m < 1.0 or aid == "A3" else -0.14
        oy = 0.18 if ay_m < 1.0 else -0.12
        ax.text(
            ax_m + ox,
            ay_m + oy,
            f"{aid} ({int(round(ax_m*100))}, {int(round(ay_m*100))})",
            fontsize=8.5,
            fontweight="bold",
            color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#fef2f2", edgecolor="#fca5a5"),
            zorder=9,
        )

    # Thước chia ô theo cm
    x_ticks = [0.0, 1.08, 2.15, 3.23, 3.89, 4.28, 5.11, 5.32]
    y_ticks = [0.0, 1.09, 1.91, 2.05, 2.19, 2.68, 3.28]
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"{int(round(v*100))}" for v in x_ticks], fontsize=8)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{int(round(v*100))}" for v in y_ticks], fontsize=8)

    ax.set_xlim(-0.25, config.ROOM_WIDTH + 0.25)
    ax.set_ylim(-0.22, config.ROOM_LENGTH + 0.25)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("Trục X từ tường trái (cm) — Chia Phòng chính: 108 | 107 | 108 cm • Hành lang: 105 | 104 cm", fontsize=9)
    ax.set_ylabel("Trục Y từ tường trên (cm) — 109 | 110 | 109 cm", fontsize=9)
    ax.set_title("SƠ ĐỒ CHIA 12 ZONES THỰC TẾ (Đơn vị tâm & ranh giới: cm) — Chuẩn bị Thu Dữ Liệu", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"[OK] Đã xuất sơ đồ 12 Zones tại: {OUT_PATH}")


if __name__ == "__main__":
    main()

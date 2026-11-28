"""
CÔNG CỤ PHÂN TÍCH DỮ LIỆU CALIBRATION & NHIỄU THỰC TẾ
Đọc data/noise_calibration.csv và/hoặc data/fingerprint_dataset.csv (hoặc dùng --demo):
  1. Tính Mean, Std (sigma), Variance R = sigma^2, tỷ lệ outlier > 3*sigma cho từng Anchor.
  2. Hồi quy mô hình Log-Distance Path Loss để ước lượng RSSI_AT_1M và hệ số suy hao n.
  3. Phân tích mức độ chồng lấn giữa các Zone / điểm đo và xuất biểu đồ vào reports/.
"""

import argparse
import math
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOISE_CSV = os.path.join(ROOT_DIR, "data", "noise_calibration.csv")
FP_CSV = os.path.join(ROOT_DIR, "data", "fingerprint_dataset.csv")
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")


def generate_demo_data(seed=42):
    """Sinh dữ liệu mẫu giả lập để kiểm thử pipeline phân tích khi chưa có CSV thực tế."""
    rng = np.random.default_rng(seed)

    # 1. Dữ liệu đo nhiễu tĩnh tại tâm phòng (2.0, 2.5)
    noise_rows = []
    anchor_stds = {"A1": 3.4, "A2": 3.8, "A3": 3.6}
    for aid in config.ANCHOR_IDS:
        ax, ay = config.ANCHORS[aid]["pos"]
        d = math.hypot(2.0 - ax, 2.5 - ay)
        base = config.RSSI_AT_1M - 10.0 * config.PATH_LOSS_EXPONENT * math.log10(max(d, 0.3))
        std = anchor_stds.get(aid, 3.5)
        for i in range(250):
            val = base + rng.normal(0.0, std) - abs(rng.rayleigh(0.9))
            if rng.random() < 0.03:
                val -= 12.0
            noise_rows.append({
                "anchor_id": aid,
                "rssi": round(float(val), 1),
                "rssi_min": round(float(val - 1.5), 1),
                "rssi_max": round(float(val + 1.5), 1),
                "count": 2,
                "label": "center_demo",
                "timestamp": 1700000000.0 + i * 0.2,
            })
    noise_df = pd.DataFrame(noise_rows)

    # 2. Dữ liệu Fingerprinting 12 Zones kèm (x, y)
    fp_rows = []
    for z_id, (zx, zy) in config.ZONE_CENTERS.items():
        for i in range(100):
            row = {}
            for aid in config.ANCHOR_IDS:
                ax, ay = config.ANCHORS[aid]["pos"]
                d = max(0.3, math.hypot(zx - ax, zy - ay))
                base = config.RSSI_AT_1M - 10.0 * config.PATH_LOSS_EXPONENT * math.log10(d)
                val = base + rng.normal(0.0, 3.2) - abs(rng.rayleigh(0.8))
                row[f"rssi_{aid}"] = round(float(val), 1)
            row["x"] = zx
            row["y"] = zy
            row["zone_id"] = z_id
            row["timestamp"] = 1700001000.0 + z_id * 100 + i * 0.2
            fp_rows.append(row)
    fp_df = pd.DataFrame(fp_rows)
    return noise_df, fp_df


def analyze_noise(noise_df):
    print("\n===============================================================================")
    print(" 1. PHÂN TÍCH PHƯƠNG SAI NHIỄU THỰC TẾ THEO TỪNG ANCHOR (KALMAN 1D R CANDIDATES)")
    print("===============================================================================")
    print(f"{'Anchor':<8} | {'Mẫu':>5} | {'Mean':>8} | {'Std σ':>7} | {'Var R=σ²':>9} | {'Outlier>3σ':>11} | {'Jitter':>7}")
    print("-" * 79)

    fig, axes = plt.subplots(1, len(config.ANCHOR_IDS), figsize=(4.5 * len(config.ANCHOR_IDS), 4), squeeze=False)
    for idx, aid in enumerate(config.ANCHOR_IDS):
        sub = noise_df[noise_df["anchor_id"] == aid]
        vals = sub["rssi"].dropna().to_numpy(dtype=float)
        ax_plot = axes[0, idx]

        if len(vals) == 0:
            print(f"{aid:<8} | {0:>5} | {'N/A':>8} | {'N/A':>7} | {'N/A':>9} | {'N/A':>11} | {'N/A':>7}")
            ax_plot.set_title(f"{aid} (Không có dữ liệu)")
            continue

        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        var_v = std_v ** 2
        outliers = int(np.sum(np.abs(vals - mean_v) > 3.0 * max(std_v, 1e-6)))
        outlier_pct = 100.0 * outliers / len(vals)
        jitter = float(np.max(vals) - np.min(vals))

        print(
            f"{aid:<8} | {len(vals):>5d} | {mean_v:>8.2f} | {std_v:>7.2f} | "
            f"{var_v:>9.2f} | {outliers:>4d} ({outlier_pct:4.1f}%) | {jitter:>7.1f}"
        )

        ax_plot.hist(vals, bins=25, color="#4299e1", alpha=0.75, edgecolor="#1a202c")
        ax_plot.axvline(mean_v, color="#e53e3e", linestyle="--", linewidth=1.8, label=f"Mean={mean_v:.1f}")
        ax_plot.set_title(f"{aid} | σ={std_v:.2f}, R={var_v:.2f}")
        ax_plot.set_xlabel("RSSI (dBm)")
        ax_plot.set_ylabel("Số mẫu")
        ax_plot.legend(fontsize=8)
        ax_plot.grid(alpha=0.25)

    print("-" * 79)
    print("-> Gợi ý: Dùng giá trị Var R = σ² ở trên để hiệu chỉnh tham số nhiễu đo lường Kalman sau này.")
    fig.suptitle("Phân bố nhiễu RSSI tĩnh theo từng Anchor", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path = os.path.join(REPORTS_DIR, "noise_distribution.png")
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[Biểu đồ] Đã lưu: {out_path}")


def analyze_path_loss_and_zones(fp_df):
    # Bổ sung (x, y) từ zone_id nếu file cũ chưa có cột x, y
    if "x" not in fp_df.columns or "y" not in fp_df.columns:
        if "zone_id" not in fp_df.columns:
            print("[Cảnh báo] Tập fingerprint không có cột (x, y) hoặc zone_id để hồi quy Path Loss.")
            return
        fp_df = fp_df.copy()
        fp_df["x"] = fp_df["zone_id"].map(lambda z: config.ZONE_CENTERS.get(int(z), (2.0, 2.5))[0])
        fp_df["y"] = fp_df["zone_id"].map(lambda z: config.ZONE_CENTERS.get(int(z), (2.0, 2.5))[1])

    print("\n===============================================================================")
    print(" 2. HỒI QUY MÔ HÌNH SUY HAO LOG-DISTANCE: RSSI(d) = RSSI_AT_1M - 10*n*log10(d)")
    print("===============================================================================")

    all_log_d = []
    all_rssi = []
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = ["#e53e3e", "#38a169", "#3182ce", "#d69e2e"]

    for idx, aid in enumerate(config.ANCHOR_IDS):
        col = f"rssi_{aid}"
        if col not in fp_df.columns:
            continue
        ax_pos, ay_pos = config.ANCHORS[aid]["pos"]
        dists = np.hypot(fp_df["x"].to_numpy(dtype=float) - ax_pos, fp_df["y"].to_numpy(dtype=float) - ay_pos)
        dists = np.maximum(dists, 0.25)
        log_d = np.log10(dists)
        rssi_vals = fp_df[col].to_numpy(dtype=float)

        slope, intercept = np.polyfit(log_d, rssi_vals, 1)
        n_est = -slope / 10.0
        print(f"  {aid}: RSSI_AT_1M ≈ {intercept:6.2f} dBm | Path Loss Exponent n ≈ {n_est:4.2f}")

        all_log_d.append(log_d)
        all_rssi.append(rssi_vals)
        ax.scatter(10.0 * log_d, rssi_vals, alpha=0.22, s=14, color=colors[idx % len(colors)], label=f"{aid} (n={n_est:.2f})")

    if all_log_d:
        cat_log_d = np.concatenate(all_log_d)
        cat_rssi = np.concatenate(all_rssi)
        slope_g, intercept_g = np.polyfit(cat_log_d, cat_rssi, 1)
        n_global = -slope_g / 10.0
        print(f"  -------------------------------------------------------------")
        print(f"  TOÀN CỤC: RSSI_AT_1M ≈ {intercept_g:6.2f} dBm | n ≈ {n_global:4.2f}")

        x_line = np.linspace(float(np.min(cat_log_d)), float(np.max(cat_log_d)), 100)
        y_line = intercept_g + slope_g * x_line
        ax.plot(10.0 * x_line, y_line, color="black", linewidth=2.2, label=f"Fit chung: RSSI0={intercept_g:.1f}, n={n_global:.2f}")

    ax.set_xlabel("10 * log10(khoảng cách d [m])")
    ax.set_ylabel("RSSI (dBm)")
    ax.set_title("Hồi quy Log-Distance Path Loss từ dữ liệu thực địa")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    pl_path = os.path.join(REPORTS_DIR, "path_loss_fit.png")
    fig.savefig(pl_path, dpi=140)
    plt.close(fig)
    print(f"[Biểu đồ] Đã lưu: {pl_path}")

    # Phân tích mức độ chồng lấn giữa các Zone (nếu có zone_id >= 0)
    if "zone_id" in fp_df.columns:
        z_df = fp_df[fp_df["zone_id"] >= 0]
        if not z_df.empty:
            zones = sorted(z_df["zone_id"].unique())
            fig_z, ax_z = plt.subplots(figsize=(9, 4.8))
            for idx, aid in enumerate(config.ANCHOR_IDS):
                col = f"rssi_{aid}"
                if col not in z_df.columns:
                    continue
                means = [z_df[z_df["zone_id"] == z][col].mean() for z in zones]
                stds = [z_df[z_df["zone_id"] == z][col].std(ddof=1) for z in zones]
                ax_z.errorbar(
                    np.array(zones) + (idx - 1) * 0.14,
                    means,
                    yerr=stds,
                    fmt="o-",
                    capsize=3,
                    linewidth=1.5,
                    color=colors[idx % len(colors)],
                    label=aid,
                )
            ax_z.set_xticks(zones)
            ax_z.set_xticklabels([f"Z{int(z)}" for z in zones])
            ax_z.set_xlabel("Zone ID")
            ax_z.set_ylabel("RSSI Mean ± Std (dBm)")
            ax_z.set_title("Độ phân tách & chồng lấn RSSI giữa các Zone")
            ax_z.legend()
            ax_z.grid(alpha=0.3)
            fig_z.tight_layout()
            zo_path = os.path.join(REPORTS_DIR, "zone_overlap.png")
            fig_z.savefig(zo_path, dpi=140)
            plt.close(fig_z)
            print(f"[Biểu đồ] Đã lưu: {zo_path}")


def main():
    parser = argparse.ArgumentParser(description="Phân tích phương sai nhiễu RSSI và Path Loss")
    parser.add_argument("--demo", action="store_true", help="Sinh dữ liệu mẫu để chạy thử ngay")
    args = parser.parse_args()

    os.makedirs(REPORTS_DIR, exist_ok=True)

    if args.demo:
        print("[Chế độ DEMO] Đang sinh dữ liệu giả lập để kiểm thử phân tích calibration...")
        noise_df, fp_df = generate_demo_data()
    else:
        noise_df = pd.read_csv(NOISE_CSV) if os.path.exists(NOISE_CSV) else None
        fp_df = pd.read_csv(FP_CSV) if os.path.exists(FP_CSV) else None

    if noise_df is None and fp_df is None:
        print("[Thông báo] Chưa tìm thấy data/noise_calibration.csv hoặc data/fingerprint_dataset.csv.")
        print("Gợi ý: Chạy 'python data_collector.py' với phần cứng thật hoặc dùng cờ '--demo'.")
        return

    if noise_df is not None and not noise_df.empty:
        analyze_noise(noise_df)
    else:
        print("[Ghi chú] Chưa có data/noise_calibration.csv -> bỏ qua phân tích nhiễu tĩnh.")

    if fp_df is not None and not fp_df.empty:
        analyze_path_loss_and_zones(fp_df)
    else:
        print("[Ghi chú] Chưa có data/fingerprint_dataset.csv -> bỏ qua phân tích Path Loss & Zone.")


if __name__ == "__main__":
    main()

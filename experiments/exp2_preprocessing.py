"""
Experiment 2 — Tiền xử lý & Trích xuất 6 Đặc trưng trên Cửa sổ Trượt (W = 5).
Tính toán độ giảm độ lệch chuẩn tín hiệu giữa rssi_max gốc từng khung và đường cực đại W=5,
và vẽ đồ thị chuỗi thời gian thực tế tại Zone Z1.

CLI:
  python experiments/exp2_preprocessing.py --data data/rf_6zones.csv --zone 1 --window 5 --out-dir outputs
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
from experiments.metrics_and_models import ANCHOR_MAX_COLS, extract_window_features, load_rssi_csv


def analyze_smoothing_effect(df, window=5):
    """Compare raw per-frame rssi_max std vs sliding-window max std across all 6 zones."""
    rows = []
    for z in range(6):
        m = df[df["zone_id"] == z][ANCHOR_MAX_COLS].to_numpy(dtype=float)
        f6 = extract_window_features(m, window=window, agg="max", include_diffs=True)
        raw_std = float(np.nanmean(np.nanstd(m, axis=0)))
        max_std = float(np.mean(np.std(f6[:, :3], axis=0)))
        rows.append({
            "Zone": f"Z{z}",
            "Raw rssi_max Std (dB)": round(raw_std, 2),
            f"Sliding Max W={window} Std (dB)": round(max_std, 2),
            "Giảm nhiễu (%)": round(100.0 * (raw_std - max_std) / max(1e-9, raw_std), 1),
        })
    return pd.DataFrame(rows)


def plot_sliding_max_timeseries(df, zone_id, frames, window, out_png):
    """Plot raw per-frame rssi_max vs sliding-window Max (W) for Anchor A1."""
    sub = df[df["zone_id"] == zone_id].iloc[:frames].reset_index(drop=True)
    t_sec = np.arange(len(sub)) * 0.4
    raw_a1 = sub["rssi_max_A1"].to_numpy(dtype=float)
    feats = extract_window_features(sub[ANCHOR_MAX_COLS].to_numpy(dtype=float), window=window, agg="max")
    max_a1 = feats[:, 0]

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    ax.plot(t_sec, raw_a1, color="#60A5FA", lw=1.3, marker="o", ms=3.0, label="Tín hiệu gốc từng khung (rssi_max)")
    ax.plot(t_sec, max_a1, color="#1D4ED8", lw=2.3, label=f"RSSI cực đại cửa sổ trượt (W = {window})")
    ax.fill_between(t_sec, raw_a1, max_a1, color="#DBEAFE", alpha=0.45)
    ax.set_xlabel(f"Thời gian đo tại Zone Z{zone_id} (giây)")
    ax.set_ylabel("Cường độ tín hiệu Anchor A1 (dBm)")
    ax.set_title(f"Lọc suy hao đa đường bằng RSSI cực đại (W = {window})")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Experiment 2: Sliding-window Max preprocessing analysis")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv or directory")
    parser.add_argument("--zone", type=int, default=1, help="Zone ID to plot (default: 1)")
    parser.add_argument("--frames", type=int, default=75, help="Number of frames to plot (default: 75)")
    parser.add_argument("--window", type=int, default=5, help="Sliding window size W (default: 5)")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save CSV & PNG outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df, csv_path = load_rssi_csv(args.data)
    stats_df = analyze_smoothing_effect(df, window=args.window)

    csv_out = os.path.join(args.out_dir, "exp2_smoothing_stats.csv")
    png_out = os.path.join(args.out_dir, "exp2_preprocessing_timeseries.png")
    stats_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    plot_sliding_max_timeseries(df, args.zone, args.frames, args.window, png_out)

    print(f"=== EXPERIMENT 2: TIỀN XỬ LÝ CỬA SỔ TRƯỢT W={args.window} ({csv_path}) ===")
    print(stats_df.to_string(index=False))
    print(f"Saved table -> {csv_out}")
    print(f"Saved chart -> {png_out}")


if __name__ == "__main__":
    main()

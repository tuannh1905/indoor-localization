"""
Experiment 6 — Đo độ trễ xử lý theo từng thành phần thuật toán (BẢNG IV).
Huấn luyện Zone6MLLocalizer trên dữ liệu thật, đo thời gian thực thi qua N=900 gói JSON:
  1. Giải mã JSON & tách vector
  2. Trích xuất 6 đặc trưng (W = 5)
  3. Suy luận Random Forest (150 cây)
  4. Cập nhật Hybrid HMM (6x6)

CLI:
  python experiments/exp6_latency.py --data data/rf_6zones.csv --out-dir outputs
"""

import argparse
import json
import os
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.zone6_ml import Zone6MLLocalizer
from experiments.metrics_and_models import load_rssi_csv


def benchmark_pipeline_latency(csv_path, df, warmup=30):
    """Profile per-stage inference latency across all JSON payloads in the dataset."""
    loc = Zone6MLLocalizer.from_csv(csv_path, walk_csv_path=None)
    aids = list(config.ANCHOR_IDS)

    payloads = []
    for idx, row in df.iterrows():
        rssi = {a: (None if pd.isna(row[f"rssi_{a}"]) else float(row[f"rssi_{a}"])) for a in aids}
        rmax = {a: (None if pd.isna(row[f"rssi_max_{a}"]) else float(row[f"rssi_max_{a}"])) for a in aids}
        payloads.append(json.dumps({"seq": int(idx), "rssi": rssi, "rssi_max": rmax}))

    for raw_s in payloads[:warmup]:
        loc.predict_step(json.loads(raw_s), dt_sec=loc.dt_nominal)
    loc.reset()

    t_json, t_feat, t_rf, t_hmm, t_total = [], [], [], [], []
    for raw_s in payloads:
        t0 = time.perf_counter()
        data = json.loads(raw_s)
        raw_vec, max_vec = loc._parse_frame(data)
        t1 = time.perf_counter()

        feat, _ = loc.extractor.update(raw_vec, max_vec=max_vec)
        t2 = time.perf_counter()

        probs = loc.classifier.predict_proba(feat.reshape(1, -1))[0]
        full_p = np.full(loc.num_zones, 1e-4, dtype=float)
        for idx_c, cls_id in enumerate(loc.classifier.classes_):
            full_p[int(cls_id)] = max(1e-4, float(probs[idx_c]))
        t3 = time.perf_counter()

        em = np.power(full_p, loc.prob_power)
        prior = np.full(loc.num_zones, 1.0 / loc.num_zones) if not loc._initialized else (loc._AT @ loc.belief)
        loc._initialized = True
        post = prior * em
        loc.belief = post / float(np.sum(post))
        loc._update_zone_with_hysteresis(loc.belief)
        t4 = time.perf_counter()

        t_json.append((t1 - t0) * 1000.0)
        t_feat.append((t2 - t1) * 1000.0)
        t_rf.append((t3 - t2) * 1000.0)
        t_hmm.append((t4 - t3) * 1000.0)
        t_total.append((t4 - t0) * 1000.0)

    return pd.DataFrame([
        {"Thành phần xử lý": "Giải mã JSON & tách vector", "Trung bình (ms)": round(float(np.mean(t_json)), 3), "P95 (ms)": round(float(np.percentile(t_json, 95)), 3)},
        {"Thành phần xử lý": "Trích xuất 6 đặc trưng (W=5)", "Trung bình (ms)": round(float(np.mean(t_feat)), 3), "P95 (ms)": round(float(np.percentile(t_feat, 95)), 3)},
        {"Thành phần xử lý": "Suy luận Random Forest (150 cây)", "Trung bình (ms)": round(float(np.mean(t_rf)), 3), "P95 (ms)": round(float(np.percentile(t_rf, 95)), 3)},
        {"Thành phần xử lý": "Cập nhật Hybrid HMM (6x6)", "Trung bình (ms)": round(float(np.mean(t_hmm)), 3), "P95 (ms)": round(float(np.percentile(t_hmm, 95)), 3)},
        {"Thành phần xử lý": "Tổng thuật toán PC (T_algo)", "Trung bình (ms)": round(float(np.mean(t_total)), 3), "P95 (ms)": round(float(np.percentile(t_total, 95)), 3)},
    ])


def plot_latency_breakdown(lat_df, out_png):
    """Plot horizontal bar chart of component-wise processing latency (ms)."""
    sub = lat_df.iloc[:4]
    fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=200)
    y_pos = np.arange(len(sub))
    colors = ["#60A5FA", "#34D399", "#2563EB", "#8B5CF6"]
    bars = ax.barh(y_pos, sub["Trung bình (ms)"], color=colors, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["Thành phần xử lý"], fontsize=8.8)
    ax.set_xlabel("Thời gian xử lý trung bình (ms)")
    total_ms = float(lat_df.iloc[-1]["Trung bình (ms)"])
    ax.set_title(f"Phân rã độ trễ xử lý thuật toán (Tổng = {total_ms:.2f} ms / khung 400 ms)")
    ax.grid(axis="x", ls="--", alpha=0.35)
    for bar, val in zip(bars, sub["Trung bình (ms)"]):
        ax.text(val + total_ms * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f} ms", va="center", fontsize=8.2, fontweight="bold")
    ax.set_xlim(0, total_ms * 1.25)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Experiment 6: Component-wise processing latency (Table IV)")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv or directory")
    parser.add_argument("--warmup", type=int, default=30, help="Warm-up frames before timing (default: 30)")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save CSV & PNG outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df, csv_path = load_rssi_csv(args.data)
    lat_df = benchmark_pipeline_latency(csv_path, df, warmup=args.warmup)

    csv_out = os.path.join(args.out_dir, "table4_latency.csv")
    png_out = os.path.join(args.out_dir, "exp6_latency_breakdown.png")
    lat_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    plot_latency_breakdown(lat_df, png_out)

    total_ms = float(lat_df.iloc[-1]["Trung bình (ms)"])
    print(f"=== EXPERIMENT 6 (BẢNG IV): ĐỘ TRỄ XỬ LÝ ({csv_path}, N={len(df)}) ===")
    print(f"CPU: {platform.processor() or platform.machine()} | Python {platform.python_version()}")
    print(lat_df.to_string(index=False))
    print(f"Tỷ lệ chiếm dụng chu kỳ 400 ms: {100.0 * total_ms / 400.0:.2f}%")
    print(f"Saved table -> {csv_out}")
    print(f"Saved chart -> {png_out}")


if __name__ == "__main__":
    main()

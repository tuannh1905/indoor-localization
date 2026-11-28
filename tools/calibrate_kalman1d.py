"""
CÔNG CỤ THU MẪU TĨNH & HIỆU CHỈNH THAM SỐ KALMAN 1D (R, Q) CHO TỪNG ANCHOR
Chạy:
  - Thu live 200 khung (~40s): python tools/calibrate_kalman1d.py --frames 200
  - Phân tích lại từ CSV đã thu: python tools/calibrate_kalman1d.py --replay data/kalman_static_raw.csv
"""

import argparse
from collections import deque
import csv
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paho.mqtt.client as mqtt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.kalman1d import DualStageAnchorFilter, KalmanFilter1D

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")
RAW_FRAME_CSV = os.path.join(DATA_DIR, "kalman_static_raw.csv")
NOISE_CSV = os.path.join(DATA_DIR, "noise_calibration.csv")
PLOT_PATH = os.path.join(REPORTS_DIR, "kalman_calibration.png")


def capture_live_frames(n_frames=200, label="static_cal", timeout_sec=75.0):
    os.makedirs(DATA_DIR, exist_ok=True)
    frames = []
    broker = "127.0.0.1" if config.MQTT_BROKER == "localhost" else config.MQTT_BROKER
    cid = f"IPS_Kalman_Cal_{os.getpid()}"

    if hasattr(mqtt, "CallbackAPIVersion"):
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid)

        def on_connect(cli, userdata, flags, reason_code, properties):
            cli.subscribe(config.MQTT_TAG_TOPIC)
            print(f"[MQTT] Kết nối {broker}:{config.MQTT_PORT} — Đang thu {n_frames} khung ({label})...", flush=True)
    else:
        client = mqtt.Client(client_id=cid)

        def on_connect(cli, userdata, flags, rc):
            cli.subscribe(config.MQTT_TAG_TOPIC)
            print(f"[MQTT] Kết nối {broker}:{config.MQTT_PORT} — Đang thu {n_frames} khung ({label})...", flush=True)

    def on_message(cli, userdata, msg):
        if len(frames) >= n_frames:
            return
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        rssi_map = payload.get("rssi")
        if not isinstance(rssi_map, dict):
            return

        row = {
            "seq": payload.get("seq", len(frames) + 1),
            "timestamp": round(time.time(), 4),
        }
        for aid in config.ANCHOR_IDS:
            val = rssi_map.get(aid)
            row[aid] = float(val) if val is not None else None
        frames.append(row)
        if len(frames) % 25 == 0 or len(frames) == n_frames:
            print(f"  [Thu mẫu] {len(frames)}/{n_frames} khung...", flush=True)

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(broker, config.MQTT_PORT, keepalive=30)
    client.loop_start()

    t0 = time.time()
    try:
        while len(frames) < n_frames and (time.time() - t0) < timeout_sec:
            time.sleep(0.05)
    finally:
        client.loop_stop()
        client.disconnect()

    if len(frames) == 0:
        raise RuntimeError("Không nhận được gói nào từ Tag ESP32-S3 trên topic ips/tag/rssi!")

    # 1. Lưu raw frame-by-frame (giữ nguyên các ô null)
    with open(RAW_FRAME_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seq", "timestamp"] + list(config.ANCHOR_IDS))
        for fr in frames:
            writer.writerow(
                [fr["seq"], fr["timestamp"]]
                + [fr[aid] if fr[aid] is not None else "" for aid in config.ANCHOR_IDS]
            )

    # 2. Lưu định dạng chuẩn data/noise_calibration.csv cho analyze_calibration.py
    with open(NOISE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["anchor_id", "rssi", "rssi_min", "rssi_max", "count", "label", "timestamp"])
        for fr in frames:
            for aid in config.ANCHOR_IDS:
                val = fr[aid]
                if val is not None:
                    writer.writerow([aid, val, val, val, 1, label, fr["timestamp"]])

    print(f"[Lưu CSV] Đã lưu {len(frames)} khung -> {RAW_FRAME_CSV}")
    print(f"[Lưu CSV] Đã cập nhật -> {NOISE_CSV}")
    return frames


def load_frames_csv(csv_path):
    frames = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            item = {"seq": row.get("seq", ""), "timestamp": float(row["timestamp"])}
            for aid in config.ANCHOR_IDS:
                raw_s = (row.get(aid) or "").strip()
                item[aid] = float(raw_s) if raw_s != "" else None
            frames.append(item)
    return frames


def eval_step_response(q, r, use_median=True):
    """Đo số bước 200ms để đạt 90% của một bước nhảy thật -10 dBm."""
    flt = DualStageAnchorFilter(q=q, r=r, median_window=3) if use_median else KalmanFilter1D(q=q, r=r)
    for _ in range(25):
        flt.update(-60.0)
    for step in range(1, 41):
        out = flt.update(-70.0)
        if out <= -69.0:
            return step
    return 40


def run_median3_series(series):
    buf = deque(maxlen=3)
    out = []
    last_val = -70.0
    for v in series:
        if v is not None:
            buf.append(float(v))
            last_val = float(np.median(buf))
        out.append(last_val)
    return np.asarray(out, dtype=float)


def run_kalman_series(series, q, r, use_median):
    flt = DualStageAnchorFilter(q=q, r=r, median_window=3) if use_median else KalmanFilter1D(q=q, r=r)
    return np.asarray([flt.update(v) for v in series], dtype=float)


def analyze_and_plot(frames, use_config_params=False):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    n_total = len(frames)
    candidate_qs = (0.15, 0.30, 0.50, 1.00)
    recommended = {}

    print("\n============================================================================================")
    print(f" 1. THỐNG KÊ NHIỄU THỰC TẾ TRÊN {n_total} KHUNG TĨNH (200ms/khung)")
    print("============================================================================================")
    print(f"{'Anchor':<6} | {'Hợp lệ':>9} | {'Null %':>7} | {'Mean':>8} | {'Std σ':>7} | {'Var R_raw':>9} | {'σ_MAD':>7} | {'R_robust':>8} | {'Out>3σ':>7}")
    print("-" * 92)

    high_null_anchors = []
    anchor_series = {}
    for aid in config.ANCHOR_IDS:
        series = [fr[aid] for fr in frames]
        anchor_series[aid] = series
        valid = np.asarray([v for v in series if v is not None], dtype=float)
        null_pct = 100.0 * (n_total - len(valid)) / max(1, n_total)
        if null_pct > 40.0:
            high_null_anchors.append((aid, null_pct))

        if len(valid) < 5:
            print(f"{aid:<6} | {len(valid):>4}/{n_total:<4} | {null_pct:>6.1f}% | {'N/A':>8} | {'N/A':>7} | {'N/A':>9} | {'N/A':>7} | {'N/A':>8} | {'N/A':>7}")
            recommended[aid] = {"R": 25.0, "Q": 0.35}
            continue

        mean_v = float(np.mean(valid))
        std_raw = float(np.std(valid, ddof=1))
        var_raw = std_raw * std_raw
        med_v = float(np.median(valid))
        mad = float(np.median(np.abs(valid - med_v)))
        sigma_mad = 1.4826 * mad if mad > 1e-6 else std_raw
        var_robust = max(4.0, sigma_mad * sigma_mad)
        out_pct = 100.0 * float(np.sum(np.abs(valid - med_v) > 3.0 * max(sigma_mad, 1.0))) / len(valid)

        print(
            f"{aid:<6} | {len(valid):>4}/{n_total:<4} | {null_pct:>6.1f}% | "
            f"{mean_v:>8.2f} | {std_raw:>7.2f} | {var_raw:>9.2f} | {sigma_mad:>7.2f} | {var_robust:>8.2f} | {out_pct:>6.1f}%"
        )

        # Chọn Q tối ưu cân bằng giữa lọc mượt tĩnh & độ trễ đáp ứng bước nhảy -10 dBm
        if use_config_params and aid in getattr(config, "KALMAN_PARAMS", {}):
            r_use = float(config.KALMAN_PARAMS[aid]["R"])
            q_use = float(config.KALMAN_PARAMS[aid]["Q"])
        else:
            r_use = round(var_robust, 2)
            best_q = 0.50
            for q_cand in candidate_qs:
                steps_90 = eval_step_response(q_cand, r_use, use_median=True)
                if steps_90 <= 12:  # <= 2.4s đạt 90% của bước nhảy 10 dBm
                    best_q = q_cand
                    break
            q_use = best_q
        recommended[aid] = {"R": r_use, "Q": q_use, "var_raw": round(var_raw, 2), "std_raw": round(std_raw, 2)}

    print("-" * 92)
    if high_null_anchors:
        print(f"[CẢNH BÁO] Kênh mất gói > 40%: {high_null_anchors}. Hãy kiểm tra nguồn/ăng-ten trước khi tin cậy thông số!")

    print("\n============================================================================================")
    print(" 2. SO SÁNH HIỆU QUẢ CÁC BỘ LỌC & THAM SỐ KALMAN ĐỀ XUẤT")
    print("============================================================================================")
    print(f"{'Anchor':<6} | {'(R, Q) dùng':<15} | {'Raw σ / Var':<14} | {'Med3 σ / Var':<14} | {'K1D σ / Var':<14} | {'Dual σ / Var':<14} | {'Giảm Var':>8} | {'Đáp ứng 90%':>11}")
    print("-" * 112)

    fig, axes = plt.subplots(len(config.ANCHOR_IDS), 2, figsize=(13.2, 3.6 * len(config.ANCHOR_IDS)))
    if len(config.ANCHOR_IDS) == 1:
        axes = np.asarray([axes])

    for idx, aid in enumerate(config.ANCHOR_IDS):
        series = anchor_series[aid]
        valid = np.asarray([v for v in series if v is not None], dtype=float)
        r_use = recommended[aid]["R"]
        q_use = recommended[aid]["Q"]

        if len(valid) < 5:
            continue

        med3 = run_median3_series(series)
        k1d = run_kalman_series(series, q=q_use, r=r_use, use_median=False)
        dual = run_kalman_series(series, q=q_use, r=r_use, use_median=True)

        # Bỏ 5 khung đầu khi khởi động bộ lọc để đánh giá độ ổn định tĩnh công bằng
        warm = 5 if len(series) > 20 else 0
        raw_std = float(np.std(valid, ddof=1))
        raw_var = raw_std * raw_std
        m_std, m_var = float(np.std(med3[warm:], ddof=1)), float(np.var(med3[warm:], ddof=1))
        k_std, k_var = float(np.std(k1d[warm:], ddof=1)), float(np.var(k1d[warm:], ddof=1))
        d_std, d_var = float(np.std(dual[warm:], ddof=1)), float(np.var(dual[warm:], ddof=1))
        red_pct = 100.0 * (1.0 - d_var / max(raw_var, 1e-6))
        step_90 = eval_step_response(q_use, r_use, use_median=True)

        print(
            f"{aid:<6} | R={r_use:<5.1f} Q={q_use:<4.2f} | "
            f"{raw_std:4.2f}/{raw_var:6.2f}   | {m_std:4.2f}/{m_var:6.2f}   | "
            f"{k_std:4.2f}/{k_var:6.2f}   | {d_std:4.2f}/{d_var:6.2f}   | "
            f"{red_pct:>6.1f}% | {step_90*0.2:>6.1f}s ({step_90}f)"
        )

        # Vẽ chuỗi thời gian & histogram
        ax_ts, ax_hist = axes[idx, 0], axes[idx, 1]
        t_axis = np.arange(len(series)) * 0.2
        raw_x = [t_axis[i] for i, v in enumerate(series) if v is not None]
        ax_ts.plot(raw_x, valid, ".", color="#94a3b8", markersize=4, alpha=0.7, label=f"Raw (σ={raw_std:.2f})")
        ax_ts.plot(t_axis, med3, "--", color="#f59e0b", linewidth=1.1, alpha=0.85, label=f"Median3 (σ={m_std:.2f})")
        ax_ts.plot(t_axis, dual, "-", color="#2563eb", linewidth=1.8, label=f"Dual Kalman (R={r_use:.1f}, Q={q_use:.2f}, σ={d_std:.2f})")
        ax_ts.set_title(f"{aid}: Chuỗi RSSI theo thời gian (Giảm phương sai {red_pct:.1f}%)")
        ax_ts.set_xlabel("Thời gian (giây)")
        ax_ts.set_ylabel("RSSI (dBm)")
        ax_ts.grid(alpha=0.25)
        ax_ts.legend(fontsize=8, loc="lower left")

        ax_hist.hist(valid, bins=16, alpha=0.45, color="#94a3b8", density=True, label="Raw")
        ax_hist.hist(dual[warm:], bins=14, alpha=0.65, color="#2563eb", density=True, label="Dual Kalman")
        ax_hist.set_title(f"{aid}: Phân phối trước vs sau Kalman 1D")
        ax_hist.set_xlabel("RSSI (dBm)")
        ax_hist.set_ylabel("Mật độ")
        ax_hist.grid(alpha=0.25)
        ax_hist.legend(fontsize=8)

    print("-" * 112)
    print("\n[Gợi ý config.KALMAN_PARAMS]:")
    print("KALMAN_PARAMS = {")
    for aid in config.ANCHOR_IDS:
        p = recommended[aid]
        print(f'    "{aid}": {{"R": {p["R"]}, "Q": {p["Q"]}, "gate_sigma": 3.0}},')
    print("}")

    fig.suptitle("Hiệu chỉnh Bộ lọc Kalman 1D + Rolling Median cho từng Anchor (A1, A2, A3)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"\n[Biểu đồ] Đã lưu tại: {PLOT_PATH}")
    return recommended, high_null_anchors


def main():
    parser = argparse.ArgumentParser(description="Thu mẫu & hiệu chỉnh Kalman 1D cho từng Anchor")
    parser.add_argument("--frames", type=int, default=200, help="Số khung 200ms cần thu khi chạy live")
    parser.add_argument("--label", type=str, default="static_cal", help="Nhãn điểm thu tĩnh")
    parser.add_argument("--replay", type=str, default=None, help="Đường dẫn CSV raw để phân tích lại không cần thu mới")
    args = parser.parse_args()

    if args.replay:
        frames = load_frames_csv(args.replay)
        analyze_and_plot(frames, use_config_params=True)
    else:
        frames = capture_live_frames(n_frames=args.frames, label=args.label)
        analyze_and_plot(frames, use_config_params=False)


if __name__ == "__main__":
    main()

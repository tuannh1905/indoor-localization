"""
Tái tạo BẢNG IV: Phân rã Độ trễ Xử lý theo Từng Thành phần Hệ thống (N = 900 gói JSON thực nghiệm).
Lưu ý: Số liệu ms thực tế phụ thuộc CPU máy chạy (PC nội bộ vs Google Colab Xeon CPU).

Cách chạy CLI:
  python paper_scripts/table4_latency.py --data data/rf_6zones.csv --out paper_outputs/table4_latency.csv
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.zone6_ml import Zone6MLLocalizer
from paper_scripts._common import DEFAULT_OUT_DIR, load_dataset


def build_json_payloads(df):
    aids = list(config.ANCHOR_IDS)
    payloads = []
    for idx, row in df.iterrows():
        rssi = {a: (None if pd.isna(row[f"rssi_{a}"]) else float(row[f"rssi_{a}"])) for a in aids}
        rmax = {a: (None if pd.isna(row[f"rssi_max_{a}"]) else float(row[f"rssi_max_{a}"])) for a in aids}
        payloads.append(json.dumps({"seq": int(idx), "rssi": rssi, "rssi_max": rmax}))
    return payloads


def main():
    parser = argparse.ArgumentParser(description="Reproduce Table IV: Component-Wise Processing Latency")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv (or directory)")
    parser.add_argument(
        "--out",
        default=os.path.join(DEFAULT_OUT_DIR, "table4_latency.csv"),
        help="Output CSV path",
    )
    parser.add_argument("--warmup", type=int, default=30, help="Warm-up iterations before timing (default: 30)")
    args = parser.parse_args()

    df, csv_path = load_dataset(args.data)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    loc = Zone6MLLocalizer.from_csv(csv_path, walk_csv_path=None)
    payloads = build_json_payloads(df)

    # Warm-up CPU caches
    for raw_s in payloads[: args.warmup]:
        loc.predict_step(json.loads(raw_s), dt_sec=loc.dt_nominal)
    loc.reset()

    t_json, t_feat, t_rf, t_hmm, t_total = [], [], [], [], []
    for raw_s in payloads:
        ta0 = time.perf_counter()

        # 1. JSON parse & vector extraction
        data = json.loads(raw_s)
        raw_vec, max_vec = loc._parse_frame(data)
        ta1 = time.perf_counter()

        # 2. 6-feature sliding-window extraction
        feat, _ = loc.extractor.update(raw_vec, max_vec=max_vec)
        ta2 = time.perf_counter()

        # 3. Random Forest 150-tree inference
        probs = loc.classifier.predict_proba(feat.reshape(1, -1))[0]
        full_p = np.full(loc.num_zones, 1e-4, dtype=float)
        for idx_c, cls_id in enumerate(loc.classifier.classes_):
            full_p[int(cls_id)] = max(1e-4, float(probs[idx_c]))
        ta3 = time.perf_counter()

        # 4. Hybrid HMM 6x6 + hysteresis update
        em = np.power(full_p, loc.prob_power)
        prior = np.full(loc.num_zones, 1.0 / loc.num_zones) if not loc._initialized else (loc._AT @ loc.belief)
        loc._initialized = True
        post = prior * em
        loc.belief = post / float(np.sum(post))
        loc._update_zone_with_hysteresis(loc.belief)
        ta4 = time.perf_counter()

        t_json.append((ta1 - ta0) * 1000.0)
        t_feat.append((ta2 - ta1) * 1000.0)
        t_rf.append((ta3 - ta2) * 1000.0)
        t_hmm.append((ta4 - ta3) * 1000.0)
        t_total.append((ta4 - ta0) * 1000.0)

    rows = [
        {"Thành phần đường ống xử lý": "Giải mã JSON & tách vector", "Trung bình (ms)": round(float(np.mean(t_json)), 3), "P95 (ms)": round(float(np.percentile(t_json, 95)), 3)},
        {"Thành phần đường ống xử lý": "Trích xuất 6 đặc trưng (W=5)", "Trung bình (ms)": round(float(np.mean(t_feat)), 3), "P95 (ms)": round(float(np.percentile(t_feat, 95)), 3)},
        {"Thành phần đường ống xử lý": "Suy luận Random Forest (150 cây)", "Trung bình (ms)": round(float(np.mean(t_rf)), 3), "P95 (ms)": round(float(np.percentile(t_rf, 95)), 3)},
        {"Thành phần đường ống xử lý": "Cập nhật Hybrid HMM (6x6)", "Trung bình (ms)": round(float(np.mean(t_hmm)), 3), "P95 (ms)": round(float(np.percentile(t_hmm, 95)), 3)},
        {"Thành phần đường ống xử lý": "Tổng thuật toán PC (T_algo)", "Trung bình (ms)": round(float(np.mean(t_total)), 3), "P95 (ms)": round(float(np.percentile(t_total, 95)), 3)},
    ]

    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out, index=False, encoding="utf-8-sig")

    print("=" * 74)
    print(f"BẢNG IV: PHÂN RÃ ĐỘ TRỄ XỬ LÝ TỪNG THÀNH PHẦN (N = {len(payloads)} gói JSON)")
    print(f"CPU: {platform.processor() or platform.machine()} | Python {platform.python_version()}")
    print("=" * 74)
    print(out_df.to_string(index=False))
    print("-" * 74)
    budget_pct = 100.0 * float(np.mean(t_total)) / 400.0
    print(f"Budget share of 400 ms hardware window: {budget_pct:.2f}%")
    print("Ghi chú: Broker Mosquitto nội bộ (1 chiều) ~0.288 ms được đo trực tiếp trên PC chạy Mosquitto.")
    print(f"Saved CSV -> {args.out}")


if __name__ == "__main__":
    main()

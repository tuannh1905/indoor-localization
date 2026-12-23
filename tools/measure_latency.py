"""
CÔNG CỤ KHẢO SÁT & PHÂN RÃ ĐỘ TRỄ TỪNG THÀNH PHẦN (END-TO-END LATENCY PROFILER)
Đo độc lập từng mắt xích trong hệ thống định vị BLE RSSI 6 Zone (không thay đổi thuật toán/firmware):

  1. Tầng Thuật toán trên PC (chính xác từng micro-giây):
       • T_json     : Giải mã chuỗi JSON & trích xuất vector [A1, A2, A3]
       • T_feature  : Cập nhật cửa sổ W=5, Missing-Floor & trích xuất 6 đặc trưng EnvMax-6
       • T_rf       : Suy luận RandomForestClassifier (150 cây)
       • T_hmm      : Lọc Forward HMM 6×6 + Hysteresis chốt tâm Zone
       • T_algo     : Tổng thời gian xử lý PC cho mỗi khung (ms)

  2. Độ trễ Phản hồi Chuyển Zone (Step-Response / Filter Lag):
       • Đo số khung & thời gian (giây) từ lúc người bước sang Zone mới đến khi đầu ra chốt đúng Zone mới
         (do cửa sổ trượt W=5 + HMM 6×6 + Hysteresis).

  3. Tầng Truyền thông Wi-Fi / MQTT (chế độ `--live`):
       • T_broker   : Độ trễ xử lý nội bộ Mosquitto Broker (local loopback ping)
       • dt_tag     : Chu kỳ xuất mẫu thực tế trên chip Tag ESP32-S3 (~400 ms)
       • dt_pc      : Khoảng cách giữa các gói đến PC qua MQTT
       • T_jitter   : Độ trễ mạng Wi-Fi/MQTT tương đối (One-Way Delay Jitter, không cần đồng bộ đồng hồ)
       • T_wifi_abs : (Tùy chọn khi cắm USB `--serial COM3`) Độ trễ MỘT CHIỀU TUYỆT ĐỐI từ lúc Tag
                      in Serial ngay trước `mqttClient.publish()` tới lúc PC nhận đúng mã `seq` qua MQTT!

Cách chạy:
  1) Đo ngoại tuyến tầng Thuật toán + Độ trễ chuyển Zone + Mosquitto local ping:
       python tools/measure_latency.py --offline

  2) Đo trực tuyến cả Wi-Fi/MQTT + Thuật toán khi Tag đang chạy (mặc định 60 gói ~ 24 giây):
       python tools/measure_latency.py --live --packets 60

  3) Đo ĐỘ TRỄ TUYỆT ĐỐI Wi-Fi/MQTT bằng cách cắm Tag vào cổng USB (vd COM3) song song MQTT:
       python tools/measure_latency.py --live --serial COM3 --packets 60
"""

import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.zone6_hmm import DEFAULT_6Z_CSV
from core.zone6_ml import Zone6MLLocalizer


def _stats_line(name, values_ms, unit="ms"):
    arr = np.asarray(values_ms, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return f"  • {name:28s}: (không có dữ liệu)"
    return (
        f"  • {name:28s}: mean={np.mean(arr):7.3f} {unit} | "
        f"p50={np.median(arr):7.3f} | p95={np.percentile(arr, 95):7.3f} | "
        f"p99={np.percentile(arr, 99):7.3f} | max={np.max(arr):7.3f} {unit}"
    )


def profile_single_step(localizer: Zone6MLLocalizer, payload_bytes: bytes, dt_sec=None):
    """Đo tách bạch thời gian 4 bước xử lý trên PC (ms) cho đúng 1 gói JSON."""
    t0 = time.perf_counter()
    data = json.loads(payload_bytes.decode("utf-8"))
    raw_vec, max_vec = localizer._parse_frame(data)
    t1 = time.perf_counter()

    has_any = bool(
        np.any(np.isfinite(raw_vec))
        or (max_vec is not None and np.any(np.isfinite(max_vec)))
    )
    feat, _ = localizer.extractor.update(raw_vec, max_vec=max_vec)
    t2 = time.perf_counter()

    any_floor = any(c >= localizer.extractor.missing_after for c in localizer.extractor._miss_cnt)
    if has_any or any_floor:
        probs = localizer.classifier.predict_proba(feat.reshape(1, -1))[0]
        full_p = np.full(localizer.num_zones, 1e-4, dtype=float)
        for idx_c, cls_id in enumerate(localizer.classifier.classes_):
            if 0 <= int(cls_id) < localizer.num_zones:
                full_p[int(cls_id)] = max(1e-4, float(probs[idx_c]))
        em = np.power(full_p, localizer.prob_power)
    else:
        em = np.ones(localizer.num_zones, dtype=float)
    t3 = time.perf_counter()

    if not localizer._initialized:
        prior = np.full(localizer.num_zones, 1.0 / float(localizer.num_zones), dtype=float)
        localizer._initialized = True
    else:
        steps = 1
        if dt_sec is not None and np.isfinite(dt_sec) and float(dt_sec) > 0.0:
            steps = max(1, min(8, int(round(float(dt_sec) / localizer.dt_nominal))))
        prior = localizer.belief
        for _ in range(steps):
            prior = localizer._AT @ prior

    post = prior * em
    tot = float(np.sum(post))
    localizer.belief = (
        (post / tot)
        if (tot > 0.0 and np.isfinite(tot))
        else np.full(localizer.num_zones, 1.0 / float(localizer.num_zones), dtype=float)
    )
    zone_id = localizer._update_zone_with_hysteresis(localizer.belief)
    t4 = time.perf_counter()

    return {
        "zone_id": zone_id,
        "t_json_ms": (t1 - t0) * 1000.0,
        "t_feat_ms": (t2 - t1) * 1000.0,
        "t_rf_ms": (t3 - t2) * 1000.0,
        "t_hmm_ms": (t4 - t3) * 1000.0,
        "t_total_ms": (t4 - t0) * 1000.0,
    }


def measure_local_broker_ping(n_pings=30):
    """Đo độ trễ nội bộ của Mosquitto Broker (PC publish -> Broker -> PC subscribe)."""
    broker = "127.0.0.1" if config.MQTT_BROKER == "localhost" else config.MQTT_BROKER
    topic = "ips/bench/ping"
    rtts = []
    ev = threading.Event()
    sent_ts = {}

    cb_api = getattr(mqtt, "CallbackAPIVersion", None)
    cid = f"IPS_Ping_{os.getpid()}"
    client = mqtt.Client(cb_api.VERSION2, client_id=cid) if cb_api else mqtt.Client(client_id=cid)
    connected = threading.Event()

    def on_connect(cli, userdata, flags, rc, properties=None):
        cli.subscribe(topic)
        connected.set()

    def on_message(cli, userdata, msg):
        t_rx = time.perf_counter()
        try:
            idx = int(msg.payload.decode("utf-8"))
        except Exception:
            return
        if idx in sent_ts:
            rtts.append((t_rx - sent_ts[idx]) * 1000.0)
            ev.set()

    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(broker, config.MQTT_PORT, 30)
        client.loop_start()
        if not connected.wait(timeout=2.5):
            return None
        time.sleep(0.1)
        for i in range(n_pings):
            ev.clear()
            sent_ts[i] = time.perf_counter()
            client.publish(topic, str(i))
            ev.wait(timeout=0.5)
        return rtts
    except Exception:
        return None
    finally:
        try:
            client.loop_stop()
            client.disconnect()
        except Exception:
            pass


def run_offline_benchmark(csv_path=DEFAULT_6Z_CSV):
    print("====================================================================================")
    print("  1) KHẢO SÁT ĐỘ TRỄ TẦNG THUẬT TOÁN TRÊN PC (OFFLINE BENCHMARK)")
    print("====================================================================================")
    if not os.path.exists(csv_path):
        print(f"[Lỗi] Không tìm thấy {csv_path}")
        return None

    t0 = time.perf_counter()
    localizer = Zone6MLLocalizer.from_csv(csv_path, walk_csv_path=None)
    train_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  Mô hình         : {localizer.display_name()}")
    print(f"  Thời gian train : {train_ms:.1f} ms (chỉ chạy 1 lần lúc khởi động)")

    df = pd.read_csv(csv_path)
    aids = list(config.ANCHOR_IDS)
    has_max = all(f"rssi_max_{a}" in df.columns for a in aids)

    # Tạo payload JSON y hệt Tag ESP32-S3 cho toàn bộ 900 mẫu để đo thực tế
    payloads = []
    for _, row in df.iterrows():
        rssi_d = {a: (None if pd.isna(row[f"rssi_{a}"]) else float(row[f"rssi_{a}"])) for a in aids}
        pkt = {"tag_id": "TAG_S3", "seq": int(row["seq"]) if pd.notna(row["seq"]) else 0, "rssi": rssi_d, "ts": 1000}
        if has_max:
            pkt["rssi_max"] = {a: (None if pd.isna(row[f"rssi_max_{a}"]) else float(row[f"rssi_max_{a}"])) for a in aids}
        payloads.append(json.dumps(pkt).encode("utf-8"))

    # Warm-up 10 khung để tránh chi phí lần đầu
    localizer.reset()
    for p in payloads[:10]:
        profile_single_step(localizer, p, dt_sec=localizer.dt_nominal)

    t_json, t_feat, t_rf, t_hmm, t_tot = [], [], [], [], []
    localizer.reset()
    for p in payloads:
        res = profile_single_step(localizer, p, dt_sec=localizer.dt_nominal)
        t_json.append(res["t_json_ms"])
        t_feat.append(res["t_feat_ms"])
        t_rf.append(res["t_rf_ms"])
        t_hmm.append(res["t_hmm_ms"])
        t_tot.append(res["t_total_ms"])

    print(f"\n  Phân rã thời gian xử lý PC trên {len(payloads)} gói JSON:")
    print(_stats_line("1. Parse JSON + Vector", t_json))
    print(_stats_line("2. Trích xuất 6F (EnvMax-6)", t_feat))
    print(_stats_line("3. RandomForest (150 cây)", t_rf))
    print(_stats_line("4. HMM 6×6 + Hysteresis", t_hmm))
    print("  " + "-" * 80)
    print(_stats_line("TỔNG THUẬT TOÁN PC (T_algo)", t_tot))
    pct_budget = 100.0 * float(np.mean(t_tot)) / float(config.SAMPLE_WINDOW_MS)
    print(f"  >> Chiếm {pct_budget:.2f}% ngân sách chu kỳ {config.SAMPLE_WINDOW_MS} ms/khung.")

    # 2) Đo độ trễ phản hồi chuyển Zone (Step-Response Latency)
    print("\n====================================================================================")
    print("  2) KHẢO SÁT ĐỘ TRỄ PHẢN HỒI CHUYỂN ZONE (CỬA SỔ W + HMM + HYSTERESIS)")
    print("====================================================================================")
    transitions = [(0, 1), (1, 3), (3, 4), (4, 5), (5, 4), (4, 3), (3, 2), (2, 0)]
    dt_s = localizer.dt_nominal
    lags_frames = []
    for za, zb in transitions:
        sub_a = df[df["zone_id"] == za].iloc[:15]
        sub_b = df[df["zone_id"] == zb].iloc[:20]
        localizer.reset()
        # Ổn định ở Zone A
        for _, row in sub_a.iterrows():
            r = {a: (None if pd.isna(row[f"rssi_{a}"]) else float(row[f"rssi_{a}"])) for a in aids}
            m = {a: (None if pd.isna(row[f"rssi_max_{a}"]) else float(row[f"rssi_max_{a}"])) for a in aids} if has_max else None
            localizer.predict_step({"rssi": r, "rssi_max": m}, dt_sec=dt_s)
        # Bước đột ngột sang Zone B -> đếm số khung tới khi chốt đúng Zb
        lag = None
        for idx_step, (_, row) in enumerate(sub_b.iterrows(), start=1):
            r = {a: (None if pd.isna(row[f"rssi_{a}"]) else float(row[f"rssi_{a}"])) for a in aids}
            m = {a: (None if pd.isna(row[f"rssi_max_{a}"]) else float(row[f"rssi_max_{a}"])) for a in aids} if has_max else None
            out = localizer.predict_step({"rssi": r, "rssi_max": m}, dt_sec=dt_s)
            if out["zone_id"] == zb and lag is None:
                lag = idx_step
                break
        if lag is not None:
            lags_frames.append(lag)
            print(f"  • Chuyển Z{za} -> Z{zb}: mất {lag:2d} khung (~{lag * dt_s:.2f} s)")
        else:
            print(f"  • Chuyển Z{za} -> Z{zb}: chưa hội tụ trong 20 khung")

    if lags_frames:
        arr_l = np.asarray(lags_frames, dtype=float)
        print(
            f"  >> Trung bình phản hồi chuyển Zone: {np.mean(arr_l):.1f} khung "
            f"(~{np.mean(arr_l) * dt_s:.2f} s) | Trung vị: {np.median(arr_l):.1f} khung "
            f"(~{np.median(arr_l) * dt_s:.2f} s) | Max: {np.max(arr_l):.0f} khung (~{np.max(arr_l) * dt_s:.2f} s)"
        )

    # 3) Đo độ trễ nội bộ Mosquitto Broker (nếu đang chạy)
    print("\n====================================================================================")
    print("  3) ĐỘ TRỄ NỘI BỘ MOSQUITTO BROKER (LOCAL LOOPBACK PING)")
    print("====================================================================================")
    ping_rtts = measure_local_broker_ping(n_pings=30)
    if ping_rtts:
        print(_stats_line("Mosquitto Loopback RTT", ping_rtts))
        print(f"  >> Trễ 1 chiều xử lý Broker ≈ {np.median(ping_rtts) / 2.0:.3f} ms (gần như bằng 0).")
    else:
        print("  [Bỏ qua] Không kết nối được Mosquitto Broker tại localhost:1883.")

    return localizer


def run_live_mqtt_benchmark(localizer: Zone6MLLocalizer, n_packets=60, serial_port=None, baud=115200):
    print("\n====================================================================================")
    print(f"  4) KHẢO SÁT ĐỘ TRỄ THỰC TẾ WI-FI / MQTT LIVE ({n_packets} GÓI TIN)")
    print("====================================================================================")
    broker = "127.0.0.1" if config.MQTT_BROKER == "localhost" else config.MQTT_BROKER

    serial_ts_by_seq = {}
    serial_lock = threading.Lock()
    stop_serial = threading.Event()
    serial_thread = None

    if serial_port:
        try:
            import serial as pyserial  # pyserial nếu có
            ser = pyserial.Serial(serial_port, baud, timeout=0.2)

            def _read_serial():
                while not stop_serial.is_set():
                    line = ser.readline()
                    t_ser = time.perf_counter()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line.decode("utf-8", errors="ignore").strip())
                        if "seq" in obj:
                            with serial_lock:
                                serial_ts_by_seq[int(obj["seq"])] = t_ser
                    except Exception:
                        pass
                ser.close()

            serial_thread = threading.Thread(target=_read_serial, daemon=True)
            serial_thread.start()
            print(f"  [Serial Sync] Đã mở {serial_port}@{baud} — sẽ đo ĐỘ TRỄ TUYỆT ĐỐI Wi-Fi+MQTT theo mã seq!")
        except ImportError:
            print("  [Cảnh báo] Chưa cài `pyserial` (`pip install pyserial`). Sẽ đo bằng phương pháp Relative Jitter qua MQTT.")
            serial_port = None
        except Exception as exc:
            print(f"  [Cảnh báo] Không mở được cổng {serial_port}: {exc}. Sẽ đo bằng Relative Jitter qua MQTT.")
            serial_port = None

    records = []
    done_ev = threading.Event()
    localizer.reset()

    cb_api = getattr(mqtt, "CallbackAPIVersion", None)
    cid = f"IPS_LatBench_{os.getpid()}"
    client = mqtt.Client(cb_api.VERSION2, client_id=cid) if cb_api else mqtt.Client(client_id=cid)

    def on_connect(cli, userdata, flags, rc, properties=None):
        cli.subscribe(config.MQTT_TAG_TOPIC)
        print(f"  [MQTT] Đã kết nối {broker}:{config.MQTT_PORT}, đang chờ {n_packets} gói trên `{config.MQTT_TAG_TOPIC}`...")

    def on_message(cli, userdata, msg):
        t_rx = time.perf_counter()
        if len(records) >= n_packets:
            return
        try:
            parsed = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        seq = parsed.get("seq")
        tag_ts = parsed.get("ts")
        dt_sec = (t_rx - records[-1]["t_rx"]) if records else None
        prof = profile_single_step(localizer, msg.payload, dt_sec=dt_sec)

        t_ser = None
        if seq is not None:
            with serial_lock:
                t_ser = serial_ts_by_seq.get(int(seq))

        records.append({
            "seq": int(seq) if seq is not None else None,
            "tag_ts_ms": float(tag_ts) if tag_ts is not None else None,
            "t_rx": t_rx,
            "t_ser": t_ser,
            "prof": prof,
        })
        cur = len(records)
        if cur % 10 == 0 or cur == n_packets:
            print(f"    Đã thu {cur:3d}/{n_packets} gói (seq={seq}, T_algo={prof['t_total_ms']:.2f} ms, Zone=Z{prof['zone_id']})", flush=True)
        if cur >= n_packets:
            done_ev.set()

    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(broker, config.MQTT_PORT, 30)
        client.loop_start()
        timeout_s = max(25.0, n_packets * (config.SAMPLE_WINDOW_MS / 1000.0) * 2.0)
        done_ev.wait(timeout=timeout_s)
    finally:
        stop_serial.set()
        if serial_thread is not None:
            serial_thread.join(timeout=1.0)
        client.loop_stop()
        client.disconnect()

    if len(records) < 3:
        print("  [Lỗi] Không nhận đủ gói tin từ Tag ESP32-S3. Kiểm tra nguồn Tag / Wi-Fi / Mosquitto!")
        return

    # Phân tích kết quả Live
    dt_pc_ms = [(records[i]["t_rx"] - records[i - 1]["t_rx"]) * 1000.0 for i in range(1, len(records))]
    dt_tag_ms = [
        (records[i]["tag_ts_ms"] - records[i - 1]["tag_ts_ms"])
        for i in range(1, len(records))
        if records[i]["tag_ts_ms"] is not None and records[i - 1]["tag_ts_ms"] is not None
    ]

    # One-Way Delay Jitter (không cần đồng bộ đồng hồ giữa ESP32 và PC)
    owd_rel = []
    if records[0]["tag_ts_ms"] is not None:
        t0_pc = records[0]["t_rx"]
        t0_tag = records[0]["tag_ts_ms"]
        raw_owd = [
            ((r["t_rx"] - t0_pc) * 1000.0) - (r["tag_ts_ms"] - t0_tag)
            for r in records
            if r["tag_ts_ms"] is not None
        ]
        if raw_owd:
            min_owd = min(raw_owd)
            owd_rel = [v - min_owd for v in raw_owd]

    # Độ trễ tuyệt đối (nếu cắm Serial cùng lúc)
    abs_wifi_ms = [
        (r["t_rx"] - r["t_ser"]) * 1000.0
        for r in records
        if r["t_ser"] is not None and (r["t_rx"] - r["t_ser"]) >= 0.0
    ]

    # Tỷ lệ mất gói theo seq
    seqs = [r["seq"] for r in records if r["seq"] is not None]
    lost_pkts = 0
    loss_pct = 0.0
    if len(seqs) >= 2 and seqs[-1] > seqs[0]:
        expected = (seqs[-1] - seqs[0]) + 1
        lost_pkts = max(0, expected - len(seqs))
        loss_pct = 100.0 * lost_pkts / float(expected)

    t_json = [r["prof"]["t_json_ms"] for r in records]
    t_feat = [r["prof"]["t_feat_ms"] for r in records]
    t_rf = [r["prof"]["t_rf_ms"] for r in records]
    t_hmm = [r["prof"]["t_hmm_ms"] for r in records]
    t_algo = [r["prof"]["t_total_ms"] for r in records]

    print(f"\n  KẾT QUẢ ĐO TRỰC TIẾP ({len(records)} gói | Mất gói MQTT: {lost_pkts} = {loss_pct:.1f}%):")
    print(_stats_line("Chu kỳ Tag (dt_tag)", dt_tag_ms))
    print(_stats_line("Nhịp nhận PC (dt_pc)", dt_pc_ms))
    print(_stats_line("Wi-Fi/MQTT Jitter (tương đối)", owd_rel))
    if abs_wifi_ms:
        print(_stats_line("Wi-Fi+MQTT TUYỆT ĐỐI (1 chiều)", abs_wifi_ms))
    print("  " + "-" * 80)
    print(_stats_line("PC: Parse JSON", t_json))
    print(_stats_line("PC: Trích xuất 6F (EnvMax-6)", t_feat))
    print(_stats_line("PC: RandomForest (150 cây)", t_rf))
    print(_stats_line("PC: HMM 6×6 + Hysteresis", t_hmm))
    print(_stats_line("PC: TỔNG THUẬT TOÁN (T_algo)", t_algo))

    print("\n  TỔNG HỢP ĐÓNG GÓP ĐỘ TRỄ CẢM NHẬN (END-TO-END):")
    print(f"    1. Chu kỳ gom mẫu trên chip Tag : {config.SAMPLE_WINDOW_MS:.1f} ms (cố định để phủ 3 kênh BLE)")
    if abs_wifi_ms:
        print(f"    2. Truyền Wi-Fi + MQTT Broker   : mean={np.mean(abs_wifi_ms):.1f} ms (p95={np.percentile(abs_wifi_ms, 95):.1f} ms, max={np.max(abs_wifi_ms):.1f} ms)")
    elif owd_rel:
        print(f"    2. Biến thiên trễ Wi-Fi/MQTT    : +mean={np.mean(owd_rel):.1f} ms (p95=+{np.percentile(owd_rel, 95):.1f} ms, max=+{np.max(owd_rel):.1f} ms so với gói nhanh nhất)")
    print(f"    3. Xử lý thuật toán trên PC     : mean={np.mean(t_algo):.2f} ms (p95={np.percentile(t_algo, 95):.2f} ms)")
    print(f"    4. Hội tụ cửa sổ W={localizer.window} + HMM 6×6 : ~1.2 – 2.0 giây khi bước sang Zone mới")


def main():
    parser = argparse.ArgumentParser(description="Khảo sát độ trễ từng thành phần BLE IPS 6 Zone")
    parser.add_argument("--offline", action="store_true", help="Chạy benchmark ngoại tuyến (Thuật toán + Step-Response + Broker Ping)")
    parser.add_argument("--live", action="store_true", help="Đo trực tuyến qua MQTT từ Tag ESP32-S3")
    parser.add_argument("--packets", type=int, default=60, help="Số gói thu khi chạy --live (mặc định 60 gói ~ 24s)")
    parser.add_argument("--serial", type=str, default=None, help="Cổng COM cắm Tag (vd COM3) để đo độ trễ tuyệt đối Wi-Fi+MQTT")
    parser.add_argument("--csv", type=str, default=DEFAULT_6Z_CSV, help="Đường dẫn file CSV 6 Zone")
    args = parser.parse_args()

    if not args.offline and not args.live:
        args.offline = True

    localizer = None
    if args.offline:
        localizer = run_offline_benchmark(args.csv)
    if args.live:
        if localizer is None:
            localizer = Zone6MLLocalizer.from_csv(args.csv, walk_csv_path=None)
        run_live_mqtt_benchmark(localizer, n_packets=args.packets, serial_port=args.serial)


if __name__ == "__main__":
    main()

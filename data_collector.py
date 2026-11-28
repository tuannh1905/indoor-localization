"""
CÔNG CỤ THU THẬP DỮ LIỆU THỰC ĐỊA & ĐO PHƯƠNG SAI NHIỄU THỰC TẾ (OFFLINE SURVEY TOOL)
Nhận gói vector [A1, A2, A3] từ Tag ESP32-S3 (topic ips/tag/rssi) hoặc từng Anchor lẻ (ips/anchors/+).
Hỗ trợ 3 chế độ:
  1. Đo phương sai nhiễu tĩnh (Noise Calibration): Lưu vào data/noise_calibration.csv.
  2. Thu dữ liệu Fingerprinting cho 12 Zones: Lưu vào data/fingerprint_dataset.csv.
  3. Thu mẫu theo tọa độ (x, y) tự do: Lưu vào data/fingerprint_dataset.csv.
"""

import csv
import json
import math
import os
import threading
import time
import paho.mqtt.client as mqtt

import config

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
NOISE_CSV_PATH = os.path.join(DATA_DIR, "noise_calibration.csv")
FINGERPRINT_CSV_PATH = os.path.join(DATA_DIR, "fingerprint_dataset.csv")


def compute_stats(values):
    """Tính toán bộ chỉ số thống kê (count, mean, std, variance, min, max, jitter)."""
    n = len(values)
    if n == 0:
        return None
    mean_v = sum(values) / n
    min_v = min(values)
    max_v = max(values)
    jitter = max_v - min_v
    var_v = sum((v - mean_v) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return {
        "count": n,
        "mean": mean_v,
        "std": math.sqrt(var_v),
        "variance": var_v,
        "min": min_v,
        "max": max_v,
        "jitter": jitter,
    }


def print_anchor_stats_table(samples_by_anchor, title="THỐNG KÊ NHIỄU THỰC TẾ"):
    """In bảng thống kê Mean, StdDev và Variance R cho từng Anchor."""
    print(f"\n--- {title} ---")
    print(f"{'Anchor':<8} | {'Mẫu':>5} | {'Mean (dBm)':>10} | {'Std σ':>8} | {'Var R=σ²':>10} | {'Min':>6} | {'Max':>6} | {'Jitter':>7}")
    print("-" * 80)
    for aid in config.ANCHOR_IDS:
        vals = samples_by_anchor.get(aid, [])
        st = compute_stats(vals)
        if st is None:
            print(f"{aid:<8} | {0:>5} | {'N/A':>10} | {'N/A':>8} | {'N/A':>10} | {'N/A':>6} | {'N/A':>6} | {'N/A':>7}")
        else:
            print(
                f"{aid:<8} | {st['count']:>5d} | {st['mean']:>10.2f} | "
                f"{st['std']:>8.2f} | {st['variance']:>10.2f} | "
                f"{st['min']:>6.1f} | {st['max']:>6.1f} | {st['jitter']:>7.1f}"
            )
    print("-" * 80)


class DataCollector:
    def __init__(self, broker=config.MQTT_BROKER, port=config.MQTT_PORT):
        self.broker = broker
        self.port = port
        self.lock = threading.Lock()

        self.mode = None
        self.is_capturing = False

        self.noise_label = ""
        self.noise_target = 200
        self.noise_samples = {aid: [] for aid in config.ANCHOR_IDS}

        self.current_zone = None
        self.current_x = 0.0
        self.current_y = 0.0
        self.fp_target = 100
        self.fp_collected = 0
        self.fp_zone_samples = {aid: [] for aid in config.ANCHOR_IDS}
        self.latest_rssi = {aid: None for aid in config.ANCHOR_IDS}
        self.latest_ts = {aid: 0.0 for aid in config.ANCHOR_IDS}

        os.makedirs(DATA_DIR, exist_ok=True)
        self._init_csv_files()

    def _init_csv_files(self):
        if not os.path.exists(NOISE_CSV_PATH):
            with open(NOISE_CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["anchor_id", "rssi", "rssi_min", "rssi_max", "count", "label", "timestamp"])

        if not os.path.exists(FINGERPRINT_CSV_PATH):
            with open(FINGERPRINT_CSV_PATH, mode="w", newline="", encoding="utf-8") as f:
                header = [f"rssi_{aid}" for aid in config.ANCHOR_IDS] + ["x", "y", "zone_id", "timestamp"]
                csv.writer(f).writerow(header)

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            print(f"[MQTT] Đã kết nối thành công tới Broker {self.broker}:{self.port}")
            client.subscribe(config.MQTT_TAG_TOPIC)
            client.subscribe(f"{config.MQTT_TOPIC_PREFIX}/+")
            print(f"[MQTT] Đang lắng nghe: {config.MQTT_TAG_TOPIC} và {config.MQTT_TOPIC_PREFIX}/+")
        else:
            print(f"[MQTT] Lỗi kết nối, mã lỗi: {reason_code}")

    def _handle_anchor_value(self, aid, rssi_val, rssi_min, rssi_max, pkt_count, now):
        if self.mode == "noise":
            if len(self.noise_samples[aid]) < self.noise_target:
                self.noise_samples[aid].append(rssi_val)
                self._append_noise_row(aid, rssi_val, rssi_min, rssi_max, pkt_count, self.noise_label, now)
                counts_str = " | ".join(
                    f"{a}: {len(self.noise_samples[a])}/{self.noise_target}"
                    for a in config.ANCHOR_IDS
                )
                print(f"\r  [Đang thu] {counts_str}", end="", flush=True)

        elif self.mode == "fingerprint" and self.current_zone is not None:
            if self.fp_collected >= self.fp_target:
                return
            self.latest_rssi[aid] = rssi_val
            self.latest_ts[aid] = now

    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            now = time.time()

            with self.lock:
                if not self.is_capturing:
                    return

                # Format 1: Gói tổng hợp từ Tag thu (ips/tag/rssi)
                if isinstance(payload.get("rssi"), dict):
                    rssi_dict = payload["rssi"]
                    counts_dict = payload.get("counts", {})
                    for aid in config.ANCHOR_IDS:
                        val = rssi_dict.get(aid)
                        if val is not None:
                            fval = float(val)
                            cnt = int(counts_dict.get(aid, 1))
                            self._handle_anchor_value(aid, fval, fval, fval, cnt, now)

                    if (
                        self.mode == "fingerprint"
                        and self.current_zone is not None
                        and self.fp_collected < self.fp_target
                        and all(self.latest_rssi[a] is not None for a in config.ANCHOR_IDS)
                    ):
                        max_diff = max(self.latest_ts.values()) - min(self.latest_ts.values())
                        if max_diff < 0.35:
                            self._save_fingerprint_row(now)
                    return

                # Format 2: Gói từng Anchor đơn lẻ (ips/anchors/A1)
                aid = payload.get("anchor_id")
                rssi = payload.get("rssi")
                if aid not in config.ANCHOR_IDS or rssi is None:
                    return

                rssi_val = float(rssi)
                rssi_min = payload.get("rssi_min", rssi_val)
                rssi_max = payload.get("rssi_max", rssi_val)
                pkt_count = int(payload.get("count", 1))
                self._handle_anchor_value(aid, rssi_val, rssi_min, rssi_max, pkt_count, now)

                if (
                    self.mode == "fingerprint"
                    and self.current_zone is not None
                    and self.fp_collected < self.fp_target
                    and all(self.latest_rssi[a] is not None for a in config.ANCHOR_IDS)
                ):
                    max_diff = max(self.latest_ts.values()) - min(self.latest_ts.values())
                    if max_diff < 0.35:
                        self._save_fingerprint_row(now)
        except Exception:
            pass

    def _append_noise_row(self, aid, rssi, rssi_min, rssi_max, count, label, ts):
        with open(NOISE_CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([aid, rssi, rssi_min, rssi_max, count, label, round(ts, 3)])

    def _save_fingerprint_row(self, ts):
        row = (
            [self.latest_rssi[aid] for aid in config.ANCHOR_IDS]
            + [round(self.current_x, 3), round(self.current_y, 3), self.current_zone, round(ts, 3)]
        )
        with open(FINGERPRINT_CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

        for aid in config.ANCHOR_IDS:
            self.fp_zone_samples[aid].append(self.latest_rssi[aid])
            self.latest_rssi[aid] = None

        self.fp_collected += 1
        vals_str = [round(row[i], 1) for i in range(len(config.ANCHOR_IDS))]
        print(
            f"\r  -> ({self.current_x:.2f}m, {self.current_y:.2f}m) [Z={self.current_zone}]: "
            f"{self.fp_collected:3d}/{self.fp_target} mẫu | RSSI: {vals_str}",
            end="",
            flush=True,
        )

    def _collect_coordinate_batch(self, x, y, zone_id, target_n, title):
        with self.lock:
            self.current_x = float(x)
            self.current_y = float(y)
            self.current_zone = int(zone_id)
            self.fp_target = int(target_n)
            self.fp_collected = 0
            self.fp_zone_samples = {aid: [] for aid in config.ANCHOR_IDS}
            self.latest_rssi = {aid: None for aid in config.ANCHOR_IDS}
            self.latest_ts = {aid: 0.0 for aid in config.ANCHOR_IDS}
            self.is_capturing = True

        try:
            while True:
                time.sleep(0.05)
                with self.lock:
                    if self.fp_collected >= self.fp_target:
                        break
        except KeyboardInterrupt:
            print(f"\n[Dừng sớm] Thu được {self.fp_collected} mẫu.")
        finally:
            with self.lock:
                self.is_capturing = False
                self.current_zone = None
                snapshot = {aid: list(vals) for aid, vals in self.fp_zone_samples.items()}

        print(f"\n[XONG] {title}")
        print_anchor_stats_table(snapshot, title=f"THỐNG KÊ {title}")

    def run_noise_calibration(self):
        self.mode = "noise"
        print("\n=======================================================")
        print("   CHẾ ĐỘ 1: ĐO PHƯƠNG SAI NHIỄU TĨNH (CALIBRATE R)   ")
        print("=======================================================")
        print(f"File lưu dữ liệu: {NOISE_CSV_PATH}")

        while True:
            label = input("\nNhập nhãn vị trí đo (vd: 1m_A1, center, hoặc 'q' để thoát): ").strip()
            if label.lower() == "q":
                break
            if not label:
                label = f"pos_{int(time.time())}"

            raw_n = input("Số mẫu mục tiêu cho mỗi Anchor [mặc định 200]: ").strip()
            target = int(raw_n) if raw_n.isdigit() and int(raw_n) > 0 else 200

            with self.lock:
                self.noise_label = label
                self.noise_target = target
                self.noise_samples = {aid: [] for aid in config.ANCHOR_IDS}
                self.is_capturing = True

            print(f"[Bắt đầu] Đặt Tag cố định tại '{label}', đang thu {target} mẫu/Anchor...")
            print("(Nhấn Ctrl+C nếu muốn dừng sớm phiên đo này)")
            try:
                while True:
                    time.sleep(0.1)
                    with self.lock:
                        done = all(len(self.noise_samples[a]) >= target for a in config.ANCHOR_IDS)
                    if done:
                        break
            except KeyboardInterrupt:
                print("\n[Dừng sớm] Đã kết thúc phiên thu theo yêu cầu.")
            finally:
                with self.lock:
                    self.is_capturing = False
                    snapshot = {aid: list(vals) for aid, vals in self.noise_samples.items()}

            print()
            print_anchor_stats_table(snapshot, title=f"KẾT QUẢ ĐO NHIỄU TẠI '{label}'")

    def run_fingerprint_survey(self):
        self.mode = "fingerprint"
        print("\n=======================================================")
        print("   CHẾ ĐỘ 2: THU MẪU FINGERPRINTING (12 ZONES)         ")
        print("=======================================================")
        print(f"Tổng số Zone: {config.NUM_ZONES} (Zone 0 -> Zone {config.NUM_ZONES - 1})")
        print(f"File lưu dữ liệu: {FINGERPRINT_CSV_PATH}")

        raw_n = input("Số mẫu mỗi Zone [mặc định 100]: ").strip()
        target_n = int(raw_n) if raw_n.isdigit() and int(raw_n) > 0 else 100

        raw_sel = input("Chọn danh sách Zone cần thu (Enter/'all'=0..11, vd '9,10,11' hoặc '4-8'): ").strip().lower()
        if not raw_sel or raw_sel == "all":
            zone_ids = list(range(config.NUM_ZONES))
        else:
            zone_ids = []
            for part in raw_sel.replace(" ", ",").split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    try:
                        a, b = [int(x) for x in part.split("-", 1)]
                        for z in range(min(a, b), max(a, b) + 1):
                            if 0 <= z < config.NUM_ZONES and z not in zone_ids:
                                zone_ids.append(z)
                    except ValueError:
                        pass
                elif part.isdigit():
                    z = int(part)
                    if 0 <= z < config.NUM_ZONES and z not in zone_ids:
                        zone_ids.append(z)
            if not zone_ids:
                zone_ids = list(range(config.NUM_ZONES))

        for z_id in zone_ids:
            zc = config.ZONE_CENTERS[z_id]
            zinfo = config.ZONE_RECTS.get(z_id, {})
            zname = zinfo.get("name", f"Zone {z_id}")
            zguide = zinfo.get("guide", "")
            print(f"\n---> CHUẨN BỊ ZONE {z_id}: {zname}")
            print(f"     Tâm: x={zc[0]:.2f}m ({int(round(zc[0]*100))}cm), y={zc[1]:.2f}m ({int(round(zc[1]*100))}cm)")
            if zguide:
                print(f"     Đo thước: {zguide}")
            cmd = input("Đứng vào tâm Zone, nhấn [ENTER] để thu (hoặc gõ 'skip'/'q'): ").strip().lower()
            if cmd == "q":
                break
            if cmd == "skip":
                print(f"[Bỏ qua] Zone {z_id}")
                continue

            self._collect_coordinate_batch(zc[0], zc[1], z_id, target_n, f"ZONE {z_id} ({zc[0]}, {zc[1]})")

        print("\n=======================================================")
        print(f"HOÀN TẤT PHIÊN THU THẬP ZONES -> {FINGERPRINT_CSV_PATH}")
        print("=======================================================")

    def run_free_coordinate_survey(self):
        self.mode = "fingerprint"
        print("\n=======================================================")
        print("   CHẾ ĐỘ 3: THU MẪU THEO TỌA ĐỘ (x, y) TỰ DO          ")
        print("=======================================================")
        print(f"Phạm vi phòng: x in [0, {config.ROOM_WIDTH}] m, y in [0, {config.ROOM_LENGTH}] m")
        print(f"File lưu dữ liệu: {FINGERPRINT_CSV_PATH}")

        raw_n = input("Số mẫu mỗi điểm [mặc định 100]: ").strip()
        target_n = int(raw_n) if raw_n.isdigit() and int(raw_n) > 0 else 100

        while True:
            raw_xy = input("\nNhập tọa độ 'x y' (mét, vd '2.5 3.0', hoặc 'q' để thoát): ").strip()
            if raw_xy.lower() == "q":
                break
            parts = raw_xy.replace(",", " ").split()
            if len(parts) != 2:
                print("[Lỗi] Vui lòng nhập đúng 2 số x và y cách nhau bởi dấu cách.")
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
            except ValueError:
                print("[Lỗi] Giá trị x, y phải là số thực.")
                continue

            if not (0.0 <= x <= config.ROOM_WIDTH and 0.0 <= y <= config.ROOM_LENGTH):
                print(f"[Cảnh báo] Tọa độ ({x}, {y}) nằm ngoài phòng {config.ROOM_WIDTH}x{config.ROOM_LENGTH}m.")
                confirm = input("Vẫn tiếp tục thu? (y/n): ").strip().lower()
                if confirm != "y":
                    continue

            input(f"Đứng tại ({x:.2f}m, {y:.2f}m), nhấn [ENTER] để bắt đầu thu {target_n} mẫu...")
            self._collect_coordinate_batch(x, y, -1, target_n, f"ĐIỂM ({x:.2f}, {y:.2f})")

        print(f"\nDữ liệu đã được lưu tại: {FINGERPRINT_CSV_PATH}")

    def start(self):
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="IPS_Data_Collector")
        client.on_connect = self.on_connect
        client.on_message = self.on_message

        broker = "127.0.0.1" if self.broker == "localhost" else self.broker
        print(f"[Collector] Đang kết nối tới MQTT Broker {broker}:{self.port}...")
        try:
            client.connect(broker, self.port, 60)
            client.loop_start()
        except Exception as e:
            print(f"[LỖI] Không thể kết nối MQTT: {e}")
            print("Gợi ý: Đảm bảo Mosquitto MQTT Broker đang chạy trên máy tính.")
            return

        time.sleep(0.5)
        try:
            print("\nChọn chế độ thu thập dữ liệu:")
            print("  [1] Đo phương sai nhiễu tĩnh (Calibrate R = sigma^2 & RSSI_AT_1M)")
            print("  [2] Thu mẫu Fingerprinting cho 12 Zones (tự động ghi tâm x, y)")
            print("  [3] Thu mẫu theo tọa độ (x, y) tự do (cho hồi quy trực tiếp)")
            choice = input("Nhập lựa chọn (1, 2 hoặc 3): ").strip()

            if choice == "1":
                self.run_noise_calibration()
            elif choice == "2":
                self.run_fingerprint_survey()
            elif choice == "3":
                self.run_free_coordinate_survey()
            else:
                print("[Thông báo] Lựa chọn không hợp lệ, kết thúc.")
        finally:
            client.loop_stop()
            client.disconnect()


if __name__ == "__main__":
    collector = DataCollector()
    collector.start()

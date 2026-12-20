"""
SERVER GIÁM SÁT MQTT & THỐNG KÊ NHIỄU THỰC TẾ (CENTRAL IPS MQTT MONITOR)
Lắng nghe mảng [A1, A2, A3] từ Tag ESP32-S3 (ips/tag/rssi) hoặc từng Anchor lẻ (ips/anchors/+).
Gom cửa sổ theo `config.SAMPLE_WINDOW_MS` (400ms = 2.5Hz) -> Theo dõi ONLINE/OFFLINE và tính Mean, Std, Variance R.
"""

from collections import deque
import json
import math
import threading
import time
import paho.mqtt.client as mqtt

import config


def calc_window_stats(values):
    """Tính Mean, StdDev và Variance mẫu từ danh sách RSSI."""
    n = len(values)
    if n == 0:
        return None
    mean_v = sum(values) / n
    var_v = sum((v - mean_v) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    return mean_v, math.sqrt(var_v), var_v


class CentralIPSServer:
    def __init__(self, broker=config.MQTT_BROKER, port=config.MQTT_PORT):
        self.broker = broker
        self.port = port

        self.buffer_lock = threading.Lock()
        self.raw_rssi_buffer = {aid: None for aid in config.ANCHOR_IDS}
        self.last_seen = {aid: 0.0 for aid in config.ANCHOR_IDS}
        self.rssi_windows = {aid: deque(maxlen=config.STATS_WINDOW_SIZE) for aid in config.ANCHOR_IDS}
        self.is_running = False

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            print(f"[MQTT Server] Kết nối thành công tới Broker: {self.broker}:{self.port}")
            client.subscribe(config.MQTT_TAG_TOPIC)
            client.subscribe(f"{config.MQTT_TOPIC_PREFIX}/+")
            print(f"[MQTT Server] Đang lắng nghe: {config.MQTT_TAG_TOPIC} và {config.MQTT_TOPIC_PREFIX}/+")
        else:
            print(f"[MQTT Server] Kết nối thất bại, mã lỗi: {reason_code}")

    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            now = time.time()

            # Format 1: Gói tổng hợp từ Tag thu (ips/tag/rssi)
            if isinstance(payload.get("rssi"), dict):
                rssi_dict = payload["rssi"]
                with self.buffer_lock:
                    for aid in config.ANCHOR_IDS:
                        val = rssi_dict.get(aid)
                        if val is not None:
                            fval = float(val)
                            self.raw_rssi_buffer[aid] = fval
                            self.last_seen[aid] = now
                            self.rssi_windows[aid].append(fval)
                return

            # Format 2: Gói từng Anchor đơn lẻ
            aid = payload.get("anchor_id")
            rssi = payload.get("rssi")
            if aid in self.raw_rssi_buffer and rssi is not None:
                val = float(rssi)
                with self.buffer_lock:
                    self.raw_rssi_buffer[aid] = val
                    self.last_seen[aid] = now
                    self.rssi_windows[aid].append(val)
        except Exception:
            pass

    def processing_loop(self):
        """
        Vòng lặp giám sát định kỳ 200ms (5 Hz):
        - Đọc và xóa buffer (chống lặp dữ liệu cũ khi mất gói).
        - In RSSI mới nhất, trạng thái ONLINE/OFFLINE, Mean, Std, Variance R.
        """
        print(f"[Monitor] Vòng lặp giám sát RSSI & Phương sai đang chạy (Chu kỳ {config.SAMPLE_WINDOW_MS}ms)...")
        interval = config.SAMPLE_WINDOW_MS / 1000.0

        while self.is_running:
            t_start = time.time()

            with self.buffer_lock:
                current_frame = self.raw_rssi_buffer.copy()
                for aid in config.ANCHOR_IDS:
                    self.raw_rssi_buffer[aid] = None
                last_seen_copy = self.last_seen.copy()
                windows_copy = {aid: list(self.rssi_windows[aid]) for aid in config.ANCHOR_IDS}

            parts = []
            for aid in config.ANCHOR_IDS:
                online = (t_start - last_seen_copy[aid]) < config.ANCHOR_TIMEOUT_SEC
                status = "ON" if online else "OFF"
                cur_val = current_frame[aid]
                cur_str = f"{cur_val:5.1f}" if cur_val is not None else "  ---"

                stats = calc_window_stats(windows_copy[aid])
                if stats is not None:
                    mean_v, std_v, var_v = stats
                    parts.append(
                        f"{aid}[{status}]: {cur_str} dBm (μ={mean_v:5.1f}, σ={std_v:4.2f}, R={var_v:5.2f})"
                    )
                else:
                    parts.append(f"{aid}[{status}]: {cur_str} dBm (chờ mẫu)")

            print("[RSSI Monitor] " + " | ".join(parts))

            elapsed = time.time() - t_start
            sleep_time = max(0.01, interval - elapsed)
            time.sleep(sleep_time)

    def start(self):
        self.is_running = True

        proc_thread = threading.Thread(target=self.processing_loop, daemon=True)
        proc_thread.start()

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=config.MQTT_CLIENT_ID)
        client.on_connect = self.on_connect
        client.on_message = self.on_message

        print(f"\n[IPS Server] Đang kết nối tới MQTT Broker {self.broker}:{self.port}...")
        try:
            client.connect(self.broker, self.port, 60)
            client.loop_forever()
        except KeyboardInterrupt:
            print("\n[IPS Server] Dừng server.")
        except Exception as e:
            print(f"[IPS Server] Không kết nối được MQTT Broker: {e}")
            print("Gợi ý: Đảm bảo Mosquitto MQTT Broker đang chạy trên máy tính.")
        finally:
            self.is_running = False


if __name__ == "__main__":
    server = CentralIPSServer()
    server.start()

"""
CÔNG CỤ ĐO ĐỘ TRỄ TRUYỀN DỮ LIỆU MQTT (TAG ESP32-S3 <-> PYTHON SERVER)
Cơ chế đo Ping-Pong RTT:
  1. Nhận gói JSON trên topic config.MQTT_TAG_TOPIC (ips/tag/rssi) chứa 'seq' và 'ts'.
  2. Phản hồi ngay {"seq": seq, "ts": ts} về config.MQTT_ACK_TOPIC (ips/tag/ack).
  3. Ghi nhận last_rtt_ms từ Tag -> tính độ trễ 1 chiều (RTT / 2), Jitter chu kỳ đến PC,
     tỷ lệ rớt gói qua bước nhảy seq, và lưu CSV + biểu đồ reports/mqtt_latency.png.
"""

import argparse
import csv
import json
import os
import sys
import threading
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paho.mqtt.client as mqtt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = os.path.join(ROOT_DIR, "data", "mqtt_latency.csv")
REPORT_PNG = os.path.join(ROOT_DIR, "reports", "mqtt_latency.png")


class MQTTLatencyBench:
    def __init__(self, broker, port, target_samples, csv_path):
        self.broker = broker
        self.port = port
        self.target_samples = target_samples
        self.csv_path = csv_path

        self.lock = threading.Lock()
        self.records = []
        self.prev_rx_time = None
        self.done_event = threading.Event()

        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        os.makedirs(os.path.dirname(REPORT_PNG), exist_ok=True)

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            print(f"[Latency Bench] Đã kết nối MQTT Broker {self.broker}:{self.port}")
            client.subscribe(config.MQTT_TAG_TOPIC, qos=0)
            print(f"[Latency Bench] Lắng nghe {config.MQTT_TAG_TOPIC} & echo ACK về {config.MQTT_ACK_TOPIC}")
            print(f"[Latency Bench] Đang chờ thu {self.target_samples} gói tin từ Tag ESP32-S3...")
        else:
            print(f"[Latency Bench] Lỗi kết nối MQTT: {reason_code}")

    def on_message(self, client, userdata, msg):
        rx_now = time.perf_counter()
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return

        seq = payload.get("seq")
        ts = payload.get("ts")
        if seq is not None and ts is not None:
            ack_payload = json.dumps({"seq": seq, "ts": ts})
            client.publish(config.MQTT_ACK_TOPIC, ack_payload, qos=0)

        with self.lock:
            if self.done_event.is_set():
                return

            inter_ms = (rx_now - self.prev_rx_time) * 1000.0 if self.prev_rx_time is not None else None
            self.prev_rx_time = rx_now

            rtt_ms = payload.get("last_rtt_ms", -1)
            one_way_ms = (rtt_ms / 2.0) if (rtt_ms is not None and rtt_ms >= 0) else None
            counts = payload.get("counts", {})

            row = {
                "rx_wall_ts": round(time.time(), 4),
                "seq": int(seq) if seq is not None else -1,
                "tag_ts": int(ts) if ts is not None else -1,
                "inter_arrival_ms": round(inter_ms, 2) if inter_ms is not None else "",
                "rtt_ms": int(rtt_ms) if (rtt_ms is not None and rtt_ms >= 0) else "",
                "one_way_ms": round(one_way_ms, 2) if one_way_ms is not None else "",
                "last_rtt_seq": payload.get("last_rtt_seq", ""),
            }
            for aid in config.ANCHOR_IDS:
                row[f"count_{aid}"] = counts.get(aid, 0)

            self.records.append(row)
            n = len(self.records)
            rtt_str = f"{one_way_ms:5.1f}ms" if one_way_ms is not None else "  --- "
            int_str = f"{inter_ms:5.1f}ms" if inter_ms is not None else "  --- "
            print(
                f"\r  [Gói {n:3d}/{self.target_samples}] seq={row['seq']} | 1-way≈{rtt_str} | Δt={int_str} | counts={counts}",
                end="",
                flush=True,
            )
            if n >= self.target_samples:
                self.done_event.set()

    def save_and_report(self):
        if not self.records:
            print("\n[Thông báo] Chưa nhận được gói nào.")
            return

        fieldnames = list(self.records[0].keys())
        with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.records)
        print(f"\n\n[CSV] Đã lưu {len(self.records)} bản ghi tại: {self.csv_path}")

        rtts = np.array([r["rtt_ms"] for r in self.records if r["rtt_ms"] != ""], dtype=float)
        one_ways = rtts / 2.0
        inters = np.array([r["inter_arrival_ms"] for r in self.records if r["inter_arrival_ms"] != ""], dtype=float)
        seqs = [r["seq"] for r in self.records if r["seq"] >= 0]

        loss_pct = 0.0
        lost_cnt = 0
        expected_cnt = len(seqs)
        if len(seqs) >= 2:
            expected_cnt = max(1, max(seqs) - min(seqs) + 1)
            unique_cnt = len(set(seqs))
            lost_cnt = max(0, expected_cnt - unique_cnt)
            loss_pct = 100.0 * lost_cnt / expected_cnt

        print("\n======================================================================")
        print("           BÁO CÁO ĐỘ TRỄ TRUYỀN DỮ LIỆU MQTT (TAG -> SERVER)         ")
        print("======================================================================")
        if len(one_ways) > 0:
            print(
                f"  Độ trễ 2 chiều (RTT)     : Mean={np.mean(rtts):5.2f} ms | "
                f"Median={np.median(rtts):5.2f} ms | P95={np.percentile(rtts, 95):5.2f} ms | Max={np.max(rtts):5.2f} ms"
            )
            print(
                f"  Độ trễ 1 chiều (≈RTT/2)  : Mean={np.mean(one_ways):5.2f} ms | "
                f"Median={np.median(one_ways):5.2f} ms | P95={np.percentile(one_ways, 95):5.2f} ms | Max={np.max(one_ways):5.2f} ms"
            )
            e2e_est = config.SAMPLE_WINDOW_MS + float(np.mean(one_ways)) + 23.0 + 16.0
            print(
                f"  Ước lượng tổng End-to-End: ~{e2e_est:5.1f} ms "
                f"(Window {config.SAMPLE_WINDOW_MS}ms + MQTT {np.mean(one_ways):.1f}ms + ML ~23ms + GUI ~16ms) -> "
                f"{'ĐẠT KPI (<500ms)' if e2e_est < 500 else 'CẦN TỐI ƯU'}"
            )
        else:
            print("  [Cảnh báo] Chưa thu được mẫu RTT (Kiểm tra Tag đã subscribe ips/tag/ack chưa).")

        if len(inters) > 0:
            jitter = float(np.std(inters, ddof=1)) if len(inters) > 1 else 0.0
            print(
                f"  Chu kỳ gói đến PC (Δt)   : Mean={np.mean(inters):5.2f} ms | "
                f"Jitter(σ)={jitter:5.2f} ms | P95={np.percentile(inters, 95):5.2f} ms"
            )

        print(f"  Tỷ lệ rớt gói MQTT (seq) : {lost_cnt}/{expected_cnt} gói ({loss_pct:.2f}%)")
        for aid in config.ANCHOR_IDS:
            cnts = [r[f"count_{aid}"] for r in self.records]
            zero_pct = 100.0 * sum(1 for c in cnts if c == 0) / len(cnts)
            print(f"  Kênh BLE {aid}             : TB {np.mean(cnts):.2f} gói/200ms | Trống (null): {zero_pct:.1f}%")
        print("======================================================================")

        # Xuất biểu đồ
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        if len(one_ways) > 0:
            axes[0].plot(one_ways, color="#3182ce", linewidth=1.5, label="One-way ≈ RTT/2")
            axes[0].axhline(float(np.mean(one_ways)), color="#e53e3e", linestyle="--", label=f"Mean={np.mean(one_ways):.1f}ms")
            axes[0].legend(fontsize=8)
        axes[0].set_title("Độ trễ 1 chiều MQTT (Tag -> PC)")
        axes[0].set_xlabel("Chỉ số mẫu RTT")
        axes[0].set_ylabel("Độ trễ (ms)")
        axes[0].grid(alpha=0.3)

        if len(inters) > 0:
            axes[1].hist(inters, bins=25, color="#38a169", alpha=0.8, edgecolor="#1a202c")
            axes[1].axvline(config.SAMPLE_WINDOW_MS, color="#e53e3e", linestyle="--", label=f"Chu kỳ chuẩn ({config.SAMPLE_WINDOW_MS}ms)")
            axes[1].legend(fontsize=8)
        axes[1].set_title("Phân bố chu kỳ gói tin đến PC (Δt)")
        axes[1].set_xlabel("Khoảng cách giữa 2 gói (ms)")
        axes[1].set_ylabel("Số gói")
        axes[1].grid(alpha=0.3)

        fig.suptitle("Kiểm thử Độ trễ Truyền dẫn WiFi/MQTT (ESP32-S3 -> Server)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(REPORT_PNG, dpi=140)
        plt.close(fig)
        print(f"[Biểu đồ] Đã lưu: {REPORT_PNG}")

    def run(self):
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="IPS_Latency_Bench")
        client.on_connect = self.on_connect
        client.on_message = self.on_message

        try:
            client.connect(self.broker, self.port, 60)
            client.loop_start()
        except Exception as e:
            print(f"[LỖI] Không thể kết nối MQTT Broker {self.broker}:{self.port}: {e}")
            return

        try:
            while not self.done_event.is_set():
                self.done_event.wait(0.2)
        except KeyboardInterrupt:
            print("\n[Dừng sớm] Đang tổng hợp số liệu đã thu...")
            self.done_event.set()
        finally:
            client.loop_stop()
            client.disconnect()
            self.save_and_report()


def main():
    parser = argparse.ArgumentParser(description="Đo độ trễ RTT, Jitter và Packet Loss của đường truyền MQTT")
    parser.add_argument("--samples", type=int, default=200, help="Số gói tin cần thu để thống kê (mặc định 200)")
    parser.add_argument("--broker", default=config.MQTT_BROKER, help="Địa chỉ MQTT Broker")
    parser.add_argument("--port", type=int, default=config.MQTT_PORT, help="Cổng MQTT Broker")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Đường dẫn lưu CSV kết quả")
    args = parser.parse_args()

    bench = MQTTLatencyBench(args.broker, args.port, args.samples, args.csv)
    bench.run()


if __name__ == "__main__":
    main()

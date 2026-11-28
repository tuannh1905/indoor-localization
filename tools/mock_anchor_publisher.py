"""
BỘ GIẢ LẬP TAG THU PHÁT GÓI TIN MQTT (MOCK TAG PUBLISHER)
Giả lập Node Tag ESP32-S3 thu RSSI từ các Anchor phát iBeacon và đẩy 1 gói JSON tổng hợp
[A1, A2, A3] mỗi 200ms lên topic config.MQTT_TAG_TOPIC (ips/tag/rssi).
"""

import argparse
import json
import math
import os
import sys
import time
import numpy as np
import paho.mqtt.client as mqtt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def simulate_anchor_window(tag_x, tag_y, anchor_pos, noise_std=3.0):
    """Mô phỏng 1 cửa sổ 200ms gồm ~2 gói BLE iBeacon (100ms/gói)."""
    ax, ay = anchor_pos
    dist = max(0.25, math.hypot(tag_x - ax, tag_y - ay))
    mean_rssi = config.RSSI_AT_1M - 10.0 * config.PATH_LOSS_EXPONENT * math.log10(dist)

    samples = []
    for _ in range(2):
        shadowing = float(np.random.normal(0.0, noise_std))
        fading = -float(abs(np.random.rayleigh(scale=1.2)))
        outlier = float(np.random.choice([0.0, -10.0, 6.0], p=[0.96, 0.02, 0.02]))
        samples.append(mean_rssi + shadowing + fading + outlier)

    return round(sum(samples) / len(samples), 1), len(samples)


def get_tag_position(args, step_idx, dt):
    if args.mode == "static":
        return config.project_to_walkable(args.x, args.y)

    waypoints = config.WALK_WAYPOINTS
    if not waypoints:
        return config.project_to_walkable(args.x, args.y)
    if len(waypoints) == 1:
        return waypoints[0]

    # Đi bộ tuần tự qua các điểm WALK_WAYPOINTS với vận tốc ~0.85 m/s
    speed_mps = 0.85
    segments = []
    total_len = 0.0
    for i in range(len(waypoints)):
        p1 = waypoints[i]
        p2 = waypoints[(i + 1) % len(waypoints)]
        seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if seg_len > 1e-6:
            segments.append((p1, p2, seg_len))
            total_len += seg_len

    if total_len <= 1e-6:
        return waypoints[0]

    dist = (step_idx * dt * speed_mps) % total_len
    acc = 0.0
    for p1, p2, seg_len in segments:
        if acc + seg_len >= dist:
            alpha = (dist - acc) / seg_len
            tx = p1[0] + alpha * (p2[0] - p1[0])
            ty = p1[1] + alpha * (p2[1] - p1[1])
            return config.project_to_walkable(tx, ty)
        acc += seg_len
    return waypoints[-1]


def main():
    parser = argparse.ArgumentParser(description="Giả lập Tag ESP32-S3 đẩy mảng [A1, A2, A3] lên MQTT")
    parser.add_argument("--mode", choices=["static", "walk"], default="walk", help="Chế độ đứng yên hoặc đi bộ")
    parser.add_argument("--x", type=float, default=2.0, help="Tọa độ X khi chạy mode static (m)")
    parser.add_argument("--y", type=float, default=2.5, help="Tọa độ Y khi chạy mode static (m)")
    parser.add_argument("--noise-std", type=float, default=2.5, help="Độ lệch chuẩn nhiễu Gaussian (dBm)")
    parser.add_argument("--broker", default=config.MQTT_BROKER, help="Địa chỉ MQTT Broker")
    parser.add_argument("--port", type=int, default=config.MQTT_PORT, help="Cổng MQTT Broker")
    parser.add_argument("--steps", type=int, default=0, help="Số nhịp chạy (0 = chạy vô hạn)")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in payload ra console, không kết nối MQTT")
    args = parser.parse_args()

    client = None
    if not args.dry_run:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="IPS_Mock_Tag_Publisher")
        try:
            client.connect(args.broker, args.port, 60)
            client.loop_start()
            print(f"[Mock Tag] Đã kết nối MQTT Broker {args.broker}:{args.port}")
        except Exception as e:
            print(f"[LỖI] Không thể kết nối MQTT Broker {args.broker}:{args.port}: {e}")
            print("Gợi ý: Hãy chạy Mosquitto hoặc dùng cờ --dry-run để kiểm tra đầu ra.")
            return

    dt = config.SAMPLE_WINDOW_MS / 1000.0
    step = 0
    print(f"[Mock Tag] Mode={args.mode} | Topic={config.MQTT_TAG_TOPIC} | Anchors={config.ANCHOR_IDS} | Chu kỳ={config.SAMPLE_WINDOW_MS}ms")

    try:
        while args.steps <= 0 or step < args.steps:
            t0 = time.time()
            tag_x, tag_y = get_tag_position(args, step, dt)
            ts_ms = int(t0 * 1000) & 0xFFFFFFFF

            rssi_dict = {}
            vector = []
            counts = {}
            for aid in config.ANCHOR_IDS:
                avg_rssi, cnt = simulate_anchor_window(
                    tag_x, tag_y, config.ANCHORS[aid]["pos"], noise_std=args.noise_std
                )
                rssi_dict[aid] = avg_rssi
                vector.append(avg_rssi)
                counts[aid] = cnt

            payload = {
                "tag_id": "TAG_S3",
                "rssi": rssi_dict,
                "vector": vector,
                "counts": counts,
                "ts": ts_ms,
            }

            if args.dry_run:
                print(f"[DRY-RUN] ({tag_x:.2f}, {tag_y:.2f}) -> {config.MQTT_TAG_TOPIC}: {json.dumps(payload)}")
            else:
                client.publish(config.MQTT_TAG_TOPIC, json.dumps(payload))

            if not args.dry_run and step % 5 == 0:
                print(f"\r[Mock Tag] Bước {step:4d} | Vị trí: ({tag_x:4.2f}m, {tag_y:4.2f}m) | Vector: {vector}", end="", flush=True)

            step += 1
            if args.steps > 0 and step >= args.steps:
                break
            elapsed = time.time() - t0
            time.sleep(max(0.01, dt - elapsed))
    except KeyboardInterrupt:
        print("\n[Mock Tag] Đã dừng.")
    finally:
        if client is not None:
            client.loop_stop()
            client.disconnect()


if __name__ == "__main__":
    main()

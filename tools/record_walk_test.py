"""
CÔNG CỤ GHI CHUỖI ĐI BỘ THỰC TẾ (REAL WALK TEST RECORDER) -> data/walk_test.csv
Hướng dẫn người dùng đi qua các mốc hành trình định sẵn (Phòng chính -> Hành lang -> WC -> về).
Mỗi khi bước tới mốc tiếp theo, chỉ cần nhấn [ENTER] — script tự nội suy vị trí ground-truth (x, y)
theo thời gian thực cho toàn bộ các khung RSSI `200 ms` thu được giữa 2 lần bấm phím.
"""

import csv
import json
import os
import sys
import threading
import time

import paho.mqtt.client as mqtt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_CSV = os.path.join(ROOT_DIR, "data", "walk_test.csv")

# Lộ trình đi bộ chuẩn phủ 3 vùng: Phòng chính -> Hành lang bếp -> vào WC -> quay lại Phòng chính
DEFAULT_WAYPOINT_ZONES = [0, 2, 5, 9, 10, 9, 11, 9, 8, 6, 0]


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    broker = "127.0.0.1" if config.MQTT_BROKER == "localhost" else config.MQTT_BROKER

    lock = threading.Lock()
    packets = []
    recording = False
    connected = False

    if hasattr(mqtt, "CallbackAPIVersion"):
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"IPS_WalkRecorder_{os.getpid()}")

        def on_connect(cli, userdata, flags, reason_code, properties):
            nonlocal connected
            connected = True
            cli.subscribe(config.MQTT_TAG_TOPIC)
    else:
        client = mqtt.Client(client_id=f"IPS_WalkRecorder_{os.getpid()}")

        def on_connect(cli, userdata, flags, rc):
            nonlocal connected
            connected = rc == 0
            cli.subscribe(config.MQTT_TAG_TOPIC)

    def on_message(cli, userdata, msg):
        if not recording:
            return
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        rssi_map = payload.get("rssi")
        if not isinstance(rssi_map, dict):
            return
        now = time.time()
        with lock:
            item = {"timestamp": now, "seq": payload.get("seq", "")}
            for aid in config.ANCHOR_IDS:
                val = rssi_map.get(aid)
                item[aid] = float(val) if val is not None else None
            packets.append(item)

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(broker, config.MQTT_PORT, keepalive=30)
    client.loop_start()
    time.sleep(0.6)

    if not connected:
        print(f"[LỖI] Không kết nối được tới Broker {broker}:{config.MQTT_PORT}")
        client.loop_stop()
        client.disconnect()
        return

    print("\n======================================================================")
    print("   GHI DỮ LIỆU ĐI BỘ THỰC TẾ (WALK TEST RECORDER -> data/walk_test.csv)")
    print("======================================================================")
    print("Lộ trình gồm 11 mốc đi hết Phòng chính -> Hành lang bếp -> vào WC -> quay lại:")
    route_str = " -> ".join(f"Z{z}" for z in DEFAULT_WAYPOINT_ZONES)
    print(f"  {route_str}")
    print("\nCách thực hiện:")
    print("  1. Đứng sẵn tại mốc đầu tiên (Z0), nhấn [ENTER] để bắt đầu ghi.")
    print("  2. Đi bộ đều bước sang mốc kế tiếp; vừa đặt chân tới tâm mốc thì bấm [ENTER].")
    print("  3. Lặp lại cho tới hết mốc cuối cùng.\n")

    z0 = DEFAULT_WAYPOINT_ZONES[0]
    p0 = config.ZONE_CENTERS[z0]
    input(f"Đứng tại điểm xuất phát Z{z0} ({p0[0]:.2f}m, {p0[1]:.2f}m) -> Nhấn [ENTER] để BẮT ĐẦU GHI...")

    recording = True
    marks = [(time.time(), p0[0], p0[1], z0)]

    for step_idx, z_next in enumerate(DEFAULT_WAYPOINT_ZONES[1:], start=1):
        px, py = config.ZONE_CENTERS[z_next]
        zname = config.ZONE_RECTS[z_next]["name"]
        input(
            f"  [{step_idx}/{len(DEFAULT_WAYPOINT_ZONES)-1}] Đang đi tới Z{z_next} ({px:.2f}m, {py:.2f}m - {zname}) "
            "-> Tới nơi nhấn [ENTER]..."
        )
        marks.append((time.time(), px, py, z_next))

    recording = False
    client.loop_stop()
    client.disconnect()

    with lock:
        captured = list(packets)

    if not captured or len(marks) < 2:
        print("[Cảnh báo] Chưa ghi được gói tin nào!")
        return

    # Nội suy tuyến tính vị trí ground-truth (x, y) theo mốc thời gian
    rows = []
    seg_idx = 0
    for pkt in captured:
        ts = pkt["timestamp"]
        if ts <= marks[0][0]:
            gx, gy = marks[0][1], marks[0][2]
        elif ts >= marks[-1][0]:
            gx, gy = marks[-1][1], marks[-1][2]
        else:
            while seg_idx < len(marks) - 2 and ts > marks[seg_idx + 1][0]:
                seg_idx += 1
            t1, x1, y1, _ = marks[seg_idx]
            t2, x2, y2, _ = marks[seg_idx + 1]
            alpha = (ts - t1) / max(1e-6, t2 - t1)
            gx = x1 + alpha * (x2 - x1)
            gy = y1 + alpha * (y2 - y1)

        gx, gy = config.project_to_walkable(gx, gy)
        gz = config.get_zone_id(gx, gy)
        rows.append(
            [pkt.get(aid) if pkt.get(aid) is not None else "" for aid in config.ANCHOR_IDS]
            + [round(gx, 4), round(gy, 4), gz, pkt["seq"], round(ts, 4)]
        )

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([f"rssi_{aid}" for aid in config.ANCHOR_IDS] + ["x", "y", "zone_id", "seq", "timestamp"])
        writer.writerows(rows)

    dur = marks[-1][0] - marks[0][0]
    print(f"\n[HOÀN TẤT] Đã lưu {len(rows)} khung đi bộ thật trong {dur:.1f}s -> {OUT_CSV}")
    print("Chạy đánh giá Ablation Study ngay bằng lệnh:")
    print("  .\\.venv\\Scripts\\python.exe evaluate.py")


if __name__ == "__main__":
    main()

"""
HỆ THỐNG ĐỊNH VỊ TRONG NHÀ (IPS) BLE RSSI — DASHBOARD MẶT BẰNG PHÒNG THỰC TẾ (5.32m × 3.28m)
Hiển thị bản đồ tỷ lệ 1:1 theo bản vẽ đo đạc, vùng cấm đi (tủ, tủ lạnh, tủ bếp, tường WC, hộp KT),
giám sát tín hiệu BLE + độ ổn định phương sai nhiễu R và vị trí Tag (nếu có mô hình Direct ML).

Phím tắt:
  [D] Bật/tắt kích thước cm theo bản vẽ
  [Z] Bật/tắt 12 tâm Zone đi lại được
  [C] Bật/tắt vòng tròn ước lượng khoảng cách Log-distance từ Anchor
  [R] Reset thống kê nhiễu RSSI
  [ESC] Thoát
"""

import argparse
from collections import deque
import json
import math
import os
import sys
import threading
import time

import paho.mqtt.client as mqtt
import pygame

import config


SCREEN_WIDTH = 1220
SCREEN_HEIGHT = 680

# Khung bản đồ mặt bằng bên trái (tỷ lệ 1:1 theo mét)
ORIGIN_X = 95
ORIGIN_Y = 155
SCALE = 112.0  # 1m = 112 px -> 5.32m = 596px, 3.28m = 367px

SIDEBAR_X = 775
SIDEBAR_W = 425

# Bảng màu giao diện kỹ thuật sáng rõ
C_BG = (241, 245, 249)
C_CARD = (255, 255, 255)
C_BORDER = (203, 213, 225)
C_TEXT = (15, 23, 42)
C_MUTED = (100, 116, 139)
C_GRID = (226, 232, 240)
C_ROOM_BG = (255, 255, 255)
C_WC_BG = (240, 249, 255)
C_WALL = (51, 65, 85)
C_FURNITURE = (226, 232, 240)
C_FURNITURE_EDGE = (71, 85, 105)
C_APPLIANCE = (219, 234, 254)
C_SHAFT = (254, 226, 226)
C_DIM = (217, 119, 6)
C_ANCHOR = (37, 99, 235)
C_ANCHOR_OFF = (148, 163, 184)
C_GREEN = (22, 163, 74)
C_RED = (220, 38, 38)
C_TAG = (239, 68, 68)
C_TRAIL = (59, 130, 246)
C_ZONE = (14, 165, 233)


def m2px(x_m, y_m):
    return int(round(ORIGIN_X + x_m * SCALE)), int(round(ORIGIN_Y + y_m * SCALE))


def rect_m2px(x_m, y_m, w_m, h_m):
    x1, y1 = m2px(x_m, y_m)
    x2, y2 = m2px(x_m + w_m, y_m + h_m)
    return pygame.Rect(x1, y1, max(2, x2 - x1), max(2, y2 - y1))


def rssi_to_distance(rssi_val):
    if rssi_val is None:
        return None
    exponent = (config.RSSI_AT_1M - float(rssi_val)) / (10.0 * config.PATH_LOSS_EXPONENT)
    return max(0.15, min(12.0, 10.0 ** exponent))


class AnchorMonitorState:
    def __init__(self, snapshot_mode=False):
        self.lock = threading.Lock()
        self.snapshot_mode = snapshot_mode
        self.mqtt_connected = False
        self.total_packets = 0
        self.tag_seq = None
        self.last_tag_ts = 0.0

        self.buffers = {
            aid: deque(maxlen=config.STATS_WINDOW_SIZE) for aid in config.ANCHOR_IDS
        }
        self.null_counts = {aid: 0 for aid in config.ANCHOR_IDS}
        self.rx_counts = {aid: 0 for aid in config.ANCHOR_IDS}
        self.last_seen = {aid: 0.0 for aid in config.ANCHOR_IDS}
        self.latest_rssi = {aid: None for aid in config.ANCHOR_IDS}

        # Nạp mô hình Hybrid (ưu tiên) hoặc Direct Regressor bất đồng bộ để không treo cửa sổ
        self.localizer = None
        self.model_label = "RF Diagnostics (Chờ train ML)"
        self.pred_pos = None
        self.raw_pos = None
        self.belief = None
        self.graph_states = None
        self.effective_sigma = None
        self.last_latency_ms = None
        self.trail = deque(maxlen=35)

        root_dir = os.path.dirname(__file__)
        hybrid_path = os.path.join(root_dir, "models", "hybrid_localizer.joblib")
        direct_path = os.path.join(root_dir, "models", "direct_regressor.joblib")
        target_path = hybrid_path if os.path.exists(hybrid_path) else (direct_path if os.path.exists(direct_path) else None)
        if target_path is not None and not snapshot_mode:
            t = threading.Thread(target=self._load_model_async, args=(target_path,), daemon=True)
            t.start()

        if snapshot_mode:
            # Dữ liệu mô phỏng nhẹ thuần Python cho ảnh chụp kiểm tra giao diện headless
            self.model_label = "Hybrid (DualKalman+RF + Geodesic HMM)"
            self.raw_pos = (2.28, 1.48)
            self.pred_pos = (1.95, 1.80)
            self.effective_sigma = 0.72
            self.last_latency_ms = 0.85
            self.trail.extend([(1.20, 1.40), (1.48, 1.56), (1.72, 1.70), (1.95, 1.80)])
            pts, bs = [], []
            x_g = 0.10
            while x_g < config.ROOM_WIDTH:
                y_g = 0.10
                while y_g < config.ROOM_LENGTH:
                    if config.is_walkable(x_g, y_g, margin=0.08):
                        pts.append((x_g, y_g))
                        d2 = (x_g - 1.95) ** 2 + (y_g - 1.80) ** 2
                        bs.append(math.exp(-d2 / (2.0 * 0.45 * 0.45)))
                    y_g += 0.20
                x_g += 0.20
            tot_b = sum(bs) or 1.0
            self.graph_states = pts
            self.belief = [b / tot_b for b in bs]

    def _load_model_async(self, model_path):
        try:
            from core.localizer import HybridLocalizationPipeline
            loaded = HybridLocalizationPipeline.load(model_path)
            states = [(float(p[0]), float(p[1])) for p in loaded.hmm.states]
            label = f"Hybrid ({loaded.localizer.model_type.upper()}+{loaded.localizer.preprocessor_name} + Geodesic HMM)"
            with self.lock:
                self.localizer = loaded
                self.graph_states = states
                self.model_label = label
            print(f"[Model] Đã nạp mô hình: {model_path}", flush=True)
        except Exception as exc:
            print(f"[Model] Không thể nạp mô hình ({exc})", flush=True)

    def reset_stats(self):
        with self.lock:
            for aid in config.ANCHOR_IDS:
                self.buffers[aid].clear()
                self.null_counts[aid] = 0
                self.rx_counts[aid] = 0
            self.total_packets = 0
            self.trail.clear()
            self.raw_pos = None
            self.pred_pos = None
            self.belief = None
            if self.localizer is not None:
                self.localizer.reset()

    def handle_tag_payload(self, data):
        now = time.time()
        with self.lock:
            prev_ts = self.last_tag_ts
            dt_sec = (now - prev_ts) if prev_ts > 0.0 else None
            self.total_packets += 1
            self.last_tag_ts = now
            if "seq" in data:
                self.tag_seq = data["seq"]

            rssi_data = data.get("rssi")
            if rssi_data is None:
                rssi_data = data.get("vector")

            rssi_dict = {}
            has_any = False
            if isinstance(rssi_data, list):
                for idx, aid in enumerate(config.ANCHOR_IDS):
                    val = rssi_data[idx] if idx < len(rssi_data) else None
                    self._update_anchor_locked(aid, val, now)
                    if val is not None:
                        rssi_dict[aid] = float(val)
                        has_any = True
                    else:
                        rssi_dict[aid] = None
            elif isinstance(rssi_data, dict):
                for aid in config.ANCHOR_IDS:
                    val = rssi_data.get(aid)
                    self._update_anchor_locked(aid, val, now)
                    if val is not None:
                        rssi_dict[aid] = float(val)
                        has_any = True
                    else:
                        rssi_dict[aid] = None

            if has_any and self.localizer is not None:
                try:
                    res = self.localizer.predict_step(rssi_dict, dt_sec=dt_sec)
                    x, y = res["pos"]
                    self.pred_pos = (x, y)
                    self.raw_pos = res.get("raw_pos")
                    b = res.get("belief")
                    self.belief = b.tolist() if hasattr(b, "tolist") else b
                    self.effective_sigma = res.get("effective_sigma")
                    self.last_latency_ms = res.get("latency_ms")
                    self.trail.append((x, y))
                except Exception:
                    pass

    def handle_anchor_payload(self, aid, data):
        if aid not in self.buffers:
            return
        now = time.time()
        with self.lock:
            self.total_packets += 1
            val = data.get("rssi")
            self._update_anchor_locked(aid, val, now)

    def _update_anchor_locked(self, aid, val, now):
        if val is None:
            self.null_counts[aid] += 1
            return
        try:
            fval = float(val)
        except (TypeError, ValueError):
            self.null_counts[aid] += 1
            return
        self.latest_rssi[aid] = fval
        self.last_seen[aid] = now
        self.rx_counts[aid] += 1
        self.buffers[aid].append(fval)

    def get_snapshot(self):
        now = time.time()
        with self.lock:
            anchors_info = {}
            for aid in config.ANCHOR_IDS:
                buf = list(self.buffers[aid])
                online = (now - self.last_seen[aid]) <= config.ANCHOR_TIMEOUT_SEC
                n = len(buf)
                mean_v = (sum(buf) / n) if n > 0 else None
                if n >= 2:
                    var_v = sum((v - mean_v) ** 2 for v in buf) / n
                    std_v = math.sqrt(var_v)
                else:
                    var_v = None
                    std_v = None
                rx = self.rx_counts[aid]
                nulls = self.null_counts[aid]
                tot = rx + nulls
                null_pct = (100.0 * nulls / tot) if tot > 0 else 0.0
                anchors_info[aid] = {
                    "online": online,
                    "latest": self.latest_rssi[aid] if online else None,
                    "mean": mean_v,
                    "std": std_v,
                    "var": var_v,
                    "rx": rx,
                    "null_pct": null_pct,
                    "dist_m": rssi_to_distance(self.latest_rssi[aid]) if online else None,
                    "samples": len(buf),
                }
            return {
                "mqtt": self.mqtt_connected,
                "total_packets": self.total_packets,
                "tag_seq": self.tag_seq,
                "anchors": anchors_info,
                "pred_pos": self.pred_pos,
                "raw_pos": self.raw_pos,
                "belief": self.belief,
                "graph_states": self.graph_states,
                "effective_sigma": self.effective_sigma,
                "last_latency_ms": self.last_latency_ms,
                "model_label": self.model_label,
                "trail": list(self.trail),
                "has_model": self.localizer is not None,
            }


def start_mqtt_client(state: AnchorMonitorState):
    cid = f"{config.MQTT_CLIENT_ID}_GUI_{os.getpid()}"
    use_v2 = hasattr(mqtt, "CallbackAPIVersion")
    if use_v2:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid)

        def on_connect(cli, userdata, flags, reason_code, properties):
            ok = reason_code == 0 if isinstance(reason_code, int) else not reason_code.is_failure
            if ok:
                state.mqtt_connected = True
                cli.subscribe(config.MQTT_TAG_TOPIC)
                cli.subscribe(f"{config.MQTT_TOPIC_PREFIX}/+")
                print(f"[MQTT] Đã kết nối broker {broker}:{config.MQTT_PORT}", flush=True)

        def on_disconnect(cli, userdata, disconnect_flags, reason_code, properties):
            state.mqtt_connected = False
            print(f"[MQTT] Mất kết nối broker (code={reason_code})", flush=True)
    else:
        client = mqtt.Client(client_id=cid)

        def on_connect(cli, userdata, flags, rc):
            if rc == 0:
                state.mqtt_connected = True
                cli.subscribe(config.MQTT_TAG_TOPIC)
                cli.subscribe(f"{config.MQTT_TOPIC_PREFIX}/+")
                print(f"[MQTT] Đã kết nối broker {broker}:{config.MQTT_PORT}", flush=True)

        def on_disconnect(cli, userdata, rc):
            state.mqtt_connected = False
            print(f"[MQTT] Mất kết nối broker (code={rc})", flush=True)

    def on_message(cli, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        if msg.topic == config.MQTT_TAG_TOPIC:
            state.handle_tag_payload(payload)
            # Echo ACK để Tag đo RTT nếu cần
            if "seq" in payload and "ts" in payload:
                ack = json.dumps({"seq": payload["seq"], "ts": payload["ts"]})
                cli.publish(config.MQTT_ACK_TOPIC, ack, qos=0)
        elif msg.topic.startswith(f"{config.MQTT_TOPIC_PREFIX}/"):
            aid = msg.topic.split("/")[-1].strip()
            state.handle_anchor_payload(aid, payload)

    broker = "127.0.0.1" if config.MQTT_BROKER == "localhost" else config.MQTT_BROKER
    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    try:
        client.connect_async(broker, config.MQTT_PORT, keepalive=30)
        client.loop_start()
    except Exception as exc:
        print(f"[MQTT] Lỗi khởi tạo kết nối: {exc}", flush=True)
    return client


def draw_hatched_rect(surface, rect, line_color, step=10):
    old_clip = surface.get_clip()
    surface.set_clip(rect)
    for offset in range(-rect.height, rect.width + rect.height, step):
        p1 = (rect.left + offset, rect.top)
        p2 = (rect.left + offset - rect.height, rect.bottom)
        pygame.draw.line(surface, line_color, p1, p2, 1)
    surface.set_clip(old_clip)


def draw_dim_h(surface, font, x1_m, x2_m, y_px, label, text_offset_y=-14, color=C_DIM):
    x1_px, _ = m2px(x1_m, 0)
    x2_px, _ = m2px(x2_m, 0)
    pygame.draw.line(surface, color, (x1_px, y_px), (x2_px, y_px), 1)
    pygame.draw.line(surface, color, (x1_px, y_px - 4), (x1_px, y_px + 4), 1)
    pygame.draw.line(surface, color, (x2_px, y_px - 4), (x2_px, y_px + 4), 1)
    surf = font.render(label, True, color)
    rect = surf.get_rect(center=((x1_px + x2_px) // 2, y_px + text_offset_y))
    bg = rect.inflate(6, 2)
    pygame.draw.rect(surface, C_BG, bg, border_radius=2)
    surface.blit(surf, rect)


def draw_dim_v(surface, font, x_px, y1_m, y2_m, label, text_offset_x=-18, color=C_DIM):
    _, y1_px = m2px(0, y1_m)
    _, y2_px = m2px(0, y2_m)
    pygame.draw.line(surface, color, (x_px, y1_px), (x_px, y2_px), 1)
    pygame.draw.line(surface, color, (x_px - 4, y1_px), (x_px + 4, y1_px), 1)
    pygame.draw.line(surface, color, (x_px - 4, y2_px), (x_px + 4, y2_px), 1)
    surf = font.render(label, True, color)
    rect = surf.get_rect(center=(x_px + text_offset_x, (y1_px + y2_px) // 2))
    bg = rect.inflate(6, 2)
    pygame.draw.rect(surface, C_BG, bg, border_radius=2)
    surface.blit(surf, rect)


def draw_floorplan(surface, fonts, snap, show_dims, show_zones, show_circles, show_heatmap, show_compare):
    # Nền phòng tổng thể 5.32m × 3.28m
    room_rect = rect_m2px(0.0, 0.0, config.ROOM_WIDTH, config.ROOM_LENGTH)
    pygame.draw.rect(surface, C_ROOM_BG, room_rect)

    # Vùng nền nhà vệ sinh (WC)
    wc = config.WC_ZONE
    wc_rect = rect_m2px(wc["x"], wc["y"], wc["w"], wc["h"])
    pygame.draw.rect(surface, C_WC_BG, wc_rect)

    # Belief Heatmap [H] vẽ bên dưới lớp vật cản/nhãn để nhìn rõ vùng xác suất HMM
    if show_heatmap and snap.get("belief") and snap.get("graph_states"):
        belief = snap["belief"]
        states = snap["graph_states"]
        max_b = max(belief) if belief else 0.0
        if max_b > 0.0:
            heat_surf = pygame.Surface(room_rect.size, pygame.SRCALPHA)
            cell_px = max(8, int(round(0.20 * SCALE)))
            for (sx, sy), b_val in zip(states, belief):
                rel = b_val / max_b
                if rel < 0.02:
                    continue
                px, py = m2px(sx, sy)
                lx = px - room_rect.left - cell_px // 2
                ly = py - room_rect.top - cell_px // 2
                # Gradient màu: xanh lam nhạt -> vàng cam -> đỏ đậm
                if rel < 0.45:
                    t = rel / 0.45
                    col = (int(59 + t * 186), int(130 + t * 60), int(246 - t * 210), int(30 + rel * 140))
                else:
                    t = (rel - 0.45) / 0.55
                    col = (int(245 - t * 25), int(190 - t * 140), int(36 - t * 16), int(95 + rel * 115))
                pygame.draw.rect(heat_surf, col, pygame.Rect(lx, ly, cell_px, cell_px), border_radius=3)
            surface.blit(heat_surf, room_rect.topleft)

    # Lưới 0.5m bên trong phòng
    gx = 0.5
    while gx < config.ROOM_WIDTH:
        px, _ = m2px(gx, 0.0)
        pygame.draw.line(surface, C_GRID, (px, room_rect.top), (px, room_rect.bottom), 1)
        gx += 0.5
    gy = 0.5
    while gy < config.ROOM_LENGTH:
        _, py = m2px(0.0, gy)
        pygame.draw.line(surface, C_GRID, (room_rect.left, py), (room_rect.right, py), 1)
        gy += 0.5

    # Vẽ các vùng cấm đi (vật cản, tường WC, tủ, bếp, hộp KT)
    for obs in config.OBSTACLES:
        r = rect_m2px(obs["x"], obs["y"], obs["w"], obs["h"])
        if obs["kind"] == "wall":
            pygame.draw.rect(surface, C_WALL, r)
        elif obs["kind"] == "shaft":
            pygame.draw.rect(surface, C_SHAFT, r)
            draw_hatched_rect(surface, r, (185, 28, 28), step=7)
            pygame.draw.rect(surface, (153, 27, 27), r, 1)
        elif obs["kind"] == "appliance":
            pygame.draw.rect(surface, C_APPLIANCE, r)
            pygame.draw.rect(surface, C_FURNITURE_EDGE, r, 1)
        elif obs["kind"] == "gap":
            pygame.draw.rect(surface, (203, 213, 225), r)
        else:
            pygame.draw.rect(surface, C_FURNITURE, r)
            if obs.get("hatch"):
                draw_hatched_rect(surface, r, (148, 163, 184), step=9)
            pygame.draw.rect(surface, C_FURNITURE_EDGE, r, 1)

    # Nhãn khu vực & vật cản rõ ràng
    wc_lbl = fonts["sm_b"].render("WC (122×191)", True, (3, 105, 161))
    surface.blit(wc_lbl, wc_lbl.get_rect(center=m2px(4.45, 0.74)))

    main_lbl = fonts["md_b"].render("PHÒNG CHÍNH", True, (148, 163, 184))
    surface.blit(main_lbl, main_lbl.get_rect(center=m2px(1.60, 0.30)))

    hall_lbl = fonts["xs_b"].render("HÀNH LANG BẾP", True, (100, 116, 139))
    surface.blit(hall_lbl, hall_lbl.get_rect(center=m2px(4.22, 2.55)))

    # Nhãn Tủ, Tủ lạnh, Tủ bếp, Hộp KT
    tu_lbl1 = fonts["xs_b"].render("Tủ", True, C_TEXT)
    tu_lbl2 = fonts["xs"].render("47×205", True, C_MUTED)
    cx_tu, cy_tu = m2px(3.465, 1.02)
    surface.blit(tu_lbl1, tu_lbl1.get_rect(center=(cx_tu, cy_tu - 8)))
    surface.blit(tu_lbl2, tu_lbl2.get_rect(center=(cx_tu, cy_tu + 7)))

    tl_lbl1 = fonts["xs_b"].render("Tủ", True, C_TEXT)
    tl_lbl2 = fonts["xs_b"].render("lạnh", True, C_TEXT)
    cx_tl, cy_tl = m2px(3.465, 2.98)
    surface.blit(tl_lbl1, tl_lbl1.get_rect(center=(cx_tl, cy_tl - 7)))
    surface.blit(tl_lbl2, tl_lbl2.get_rect(center=(cx_tl, cy_tl + 7)))

    tb_lbl = fonts["xs_b"].render("Tủ bếp (157×60)", True, C_TEXT)
    surface.blit(tb_lbl, tb_lbl.get_rect(center=m2px(4.535, 2.98)))

    kt_lbl = fonts["xs_b"].render("Hộp KT (52×34)", True, (153, 27, 27))
    surface.blit(kt_lbl, kt_lbl.get_rect(center=m2px(4.78, 0.46)))

    # Cánh cửa mở WC (x1=3.93 -> x2=4.64, y=1.91)
    d = config.WC_DOOR
    hinge_x, hinge_y = m2px(d["x1"], d["y"])
    latch_x, _ = m2px(d["x2"], d["y"])
    door_r = max(10, latch_x - hinge_x)
    # Cánh mở nghiêng vào trong WC
    leaf_x = int(hinge_x + door_r * math.cos(math.radians(-42)))
    leaf_y = int(hinge_y + door_r * math.sin(math.radians(-42)))
    pygame.draw.line(surface, (14, 116, 144), (hinge_x, hinge_y), (leaf_x, leaf_y), 2)
    arc_rect = pygame.Rect(hinge_x - door_r, hinge_y - door_r, 2 * door_r, 2 * door_r)
    pygame.draw.arc(surface, (14, 116, 144), arc_rect, 0.0, math.radians(42), 1)

    # Đường viền bao phòng ngoài
    pygame.draw.rect(surface, C_WALL, room_rect, 3)

    # Chú thích ranh giới & 12 tâm Zone đi lại được [Z]
    if show_zones:
        for zid, zr in config.ZONE_RECTS.items():
            zrect = rect_m2px(zr["x"], zr["y"], zr["w"], zr["h"])
            pygame.draw.rect(surface, (125, 211, 252), zrect, 1)
        for zid, (zx, zy) in config.ZONE_CENTERS.items():
            px, py = m2px(zx, zy)
            pygame.draw.circle(surface, C_CARD, (px, py), 10)
            pygame.draw.circle(surface, C_ZONE, (px, py), 10, 1)
            ztxt = fonts["xs_b"].render(f"Z{zid}", True, C_ZONE)
            surface.blit(ztxt, ztxt.get_rect(center=(px, py)))

    # Vòng tròn Log-distance từ các Anchor đang Online [C]
    if show_circles:
        for aid in config.ANCHOR_IDS:
            info = snap["anchors"][aid]
            if info["online"] and info["dist_m"] is not None:
                ax_px, ay_px = m2px(*config.ANCHORS[aid]["pos"])
                rad_px = int(info["dist_m"] * SCALE)
                if rad_px > 6:
                    old_clip = surface.get_clip()
                    surface.set_clip(room_rect.inflate(16, 16))
                    pygame.draw.circle(surface, (96, 165, 250), (ax_px, ay_px), rad_px, 1)
                    surface.set_clip(old_clip)

    # Quỹ đạo & Vị trí Tag (Raw Regressor vs Hybrid Geodesic HMM)
    trail = snap["trail"]
    if len(trail) >= 2:
        pts = [m2px(px, py) for px, py in trail]
        pygame.draw.lines(surface, C_TRAIL, False, pts, 2)
    if show_compare and snap.get("raw_pos") is not None and snap["pred_pos"] is not None:
        rx, ry = snap["raw_pos"]
        tx, ty = snap["pred_pos"]
        rpx, rpy = m2px(rx, ry)
        tpx, tpy = m2px(tx, ty)
        pygame.draw.line(surface, (245, 158, 11), (rpx, rpy), (tpx, tpy), 1)
        pygame.draw.circle(surface, (245, 158, 11), (rpx, rpy), 6, 2)
        rlbl = fonts["xs"].render("Raw", True, (180, 83, 9))
        surface.blit(rlbl, (rpx + 8, rpy - 8))
    if snap["pred_pos"] is not None:
        tx, ty = snap["pred_pos"]
        tpx, tpy = m2px(tx, ty)
        pygame.draw.circle(surface, (254, 202, 202), (tpx, tpy), 13)
        pygame.draw.circle(surface, C_TAG, (tpx, tpy), 7)
        pygame.draw.circle(surface, (255, 255, 255), (tpx, tpy), 7, 2)

    # Vẽ các Anchor
    for aid in config.ANCHOR_IDS:
        ax_m, ay_m = config.ANCHORS[aid]["pos"]
        ax_px, ay_px = m2px(ax_m, ay_m)
        online = snap["anchors"][aid]["online"]
        col = C_ANCHOR if online else C_ANCHOR_OFF
        tri = [(ax_px, ay_px - 10), (ax_px - 9, ay_px + 7), (ax_px + 9, ay_px + 7)]
        pygame.draw.polygon(surface, col, tri)
        pygame.draw.polygon(surface, (255, 255, 255), tri, 2)
        if 3.5 <= ax_m <= 4.6 and ay_m < 0.5:
            ox = 22
            oy = 18
        else:
            ox = 16 if ax_m < 1.0 else -18
            oy = -14 if ay_m < 1.0 else 16
        lbl = fonts["xs_b"].render(aid, True, col)
        lrect = lbl.get_rect(center=(ax_px + ox, ay_px + oy))
        pygame.draw.rect(surface, C_CARD, lrect.inflate(6, 2), border_radius=3)
        surface.blit(lbl, lrect)

    # Kích thước chi tiết cm [D]
    if show_dims:
        # Tổng ngang phía trên & dọc bên trái
        draw_dim_h(surface, fonts["xs_b"], 0.0, config.ROOM_WIDTH, ORIGIN_Y - 62, "532 cm", text_offset_y=-12)
        draw_dim_h(surface, fonts["xs"], 0.0, 3.23, ORIGIN_Y - 36, "323", text_offset_y=-11)
        draw_dim_h(surface, fonts["xs"], 3.23, 3.70, ORIGIN_Y - 36, "47", text_offset_y=-11)
        draw_dim_h(surface, fonts["xs"], 3.70, 3.89, ORIGIN_Y - 17, "19", text_offset_y=-10, color=C_MUTED)
        draw_dim_h(surface, fonts["xs"], 3.89, 4.59, ORIGIN_Y - 36, "70", text_offset_y=-11)
        draw_dim_h(surface, fonts["xs"], 4.59, 5.11, ORIGIN_Y - 36, "52", text_offset_y=-11)
        draw_dim_h(surface, fonts["xs"], 5.11, 5.32, ORIGIN_Y - 17, "21", text_offset_y=-10, color=C_MUTED)

        # Cạnh dọc trái & cạnh dọc tủ / WC / tủ lạnh
        draw_dim_v(surface, fonts["xs_b"], ORIGIN_X - 28, 0.0, config.ROOM_LENGTH, "328", text_offset_x=-18)
        draw_dim_v(surface, fonts["xs"], m2px(3.23, 0)[0] - 12, 0.0, 2.05, "205", text_offset_x=-15)
        draw_dim_v(surface, fonts["xs"], m2px(3.23, 0)[0] - 12, 2.68, 3.28, "60", text_offset_x=-14)
        draw_dim_v(surface, fonts["xs"], m2px(3.89, 0)[0] + 10, 0.0, 1.91, "191", text_offset_x=15)

        # Hành lang bếp bên dưới WC: 47 | 23 | 71 | 68 (căn sát mép dưới WC)
        hall_dim_y = m2px(0, 2.09)[1]
        draw_dim_h(surface, fonts["xs"], 3.23, 3.70, hall_dim_y, "47", text_offset_y=10)
        draw_dim_h(surface, fonts["xs"], 3.70, 3.93, hall_dim_y, "23", text_offset_y=10)
        draw_dim_h(surface, fonts["xs"], 3.93, 4.64, hall_dim_y, "71", text_offset_y=10)
        draw_dim_h(surface, fonts["xs"], 4.64, 5.32, hall_dim_y, "68", text_offset_y=10)

        # Kích thước phía dưới cùng
        bot_y = room_rect.bottom + 24
        draw_dim_h(surface, fonts["xs"], 0.0, 3.23, bot_y, "323", text_offset_y=12)
        draw_dim_h(surface, fonts["xs"], 3.23, 3.70, bot_y, "47", text_offset_y=12)
        draw_dim_h(surface, fonts["xs"], 3.75, 5.32, bot_y, "157 (Bếp)", text_offset_y=12)


def draw_sidebar(surface, fonts, snap):
    x0 = SIDEBAR_X
    w = SIDEBAR_W

    # Card 1: Trạng thái hệ thống & Vị trí hiện tại
    card1 = pygame.Rect(x0, 20, w, 152)
    pygame.draw.rect(surface, C_CARD, card1, border_radius=8)
    pygame.draw.rect(surface, C_BORDER, card1, 1, border_radius=8)

    title = fonts["lg_b"].render("TRẠNG THÁI ĐỊNH VỊ (5.32×3.28m)", True, C_TEXT)
    surface.blit(title, (x0 + 14, 30))

    mqtt_ok = snap["mqtt"]
    badge_col = C_GREEN if mqtt_ok else C_RED
    badge_txt = "MQTT LIVE" if mqtt_ok else "MQTT OFFLINE"
    b_surf = fonts["xs_b"].render(badge_txt, True, (255, 255, 255))
    b_rect = pygame.Rect(x0 + w - b_surf.get_width() - 28, 30, b_surf.get_width() + 16, 22)
    pygame.draw.rect(surface, badge_col, b_rect, border_radius=11)
    surface.blit(b_surf, b_surf.get_rect(center=b_rect.center))

    mode_str = snap.get("model_label", "RF Diagnostics")
    surface.blit(fonts["sm"].render(f"Chế độ: {mode_str}", True, C_MUTED), (x0 + 14, 62))

    if snap["pred_pos"] is not None:
        px, py = snap["pred_pos"]
        region = config.get_region_name(px, py)
        pos_str = f"Vị trí HMM: ({px:.2f} m, {py:.2f} m) — {region}"
        pos_col = C_TEXT
    else:
        pos_str = "Vị trí Tag: Đang chờ dữ liệu / chưa nạp model"
        pos_col = C_MUTED
    surface.blit(fonts["sm_b"].render(pos_str, True, pos_col), (x0 + 14, 88))

    seq_str = f"Seq: {snap['tag_seq']}" if snap["tag_seq"] is not None else "Seq: --"
    lat_s = f"{snap['last_latency_ms']:.2f}ms" if snap.get("last_latency_ms") is not None else "--"
    sig_s = f"{snap['effective_sigma']:.2f}m" if snap.get("effective_sigma") is not None else "--"
    pkt_str = f"Gói: {snap['total_packets']}  |  {seq_str}  |  σ_eff: {sig_s}  |  Lat: {lat_s}"
    surface.blit(fonts["xs"].render(pkt_str, True, C_MUTED), (x0 + 14, 116))
    surface.blit(
        fonts["xs"].render("Cam = Raw Regressor  •  Đỏ = Geodesic HMM  •  Vùng sọc = cấm đi", True, C_MUTED),
        (x0 + 14, 140),
    )

    # Card 2..4: Thông số từng Anchor (A1, A2, A3)
    y_cur = 186
    for aid in config.ANCHOR_IDS:
        info = snap["anchors"][aid]
        acard = pygame.Rect(x0, y_cur, w, 138)
        pygame.draw.rect(surface, C_CARD, acard, border_radius=8)
        pygame.draw.rect(surface, C_BORDER, acard, 1, border_radius=8)

        online = info["online"]
        dot_col = C_GREEN if online else C_ANCHOR_OFF
        pygame.draw.circle(surface, dot_col, (x0 + 22, y_cur + 22), 6)

        ax_m, ay_m = config.ANCHORS[aid]["pos"]
        hdr = f"{aid}  ({ax_m:.2f}m, {ay_m:.2f}m)"
        surface.blit(fonts["md_b"].render(hdr, True, C_TEXT), (x0 + 36, y_cur + 12))

        st_txt = "ONLINE" if online else "OFFLINE"
        st_col = C_GREEN if online else C_ANCHOR_OFF
        surface.blit(fonts["xs_b"].render(st_txt, True, st_col), (x0 + w - 68, y_cur + 14))

        desc = config.ANCHORS[aid]["name"]
        surface.blit(fonts["xs"].render(desc, True, C_MUTED), (x0 + 16, y_cur + 36))

        rssi_str = f"{info['latest']:.1f} dBm" if info["latest"] is not None else "-- dBm"
        dist_str = f"~{info['dist_m']:.2f} m" if info["dist_m"] is not None else "-- m"
        surface.blit(fonts["lg_b"].render(rssi_str, True, C_ANCHOR if online else C_MUTED), (x0 + 16, y_cur + 58))
        surface.blit(fonts["sm"].render(f"Ước lượng d: {dist_str}", True, C_TEXT), (x0 + 150, y_cur + 62))

        mean_s = f"{info['mean']:.1f}" if info["mean"] is not None else "--"
        std_s = f"{info['std']:.2f}" if info["std"] is not None else "--"
        var_s = f"{info['var']:.2f}" if info["var"] is not None else "--"
        stats_line = f"Mean: {mean_s} dBm   |   Std σ: {std_s}   |   Var R: {var_s}"
        surface.blit(fonts["xs"].render(stats_line, True, C_TEXT), (x0 + 16, y_cur + 92))

        pkt_line = f"Mẫu hợp lệ: {info['rx']}   |   Null rate: {info['null_pct']:.1f}%   |   Cửa sổ: {info['samples']}/{config.STATS_WINDOW_SIZE}"
        surface.blit(fonts["xs"].render(pkt_line, True, C_MUTED), (x0 + 16, y_cur + 112))
        y_cur += 150


def draw_header_and_footer(surface, fonts, show_dims, show_zones, show_circles, show_heatmap, show_compare):
    hdr = fonts["xl_b"].render("BẢN ĐỒ ĐỊNH VỊ BLE IPS — MẶT BẰNG PHÒNG THỰC TẾ", True, C_TEXT)
    surface.blit(hdr, (32, 20))
    sub = fonts["sm"].render("Tọa độ gốc (0,0) góc trên-trái • Tỷ lệ chuẩn 1:1 (532 × 328 cm) • Ràng buộc vật cản", True, C_MUTED)
    surface.blit(sub, (32, 46))

    # Thanh phím tắt phía dưới bản đồ
    bar = pygame.Rect(32, 622, 725, 40)
    pygame.draw.rect(surface, C_CARD, bar, border_radius=8)
    pygame.draw.rect(surface, C_BORDER, bar, 1, border_radius=8)

    items = [
        ("[D] Kích thước", show_dims),
        ("[Z] Zones", show_zones),
        ("[C] Vòng RF", show_circles),
        ("[H] Heatmap", show_heatmap),
        ("[M] Raw/HMM", show_compare),
        ("[R] Reset", False),
        ("[ESC] Thoát", False),
    ]
    cx = 44
    for text, active in items:
        col = C_ANCHOR if active else C_MUTED
        s = fonts["xs_b" if active else "xs"].render(text, True, col)
        surface.blit(s, (cx, 634))
        cx += s.get_width() + 20


def build_fonts():
    return {
        "xs": pygame.font.SysFont("Segoe UI", 12),
        "xs_b": pygame.font.SysFont("Segoe UI", 12, bold=True),
        "sm": pygame.font.SysFont("Segoe UI", 14),
        "sm_b": pygame.font.SysFont("Segoe UI", 14, bold=True),
        "md_b": pygame.font.SysFont("Segoe UI", 15, bold=True),
        "lg_b": pygame.font.SysFont("Segoe UI", 17, bold=True),
        "xl_b": pygame.font.SysFont("Segoe UI", 20, bold=True),
    }


def main():
    parser = argparse.ArgumentParser(description="Dashboard IPS 5.32m x 3.28m")
    parser.add_argument("--snapshot", type=str, default=None, help="Xuất 1 ảnh PNG rồi thoát (headless verification)")
    args = parser.parse_args()

    pygame.display.init()
    pygame.font.init()
    flags = 0
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), flags)
    pygame.display.set_caption("BLE Indoor Localization — Mặt bằng 5.32m × 3.28m")

    fonts = build_fonts()
    state = AnchorMonitorState(snapshot_mode=bool(args.snapshot))
    mqtt_client = None if args.snapshot else start_mqtt_client(state)

    show_dims = True
    show_zones = True if args.snapshot else False
    show_circles = True
    show_heatmap = True
    show_compare = True

    def render_frame():
        snap = state.get_snapshot()
        screen.fill(C_BG)
        draw_header_and_footer(screen, fonts, show_dims, show_zones, show_circles, show_heatmap, show_compare)
        draw_floorplan(screen, fonts, snap, show_dims, show_zones, show_circles, show_heatmap, show_compare)
        draw_sidebar(screen, fonts, snap)
        pygame.display.flip()

    if args.snapshot:
        out_dir = os.path.dirname(os.path.abspath(args.snapshot))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        render_frame()
        pygame.image.save(screen, args.snapshot)
        pygame.quit()
        print(f"[Snapshot] Đã lưu ảnh giao diện tại: {args.snapshot}")
        return

    render_frame()
    print(f"[Dashboard] Đã mở cửa sổ {SCREEN_WIDTH}x{SCREEN_HEIGHT} (nhấn ESC để thoát)", flush=True)

    clock = pygame.time.Clock()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_d:
                    show_dims = not show_dims
                elif event.key == pygame.K_z:
                    show_zones = not show_zones
                elif event.key == pygame.K_c:
                    show_circles = not show_circles
                elif event.key == pygame.K_h:
                    show_heatmap = not show_heatmap
                elif event.key == pygame.K_m:
                    show_compare = not show_compare
                elif event.key == pygame.K_r:
                    state.reset_stats()

        render_frame()
        clock.tick(20)

    if mqtt_client is not None:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
    pygame.quit()


if __name__ == "__main__":
    main()

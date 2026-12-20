"""
HỆ THỐNG ĐỊNH VỊ TRONG NHÀ (IPS) BLE RSSI — DASHBOARD 6 ZONE (5.32m × 3.28m)
Hiển thị bản đồ tỷ lệ 1:1 theo bản vẽ đo đạc, vùng cấm đi (tủ, tủ lạnh, tủ bếp, tường WC, hộp KT),
6 ô Zone đi lại được (tô màu theo xác suất & đánh dấu Zone đang đứng) và giám sát 3 Anchor BLE.

Chạy trực tiếp:
  python run_gui.py                         (mặc định chế độ ml Ensemble 14F từ data/rf_6zones.csv)
  python run_gui.py --mode fingerprint      (chế độ đối chiếu Fingerprint)

Phím tắt:
  [V] Chuyển nóng giữa ml / fingerprint
  [D] Bật/tắt kích thước cm theo bản vẽ
  [Z] Bật/tắt 6 Zone & % xác suất
  [C] Bật/tắt vòng tròn khoảng cách RF từ Anchor
  [H] Bật/tắt heatmap xác suất 6 Zone
  [M] Bật/tắt đường so sánh Raw vs Smooth HMM
  [R] Reset trạng thái bộ lọc & thống kê
  [ESC] Thoát
"""

import argparse
from collections import deque
import json
import math
import os
import threading
import time

import paho.mqtt.client as mqtt
import pygame

import config
from core.zone6_hmm import DEFAULT_6Z_CSV, Zone6HMMLocalizer
from core.zone6_ml import DEFAULT_WALK_6Z_CSV, Zone6MLLocalizer

GUI_MODES = ("ml", "fingerprint")


SCREEN_WIDTH = 1220
SCREEN_HEIGHT = 680

ORIGIN_X = 95
ORIGIN_Y = 155
SCALE = 112.0  # 1m = 112 px -> 5.32m = 596px, 3.28m = 367px

SIDEBAR_X = 775
SIDEBAR_W = 425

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


def rssi_to_distance(rssi_val, p0=None, n_exp=None):
    if rssi_val is None:
        return None
    p0_v = config.RSSI_AT_1M if p0 is None else float(p0)
    n_v = config.PATH_LOSS_EXPONENT if (n_exp is None or float(n_exp) < 0.5) else float(n_exp)
    exponent = (p0_v - float(rssi_val)) / (10.0 * n_v)
    return max(0.15, min(12.0, 10.0 ** exponent))


class Zone6MonitorState:
    def __init__(self, csv_path=None, mode="ml", snapshot_mode=False):
        self.lock = threading.Lock()
        self.snapshot_mode = bool(snapshot_mode)
        self.mqtt_connected = False
        self.total_packets = 0
        self.tag_seq = None
        self.last_tag_ts = 0.0

        self.buffers = {aid: deque(maxlen=config.STATS_WINDOW_SIZE) for aid in config.ANCHOR_IDS}
        self.null_counts = {aid: 0 for aid in config.ANCHOR_IDS}
        self.rx_counts = {aid: 0 for aid in config.ANCHOR_IDS}
        self.last_seen = {aid: 0.0 for aid in config.ANCHOR_IDS}
        self.latest_rssi = {aid: None for aid in config.ANCHOR_IDS}

        self.pred_pos = None
        self.raw_zone_id = None
        self.belief = None
        self.filtered_rssi = None
        self.last_latency_ms = None
        self.pred_zone_id = None
        self.pred_zone_prob = None

        root_dir = os.path.dirname(os.path.abspath(__file__))
        z6_csv = csv_path if csv_path else DEFAULT_6Z_CSV
        if z6_csv and not os.path.isabs(z6_csv):
            z6_csv = os.path.join(root_dir, z6_csv)

        self.active_mode = mode if mode in GUI_MODES else "ml"
        self.ml_localizer = None
        self.hmm_localizer = None
        self.localizer = None

        if os.path.exists(z6_csv):
            self.hmm_localizer = Zone6HMMLocalizer.from_csv(csv_path=z6_csv, mode="fingerprint")
            self.ml_localizer = Zone6MLLocalizer.from_csv(
                csv_path=z6_csv,
                walk_csv_path=DEFAULT_WALK_6Z_CSV,
            )
            self._select_mode_locked(self.active_mode)
            print(f"[Model] Đã khởi động: {self.model_label} ({z6_csv})", flush=True)
        else:
            self.model_label = "Chưa có data/rf_6zones.csv — chạy tools/collect_6zones.py"
            print(f"[Model] Không tìm thấy {z6_csv}. Hãy chạy tools/collect_6zones.py trước!", flush=True)

        # Tham số P0 / n dự phòng cho vòng tròn RF trực quan [C]
        self._p0_map = {}
        self._n_exp = config.PATH_LOSS_EXPONENT

        if self.snapshot_mode and self.localizer is not None:
            sample_frames = [
                {"rssi": {"A1": -50.0, "A2": -70.0, "A3": -69.0}, "rssi_max": {"A1": -42.0, "A2": -65.0, "A3": -65.0}},
                {"rssi": {"A1": -49.0, "A2": -70.0, "A3": -69.0}, "rssi_max": {"A1": -41.0, "A2": -65.0, "A3": -64.0}},
                {"rssi": {"A1": -50.0, "A2": -69.0, "A3": -68.0}, "rssi_max": {"A1": -42.0, "A2": -64.0, "A3": -65.0}},
            ]
            for sf in sample_frames:
                r = self.localizer.predict_step(sf)
                self.pred_pos = r["pos"]
                self.raw_zone_id = r.get("raw_zone_id")
                self.belief = r["belief"].tolist()
                self.filtered_rssi = r.get("filtered_rssi")
                self.last_latency_ms = r["latency_ms"]
                self.pred_zone_id = r["zone_id"]
                self.pred_zone_prob = r["zone_prob"]

    def _select_mode_locked(self, mode):
        self.active_mode = mode
        if mode == "ml" and self.ml_localizer is not None:
            self.localizer = self.ml_localizer
            self.localizer.reset()
        elif self.hmm_localizer is not None:
            self.hmm_localizer.set_mode("fingerprint")
            self.localizer = self.hmm_localizer
        self.model_label = self.localizer.display_name() if self.localizer is not None else "No Model"

    def reset_stats(self):
        with self.lock:
            for aid in config.ANCHOR_IDS:
                self.buffers[aid].clear()
                self.null_counts[aid] = 0
                self.rx_counts[aid] = 0
            self.total_packets = 0
            self.raw_zone_id = None
            self.pred_pos = None
            self.belief = None
            self.filtered_rssi = None
            self.pred_zone_id = None
            self.pred_zone_prob = None
            if self.localizer is not None:
                self.localizer.reset()

    def cycle_mode(self):
        with self.lock:
            if self.localizer is None:
                return None
            idx = GUI_MODES.index(self.active_mode) if self.active_mode in GUI_MODES else -1
            new_mode = GUI_MODES[(idx + 1) % len(GUI_MODES)]
            self._select_mode_locked(new_mode)
            self.raw_zone_id = None
            self.pred_pos = None
            self.belief = None
            self.filtered_rssi = None
            self.pred_zone_id = None
            self.pred_zone_prob = None
            print(f"[6-Zone] Đã chuyển chế độ: {self.model_label}", flush=True)
            return new_mode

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
                    rssi_dict[aid] = float(val) if val is not None else None
                    has_any = has_any or (val is not None)
            elif isinstance(rssi_data, dict):
                for aid in config.ANCHOR_IDS:
                    val = rssi_data.get(aid)
                    self._update_anchor_locked(aid, val, now)
                    rssi_dict[aid] = float(val) if val is not None else None
                    has_any = has_any or (val is not None)

            if has_any and self.localizer is not None:
                try:
                    res = self.localizer.predict_step(data, dt_sec=dt_sec)
                    self.pred_pos = res["pos"]
                    self.raw_zone_id = res.get("raw_zone_id")
                    self.belief = res["belief"].tolist()
                    self.filtered_rssi = res.get("filtered_rssi")
                    self.last_latency_ms = res["latency_ms"]
                    self.pred_zone_id = res["zone_id"]
                    self.pred_zone_prob = res["zone_prob"]
                except Exception:
                    pass

    def handle_anchor_payload(self, aid, data):
        if aid not in self.buffers:
            return
        now = time.time()
        with self.lock:
            self.total_packets += 1
            self._update_anchor_locked(aid, data.get("rssi"), now)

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
                    "dist_m": (
                        rssi_to_distance(self.latest_rssi[aid], self._p0_map.get(aid), self._n_exp)
                        if online
                        else None
                    ),
                    "samples": len(buf),
                }
            return {
                "mqtt": self.mqtt_connected,
                "total_packets": self.total_packets,
                "tag_seq": self.tag_seq,
                "anchors": anchors_info,
                "pred_pos": self.pred_pos,
                "raw_zone_id": self.raw_zone_id,
                "belief": self.belief,
                "filtered_rssi": dict(self.filtered_rssi) if self.filtered_rssi else None,
                "last_latency_ms": self.last_latency_ms,
                "pred_zone_id": self.pred_zone_id,
                "pred_zone_prob": self.pred_zone_prob,
                "model_label": self.model_label,
                "filter_window": (
                    getattr(self.localizer, "window", getattr(self.localizer, "median_window", 3))
                    if self.localizer is not None
                    else 3
                ),
            }


def start_mqtt_client(state: Zone6MonitorState):
    cid = f"{config.MQTT_CLIENT_ID}_GUI_{os.getpid()}"
    broker = "127.0.0.1" if config.MQTT_BROKER == "localhost" else config.MQTT_BROKER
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

    def on_message(cli, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception:
            return
        if msg.topic == config.MQTT_TAG_TOPIC:
            state.handle_tag_payload(payload)
        elif msg.topic.startswith(config.MQTT_TOPIC_PREFIX + "/"):
            aid = msg.topic.split("/")[-1]
            state.handle_anchor_payload(aid, payload)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    try:
        client.connect_async(broker, config.MQTT_PORT, 60)
        client.loop_start()
    except Exception as exc:
        print(f"[MQTT] Không thể kết nối broker ({exc})", flush=True)
    return client


def draw_hatched_rect(surface, rect, line_color, step=8):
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
    pygame.draw.rect(surface, C_BG, rect.inflate(6, 2), border_radius=2)
    surface.blit(surf, rect)


def draw_dim_v(surface, font, x_px, y1_m, y2_m, label, text_offset_x=-18, color=C_DIM):
    _, y1_px = m2px(0, y1_m)
    _, y2_px = m2px(0, y2_m)
    pygame.draw.line(surface, color, (x_px, y1_px), (x_px, y2_px), 1)
    pygame.draw.line(surface, color, (x_px - 4, y1_px), (x_px + 4, y1_px), 1)
    pygame.draw.line(surface, color, (x_px - 4, y2_px), (x_px + 4, y2_px), 1)
    surf = font.render(label, True, color)
    rect = surf.get_rect(center=(x_px + text_offset_x, (y1_px + y2_px) // 2))
    pygame.draw.rect(surface, C_BG, rect.inflate(6, 2), border_radius=2)
    surface.blit(surf, rect)


def draw_floorplan(surface, fonts, snap, show_dims, show_zones, show_circles, show_heatmap, show_compare):
    room_rect = rect_m2px(0.0, 0.0, config.ROOM_WIDTH, config.ROOM_LENGTH)
    pygame.draw.rect(surface, C_ROOM_BG, room_rect)

    wc = config.WC_ZONE
    pygame.draw.rect(surface, C_WC_BG, rect_m2px(wc["x"], wc["y"], wc["w"], wc["h"]))

    # Heatmap xác suất 6 Zone [H]
    if show_heatmap and snap.get("belief") and len(snap["belief"]) == config.NUM_ZONES_6:
        belief = snap["belief"]
        max_b = max(belief)
        if max_b > 0.0:
            heat_surf = pygame.Surface(room_rect.size, pygame.SRCALPHA)
            for zid, b_val in enumerate(belief):
                rel = b_val / max_b
                if rel < 0.02 or zid not in config.ZONE6_RECTS:
                    continue
                zr = config.ZONE6_RECTS[zid]
                zrect = rect_m2px(zr["x"], zr["y"], zr["w"], zr["h"])
                local_r = pygame.Rect(
                    zrect.left - room_rect.left + 2,
                    zrect.top - room_rect.top + 2,
                    max(2, zrect.width - 4),
                    max(2, zrect.height - 4),
                )
                if rel < 0.45:
                    t = rel / 0.45
                    col = (int(59 + t * 186), int(130 + t * 60), int(246 - t * 210), int(25 + rel * 100))
                else:
                    t = (rel - 0.45) / 0.55
                    col = (int(34 + (1 - t) * 180), int(197 - t * 35), int(94 - t * 30), int(75 + rel * 90))
                pygame.draw.rect(heat_surf, col, local_r, border_radius=6)
            surface.blit(heat_surf, room_rect.topleft)

    # Lưới 0.5m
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

    # Vật cản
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

    # Nhãn khu vực & vật cản
    surface.blit(fonts["sm_b"].render("WC (122×191)", True, (3, 105, 161)), fonts["sm_b"].render("WC (122×191)", True, (3, 105, 161)).get_rect(center=m2px(4.45, 0.62)))
    mlbl = fonts["md_b"].render("PHÒNG CHÍNH", True, (148, 163, 184))
    surface.blit(mlbl, mlbl.get_rect(center=m2px(1.60, 0.25)))
    hlbl = fonts["xs_b"].render("HÀNH LANG BẾP", True, (100, 116, 139))
    surface.blit(hlbl, hlbl.get_rect(center=m2px(4.22, 2.58)))

    cx_tu, cy_tu = m2px(3.465, 1.02)
    t1 = fonts["xs_b"].render("Tủ", True, C_TEXT)
    t2 = fonts["xs"].render("47×205", True, C_MUTED)
    surface.blit(t1, t1.get_rect(center=(cx_tu, cy_tu - 8)))
    surface.blit(t2, t2.get_rect(center=(cx_tu, cy_tu + 7)))

    cx_tl, cy_tl = m2px(3.465, 2.98)
    tl1 = fonts["xs_b"].render("Tủ", True, C_TEXT)
    tl2 = fonts["xs_b"].render("lạnh", True, C_TEXT)
    surface.blit(tl1, tl1.get_rect(center=(cx_tl, cy_tl - 7)))
    surface.blit(tl2, tl2.get_rect(center=(cx_tl, cy_tl + 7)))

    tb = fonts["xs_b"].render("Tủ bếp (157×60)", True, C_TEXT)
    surface.blit(tb, tb.get_rect(center=m2px(4.535, 2.98)))

    kt = fonts["xs_b"].render("Hộp KT", True, (153, 27, 27))
    kt_rect = kt.get_rect(center=m2px(4.85, 0.17))
    pygame.draw.rect(surface, (254, 242, 242), kt_rect.inflate(6, 2), border_radius=3)
    surface.blit(kt, kt_rect)

    # Cánh cửa mở WC
    d = config.WC_DOOR
    hinge_x, hinge_y = m2px(d["x1"], d["y"])
    latch_x, _ = m2px(d["x2"], d["y"])
    door_r = max(10, latch_x - hinge_x)
    leaf_x = int(hinge_x + door_r * math.cos(math.radians(-42)))
    leaf_y = int(hinge_y + door_r * math.sin(math.radians(-42)))
    pygame.draw.line(surface, (14, 116, 144), (hinge_x, hinge_y), (leaf_x, leaf_y), 2)
    pygame.draw.arc(surface, (14, 116, 144), pygame.Rect(hinge_x - door_r, hinge_y - door_r, 2 * door_r, 2 * door_r), 0.0, math.radians(42), 1)

    pygame.draw.rect(surface, C_WALL, room_rect, 3)

    # 6 ô Zone & % xác suất [Z]
    if show_zones:
        belief6 = snap.get("belief")
        active_z = snap.get("pred_zone_id")
        for zid, zr in config.ZONE6_RECTS.items():
            zrect = rect_m2px(zr["x"], zr["y"], zr["w"], zr["h"])
            is_act = (active_z == zid)
            pygame.draw.rect(surface, C_GREEN if is_act else (125, 211, 252), zrect, 3 if is_act else 1)
        for zid, (zx, zy) in config.ZONE6_CENTERS.items():
            px, py = m2px(zx, zy)
            is_act = (active_z == zid)
            pct_s = f" {belief6[zid] * 100:.0f}%" if (belief6 and zid < len(belief6)) else ""
            ztxt = fonts["xs_b"].render(f"Z{zid}{pct_s}", True, (255, 255, 255) if is_act else C_ZONE)
            # Đặt nhãn chếch lên trên một chút ở ô đang đứng để không đè lên chấm đỏ ở đúng tâm Zone
            label_y = (py - 22) if is_act else py
            pill = ztxt.get_rect(center=(px, label_y)).inflate(10, 6)
            pygame.draw.rect(surface, C_GREEN if is_act else C_CARD, pill, border_radius=10)
            pygame.draw.rect(surface, C_GREEN if is_act else C_ZONE, pill, 1, border_radius=10)
            surface.blit(ztxt, ztxt.get_rect(center=pill.center))

    # Vòng tròn RF từ các Anchor Online [C]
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

    # Vị trí Tag cố định tại đúng tâm Zone đang đứng
    if snap["pred_pos"] is not None:
        tpx, tpy = m2px(*snap["pred_pos"])
        pygame.draw.circle(surface, (254, 202, 202), (tpx, tpy), 15)
        pygame.draw.circle(surface, C_TAG, (tpx, tpy), 8)
        pygame.draw.circle(surface, (255, 255, 255), (tpx, tpy), 8, 2)

    # 3 Anchor BLE
    for aid in config.ANCHOR_IDS:
        ax_m, ay_m = config.ANCHORS[aid]["pos"]
        ax_px, ay_px = m2px(ax_m, ay_m)
        online = snap["anchors"][aid]["online"]
        col = C_ANCHOR if online else C_ANCHOR_OFF
        pygame.draw.circle(surface, (255, 255, 255), (ax_px, ay_px), 10)
        pygame.draw.circle(surface, col, (ax_px, ay_px), 8)
        ox = -18 if ax_m < 0.5 else 18
        oy = -16 if ay_m < 0.5 else 16
        lbl = fonts["xs_b"].render(aid, True, col)
        lrect = lbl.get_rect(center=(ax_px + ox, ay_px + oy))
        pygame.draw.rect(surface, C_CARD, lrect.inflate(6, 2), border_radius=3)
        surface.blit(lbl, lrect)

    # Kích thước cm [D]
    if show_dims:
        draw_dim_h(surface, fonts["xs_b"], 0.0, config.ROOM_WIDTH, ORIGIN_Y - 62, "532 cm", text_offset_y=-12)
        draw_dim_h(surface, fonts["xs"], 0.0, 3.23, ORIGIN_Y - 36, "323", text_offset_y=-11)
        draw_dim_h(surface, fonts["xs"], 3.23, 3.70, ORIGIN_Y - 36, "47", text_offset_y=-11)
        draw_dim_h(surface, fonts["xs"], 3.89, 5.11, ORIGIN_Y - 36, "122 (WC)", text_offset_y=-11)
        draw_dim_v(surface, fonts["xs_b"], ORIGIN_X - 28, 0.0, config.ROOM_LENGTH, "328", text_offset_x=-18)
        bot_y = room_rect.bottom + 24
        draw_dim_h(surface, fonts["xs"], 0.0, 3.23, bot_y, "323", text_offset_y=12)
        draw_dim_h(surface, fonts["xs"], 3.23, 3.70, bot_y, "47", text_offset_y=12)
        draw_dim_h(surface, fonts["xs"], 3.75, 5.32, bot_y, "157 (Bếp)", text_offset_y=12)


def draw_sidebar(surface, fonts, snap):
    x0, w = SIDEBAR_X, SIDEBAR_W

    card1 = pygame.Rect(x0, 20, w, 152)
    pygame.draw.rect(surface, C_CARD, card1, border_radius=8)
    pygame.draw.rect(surface, C_BORDER, card1, 1, border_radius=8)

    surface.blit(fonts["lg_b"].render("ĐỊNH VỊ 6 ZONE (5.32×3.28m)", True, C_TEXT), (x0 + 14, 30))

    mqtt_ok = snap["mqtt"]
    b_surf = fonts["xs_b"].render("MQTT LIVE" if mqtt_ok else "MQTT OFFLINE", True, (255, 255, 255))
    b_rect = pygame.Rect(x0 + w - b_surf.get_width() - 28, 30, b_surf.get_width() + 16, 22)
    pygame.draw.rect(surface, C_GREEN if mqtt_ok else C_RED, b_rect, border_radius=11)
    surface.blit(b_surf, b_surf.get_rect(center=b_rect.center))

    surface.blit(fonts["sm"].render(f"Chế độ: {snap['model_label']}", True, C_MUTED), (x0 + 14, 62))

    if snap["pred_zone_id"] is not None:
        zid = snap["pred_zone_id"]
        zp = snap["pred_zone_prob"]
        zp_s = f" ({zp * 100:.0f}%)" if zp is not None else ""
        zname = config.ZONE6_RECTS[zid]["name"]
        pos_str = f"Z{zid}{zp_s} — {zname}"
        pos_col = C_TEXT
    else:
        pos_str = "Đang chờ dữ liệu MQTT từ Tag ESP32-S3..."
        pos_col = C_MUTED
    surface.blit(fonts["sm_b"].render(pos_str, True, pos_col), (x0 + 14, 88))

    seq_s = f"Seq: {snap['tag_seq']}" if snap["tag_seq"] is not None else "Seq: --"
    lat_s = f"{snap['last_latency_ms']:.1f}ms" if snap["last_latency_ms"] is not None else "--"
    raw_s = f"Raw: Z{snap['raw_zone_id']}" if snap["raw_zone_id"] is not None else "Raw: --"
    fr = snap.get("filtered_rssi") or {}
    fr_s = " ".join(
        f"{aid}:{fr[aid]:.0f}" if fr.get(aid) is not None else f"{aid}:--"
        for aid in config.ANCHOR_IDS
    )
    surface.blit(fonts["xs"].render(f"Gói: {snap['total_packets']}  |  {seq_s}  |  {raw_s}  |  Lat: {lat_s}", True, C_MUTED), (x0 + 14, 116))
    fw = snap.get("filter_window", 5)
    surface.blit(fonts["xs"].render(f"Lọc Env(W={fw}): [{fr_s}]  •  [V] đổi ml / fingerprint", True, C_MUTED), (x0 + 14, 140))

    y_cur = 186
    for aid in config.ANCHOR_IDS:
        info = snap["anchors"][aid]
        acard = pygame.Rect(x0, y_cur, w, 138)
        pygame.draw.rect(surface, C_CARD, acard, border_radius=8)
        pygame.draw.rect(surface, C_BORDER, acard, 1, border_radius=8)

        online = info["online"]
        pygame.draw.circle(surface, C_GREEN if online else C_ANCHOR_OFF, (x0 + 22, y_cur + 22), 6)

        ax_m, ay_m = config.ANCHORS[aid]["pos"]
        surface.blit(fonts["md_b"].render(f"{aid}  ({ax_m:.2f}m, {ay_m:.2f}m)", True, C_TEXT), (x0 + 36, y_cur + 12))
        surface.blit(fonts["xs_b"].render("ONLINE" if online else "OFFLINE", True, C_GREEN if online else C_ANCHOR_OFF), (x0 + w - 68, y_cur + 14))
        surface.blit(fonts["xs"].render(config.ANCHORS[aid]["name"], True, C_MUTED), (x0 + 16, y_cur + 36))

        rssi_str = f"{info['latest']:.1f} dBm" if info["latest"] is not None else "-- dBm"
        dist_str = f"~{info['dist_m']:.2f} m" if info["dist_m"] is not None else "-- m"
        surface.blit(fonts["lg_b"].render(rssi_str, True, C_ANCHOR if online else C_MUTED), (x0 + 16, y_cur + 58))
        surface.blit(fonts["sm"].render(f"Ước lượng d: {dist_str}", True, C_TEXT), (x0 + 150, y_cur + 62))

        mean_s = f"{info['mean']:.1f}" if info["mean"] is not None else "--"
        std_s = f"{info['std']:.2f}" if info["std"] is not None else "--"
        var_s = f"{info['var']:.2f}" if info["var"] is not None else "--"
        surface.blit(fonts["xs"].render(f"Mean: {mean_s} dBm   |   Std σ: {std_s}   |   Var R: {var_s}", True, C_TEXT), (x0 + 16, y_cur + 92))
        surface.blit(fonts["xs"].render(f"Mẫu hợp lệ: {info['rx']}   |   Null rate: {info['null_pct']:.1f}%   |   Cửa sổ: {info['samples']}/{config.STATS_WINDOW_SIZE}", True, C_MUTED), (x0 + 16, y_cur + 112))
        y_cur += 150


def draw_header_and_footer(surface, fonts, show_dims, show_zones, show_circles, show_heatmap, show_compare):
    surface.blit(fonts["xl_b"].render("BẢN ĐỒ ĐỊNH VỊ BLE IPS — 6 ZONE (5.32m × 3.28m)", True, C_TEXT), (32, 20))
    surface.blit(fonts["sm"].render("4 Phòng chính (Z0..Z3) • 1 Hành lang Bếp (Z4) • 1 Phòng tắm (Z5) • 6×6 Smooth HMM", True, C_MUTED), (32, 46))

    bar = pygame.Rect(32, 622, 725, 40)
    pygame.draw.rect(surface, C_CARD, bar, border_radius=8)
    pygame.draw.rect(surface, C_BORDER, bar, 1, border_radius=8)

    items = [
        ("[V] Đổi Mode", True),
        ("[D] Kích thước", show_dims),
        ("[Z] 6 Zones", show_zones),
        ("[C] Vòng RF", show_circles),
        ("[H] Heatmap", show_heatmap),
        ("[M] Raw/HMM", show_compare),
        ("[R] Reset", False),
        ("[ESC] Thoát", False),
    ]
    cx = 42
    for text, active in items:
        s = fonts["xs_b" if active else "xs"].render(text, True, C_ANCHOR if active else C_MUTED)
        surface.blit(s, (cx, 634))
        cx += s.get_width() + 14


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
    parser = argparse.ArgumentParser(description="Dashboard IPS BLE RSSI 6 Zone (5.32m × 3.28m)")
    parser.add_argument("--mode", choices=list(GUI_MODES), default="ml", help="Chế độ định vị (mặc định: ml)")
    parser.add_argument("--csv", type=str, default=None, help="File CSV 6 Zone (mặc định: data/rf_6zones.csv)")
    parser.add_argument("--snapshot", type=str, default=None, help="Xuất 1 ảnh PNG kiểm chứng rồi thoát")
    args = parser.parse_args()

    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("BLE Indoor Localization — 6 Zone (5.32m × 3.28m)")

    fonts = build_fonts()
    state = Zone6MonitorState(csv_path=args.csv, mode=args.mode, snapshot_mode=bool(args.snapshot))
    mqtt_client = None if args.snapshot else start_mqtt_client(state)

    show_dims = True
    show_zones = True
    show_circles = False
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
                elif event.key == pygame.K_v:
                    state.cycle_mode()

        render_frame()
        clock.tick(20)

    if mqtt_client is not None:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
    pygame.quit()


if __name__ == "__main__":
    main()

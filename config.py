"""
HỆ THỐNG ĐỊNH VỊ TRONG NHÀ (IPS) BLE RSSI + HMM + ML
File Cấu hình Toàn Cục (Configuration) — Mặt bằng phòng thực tế 5.32m × 3.28m
"""

import math

# ==========================================
# 1. CẤU HÌNH KHÔNG GIAN PHÒNG (ROOM & OBSTACLES)
# ==========================================
# Hệ tọa độ mặt bằng (Gốc (0, 0) tại góc trên-trái, đơn vị: Mét):
#   - Trục X: 0 -> 5.32 m (từ trái sang phải: 323cm phòng + 47cm tủ + 162cm khu WC/bếp)
#   - Trục Y: 0 -> 3.28 m (từ trên xuống dưới)
ROOM_WIDTH = 5.32
ROOM_LENGTH = 3.28

# Phân vùng Lưới tương thích ngược cho data_collector / ml_model / hmm_filter
GRID_COLS = 3
GRID_ROWS = 4
NUM_ZONES = GRID_COLS * GRID_ROWS  # 12 Zones

# Danh sách vật cản / khu vực KHÔNG ĐƯỢC ĐI VÀO (tọa độ mét, góc trên-trái x, y, kích thước w, h)
OBSTACLES = [
    {
        "id": "tu_do",
        "name": "Tủ",
        "x": 3.23,
        "y": 0.00,
        "w": 0.47,
        "h": 2.05,
        "atten": 4.0,
        "kind": "furniture",
        "hatch": True,
    },
    {
        "id": "tuong_wc_trai",
        "name": "Tường WC trái",
        "x": 3.70,
        "y": 0.00,
        "w": 0.19,
        "h": 2.05,
        "atten": 9.0,
        "kind": "wall",
        "hatch": False,
    },
    {
        "id": "tuong_wc_phai",
        "name": "Tường WC phải",
        "x": 5.11,
        "y": 0.00,
        "w": 0.21,
        "h": 2.05,
        "atten": 9.0,
        "kind": "wall",
        "hatch": False,
    },
    {
        "id": "tuong_wc_duoi_trai",
        "name": "Tường WC dưới trái",
        "x": 3.89,
        "y": 1.91,
        "w": 0.04,
        "h": 0.14,
        "atten": 9.0,
        "kind": "wall",
        "hatch": False,
    },
    {
        "id": "tuong_wc_duoi_phai",
        "name": "Tường WC dưới phải",
        "x": 4.64,
        "y": 1.91,
        "w": 0.47,
        "h": 0.14,
        "atten": 9.0,
        "kind": "wall",
        "hatch": False,
    },
    {
        "id": "hop_kt",
        "name": "Hộp KT",
        "x": 4.59,
        "y": 0.00,
        "w": 0.52,
        "h": 0.34,
        "atten": 10.0,
        "kind": "shaft",
        "hatch": True,
    },
    {
        "id": "tu_lanh",
        "name": "Tủ lạnh",
        "x": 3.23,
        "y": 2.68,
        "w": 0.47,
        "h": 0.60,
        "atten": 7.0,
        "kind": "appliance",
        "hatch": False,
    },
    {
        "id": "khe_tu_lanh",
        "name": "Khe tủ lạnh",
        "x": 3.70,
        "y": 2.68,
        "w": 0.05,
        "h": 0.60,
        "atten": 5.0,
        "kind": "gap",
        "hatch": False,
    },
    {
        "id": "tu_bep",
        "name": "Tủ bếp",
        "x": 3.75,
        "y": 2.68,
        "w": 1.57,
        "h": 0.60,
        "atten": 4.0,
        "kind": "furniture",
        "hatch": False,
    },
]

WC_ZONE = {"x": 3.89, "y": 0.00, "w": 1.22, "h": 1.91}
WC_DOOR = {"x1": 3.93, "x2": 4.64, "y": 1.91}

# Quỹ đạo đi bộ hợp lệ phủ phòng chính -> hành lang bếp -> WC
WALK_WAYPOINTS = [
    (0.65, 0.70),
    (2.60, 0.70),
    (2.70, 2.36),
    (4.28, 2.36),
    (4.28, 1.15),
    (4.28, 2.36),
    (2.50, 2.36),
    (2.30, 2.80),
    (0.65, 2.75),
]

# 12 điểm Zone hoàn toàn nằm trong vùng đi lại được (đồng bộ với ZONE_RECTS)
ZONE_CENTERS = {
    0: (0.54, 0.55),
    1: (1.62, 0.55),
    2: (2.69, 0.55),
    3: (0.54, 1.64),
    4: (1.62, 1.64),
    5: (2.69, 1.64),
    6: (0.54, 2.73),
    7: (1.62, 2.73),
    8: (2.69, 2.73),
    9: (3.75, 2.36),
    10: (4.80, 2.36),
    11: (4.45, 1.05),
}

# Ranh giới hình chữ nhật (m) & hướng dẫn đo thực tế (cm) cho từng Zone
ZONE_RECTS = {
    0: {"x": 0.00, "y": 0.00, "w": 1.08, "h": 1.09, "name": "Phòng chính — Trên-Trái (gần A1)", "guide": "Cách tường trái 54 cm, cách tường trên 55 cm"},
    1: {"x": 1.08, "y": 0.00, "w": 1.07, "h": 1.09, "name": "Phòng chính — Trên-Giữa", "guide": "Cách tường trái 162 cm, cách tường trên 55 cm"},
    2: {"x": 2.15, "y": 0.00, "w": 1.08, "h": 1.09, "name": "Phòng chính — Trên-Phải (cạnh Tủ)", "guide": "Cách tường trái 269 cm (cách mặt Tủ 54 cm), cách tường trên 55 cm"},
    3: {"x": 0.00, "y": 1.09, "w": 1.08, "h": 1.10, "name": "Phòng chính — Giữa-Trái", "guide": "Cách tường trái 54 cm, cách tường trên 164 cm"},
    4: {"x": 1.08, "y": 1.09, "w": 1.07, "h": 1.10, "name": "Phòng chính — Trung tâm", "guide": "Cách tường trái 162 cm, cách tường trên 164 cm"},
    5: {"x": 2.15, "y": 1.09, "w": 1.08, "h": 1.10, "name": "Phòng chính — Giữa-Phải (cạnh Tủ)", "guide": "Cách tường trái 269 cm (cách mặt Tủ 54 cm), cách tường trên 164 cm"},
    6: {"x": 0.00, "y": 2.19, "w": 1.08, "h": 1.09, "name": "Phòng chính — Dưới-Trái (gần A2)", "guide": "Cách tường trái 54 cm, cách tường dưới 55 cm"},
    7: {"x": 1.08, "y": 2.19, "w": 1.07, "h": 1.09, "name": "Phòng chính — Dưới-Giữa", "guide": "Cách tường trái 162 cm, cách tường dưới 55 cm"},
    8: {"x": 2.15, "y": 2.19, "w": 1.08, "h": 1.09, "name": "Phòng chính — Dưới-Phải (gần Tủ lạnh)", "guide": "Cách tường trái 269 cm (cách Tủ lạnh 54 cm), cách tường dưới 55 cm"},
    9: {"x": 3.23, "y": 2.05, "w": 1.05, "h": 0.63, "name": "Hành lang bếp — Đầu (trước cửa WC)", "guide": "Đo từ mép Tủ 52 cm vào hành lang, giữa khoảng WC và Tủ lạnh/bếp (y=236 cm)"},
    10: {"x": 4.28, "y": 2.05, "w": 1.04, "h": 0.63, "name": "Hành lang bếp — Cuối (bên phải)", "guide": "Cách tường phải 52 cm, giữa bức tường WC và mặt Tủ bếp (y=236 cm)"},
    11: {"x": 3.89, "y": 0.00, "w": 1.22, "h": 1.91, "name": "Bên trong Nhà vệ sinh (WC, gần A3)", "guide": "Đứng giữa WC: cách tường trái WC 56 cm, cách tường trên WC 105 cm"},
}


def get_zone_centers():
    """Trả về bản đồ tọa độ tâm của 12 Zone đi lại được."""
    return dict(ZONE_CENTERS)


def get_zone_id(x, y):
    """Xác định Zone ID (0..11) tương ứng với tọa độ (x, y) trên mặt bằng."""
    px, py = float(x), float(y)
    for zid, zr in ZONE_RECTS.items():
        if (
            zr["x"] <= px <= zr["x"] + zr["w"] + 1e-9
            and zr["y"] <= py <= zr["y"] + zr["h"] + 1e-9
        ):
            return zid
    best_id = 0
    best_d2 = float("inf")
    for zid, (cx, cy) in ZONE_CENTERS.items():
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_id = zid
    return best_id


def is_walkable(x, y, margin=0.08):
    """Kiểm tra điểm (x, y) có nằm trong phần đi lại được (cách tường & vật cản >= margin) không."""
    if x < margin or x > ROOM_WIDTH - margin:
        return False
    if y < margin or y > ROOM_LENGTH - margin:
        return False

    for obs in OBSTACLES:
        if (
            obs["x"] - margin < x < obs["x"] + obs["w"] + margin
            and obs["y"] - margin < y < obs["y"] + obs["h"] + margin
        ):
            return False
    return True


_WALKABLE_GRID_CACHE = {}


def _get_walkable_grid(margin=0.08, step=0.05):
    key = (round(margin, 4), round(step, 4))
    pts = _WALKABLE_GRID_CACHE.get(key)
    if pts is not None:
        return pts

    pts = []
    nx = int(round(ROOM_WIDTH / step)) + 1
    ny = int(round(ROOM_LENGTH / step)) + 1
    for ix in range(nx):
        px = ix * step
        for iy in range(ny):
            py = iy * step
            if is_walkable(px, py, margin=margin):
                pts.append((px, py))
    _WALKABLE_GRID_CACHE[key] = pts
    return pts


def project_to_walkable(x, y, margin=0.08):
    """
    Ép tọa độ (x, y) về điểm đi lại được gần nhất nếu bị lọt vào tủ, tủ bếp, tủ lạnh, hộp KT hoặc tường.
    """
    cx = max(margin, min(ROOM_WIDTH - margin, float(x)))
    cy = max(margin, min(ROOM_LENGTH - margin, float(y)))
    if is_walkable(cx, cy, margin=margin):
        return (cx, cy)

    grid = _get_walkable_grid(margin=margin, step=0.05)
    if not grid:
        return ZONE_CENTERS[4]

    best_pt = grid[0]
    best_d2 = float("inf")
    for px, py in grid:
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_pt = (px, py)

    # Tinh chỉnh bước nhỏ quanh best_pt để giảm sai số lượng tử hóa 5cm
    bx, by = best_pt
    fine_best = best_pt
    fine_d2 = best_d2
    for dx in (-0.02, 0.0, 0.02):
        for dy in (-0.02, 0.0, 0.02):
            nx, ny = bx + dx, by + dy
            if is_walkable(nx, ny, margin=margin):
                d2 = (nx - cx) ** 2 + (ny - cy) ** 2
                if d2 < fine_d2:
                    fine_d2 = d2
                    fine_best = (nx, ny)
    return (round(fine_best[0], 4), round(fine_best[1], 4))


def get_region_name(x, y):
    """Trả về tên khu vực chức năng tại tọa độ (x, y)."""
    if (
        WC_ZONE["x"] <= x <= WC_ZONE["x"] + WC_ZONE["w"]
        and WC_ZONE["y"] <= y <= WC_ZONE["y"] + WC_ZONE["h"]
    ):
        return "Nhà vệ sinh (WC)"
    if x >= 3.23:
        return "Hành lang Bếp"
    return "Phòng chính"


# ==========================================
# 2. CẤU HÌNH VỊ TRÍ ANCHOR (ANCHOR TOPOLOGY)
# ==========================================
# Tọa độ thực tế của các Anchor phát iBeacon (Mét).
ANCHORS = {
    "A1": {"pos": (0.0, 0.0), "name": "Anchor 1 (Góc trên-trái phòng chính)"},
    "A2": {"pos": (0.0, 3.28), "name": "Anchor 2 (Góc dưới-trái phòng chính)"},
    "A3": {"pos": (3.89, 0.0), "name": "Anchor 3 (Góc trên-trái trong WC)"},
    # "A4": {"pos": (3.23, 0.0), "name": "Anchor 4 (Cạnh tủ, góc trên phòng chính)"},
}
ANCHOR_IDS = list(ANCHORS.keys())
ANCHOR_MINORS = {aid: idx + 1 for idx, aid in enumerate(ANCHOR_IDS)}

# ==========================================
# 3. THÔNG SỐ VẬT LÝ & KÊNH TRUYỀN BLE (RF)
# ==========================================
TAG_BEACON_UUID = "FDA50693-A4E2-4FB1-AFC0-C6FE071BFCD0"
TAG_MAJOR = 10001
TAG_MINOR = 19999

# Mô hình suy hao Log-distance: RSSI(d) = RSSI_0 - 10*n*log10(d)
TX_POWER_DBM = 9.0          # Công suất phát Anchor ESP32 (Max: +9 dBm)
RSSI_AT_1M = -59.0          # RSSI chuẩn tại 1m (hiệu chỉnh thực đo: -58.98 dBm)
PATH_LOSS_EXPONENT = 2.04   # Hệ số suy hao thực đo trong phòng 5.32m × 3.28m

# ==========================================
# 4. THAM SỐ HMM & BỘ LỌC KALMAN 1D
# ==========================================
HMM_STAY_PROB = 0.60        # Xác suất ở yên tại Zone cũ trong 200ms
HMM_MIN_TRANSITION = 1e-4   # Xác suất tối thiểu cho các bước nhảy phi vật lý

# Tham số Kalman 1D cho từng Anchor (được hiệu chỉnh từ data/kalman_static_raw.csv)
KALMAN_PARAMS = {
    "A1": {"R": 4.0, "Q": 0.3, "gate_sigma": 3.0},
    "A2": {"R": 19.78, "Q": 1.0, "gate_sigma": 3.0},
    "A3": {"R": 49.59, "Q": 0.5, "gate_sigma": 3.0},
}

# ==========================================
# 5. CẤU HÌNH HỆ THỐNG & TRUYỀN THÔNG (MQTT)
# ==========================================
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TAG_TOPIC = "ips/tag/rssi"     # Topic chính: Tag ESP32-S3 gửi mảng [A1, A2, A3]
MQTT_ACK_TOPIC = "ips/tag/ack"      # Topic echo lại seq/ts để đo độ trễ RTT MQTT
MQTT_TOPIC_PREFIX = "ips/anchors"   # Hỗ trợ tương thích ngược khi đọc từng Anchor
MQTT_CLIENT_ID = "IPS_Central_Server"

SAMPLE_WINDOW_MS = 200      # Cửa sổ đồng bộ dữ liệu của Server (200ms)
ANCHOR_TIMEOUT_SEC = 2.5    # Quá 2.5s không nhận được gói tin -> coi là OFFLINE
STATS_WINDOW_SIZE = 50      # Số mẫu gần nhất để tính Mean / Std / Variance (R)

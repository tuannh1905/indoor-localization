"""
HỆ THỐNG ĐỊNH VỊ TRONG NHÀ (IPS) BLE RSSI — PHIÊN BẢN 6 ZONE
File Cấu hình Toàn Cục (Configuration) — Mặt bằng phòng thực tế 5.32m × 3.28m
"""

# ==========================================
# 1. CẤU HÌNH KHÔNG GIAN PHÒNG (ROOM & OBSTACLES)
# ==========================================
# Hệ tọa độ mặt bằng (Gốc (0, 0) tại góc trên-trái, đơn vị: Mét):
#   - Trục X: 0 -> 5.32 m (323cm phòng chính + 47cm tủ + 162cm khu WC/bếp)
#   - Trục Y: 0 -> 3.28 m (từ trên xuống dưới)
ROOM_WIDTH = 5.32
ROOM_LENGTH = 3.28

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

# Quỹ đạo đi bộ mẫu phủ đủ 6 Zone (dùng cho mock_anchor_publisher)
WALK_WAYPOINTS = [
    (0.81, 0.82),  # Z0
    (2.42, 0.82),  # Z1
    (2.42, 2.46),  # Z3
    (4.28, 2.36),  # Z4 (Hành lang)
    (4.28, 1.91),  # Cửa WC
    (4.45, 1.05),  # Z5 (Phòng tắm / WC)
    (4.28, 1.91),  # Cửa WC
    (4.28, 2.36),  # Z4
    (2.42, 2.46),  # Z3
    (0.81, 2.46),  # Z2
]

# ==========================================
# 2. CẤU HÌNH 6 ZONE (4 PHÒNG CHÍNH + 1 HÀNH LANG + 1 PHÒNG TẮM)
# ==========================================
NUM_ZONES_6 = 6

ZONE6_CENTERS = {
    0: (0.81, 0.82),  # Phòng chính — Trên-Trái (gần A3)
    1: (2.42, 0.82),  # Phòng chính — Trên-Phải (cạnh Tủ)
    2: (0.81, 2.46),  # Phòng chính — Dưới-Trái (gần A2)
    3: (2.42, 2.46),  # Phòng chính — Dưới-Phải (gần Tủ lạnh / lối hành lang)
    4: (4.28, 2.36),  # Hành lang Bếp & Cửa ra vào (gần A1)
    5: (4.45, 1.05),  # Phòng tắm / WC
}

ZONE6_RECTS = {
    0: {
        "x": 0.00, "y": 0.00, "w": 1.62, "h": 1.64,
        "name": "Phòng chính — Trên-Trái (gần A3)",
        "guide": "Cách tường trái ~81 cm, cách tường trên ~82 cm (tâm góc phần tư Trên-Trái)",
    },
    1: {
        "x": 1.62, "y": 0.00, "w": 1.61, "h": 1.64,
        "name": "Phòng chính — Trên-Phải (cạnh Tủ)",
        "guide": "Cách mặt Tủ ~81 cm, cách tường trên ~82 cm (tâm góc phần tư Trên-Phải)",
    },
    2: {
        "x": 0.00, "y": 1.64, "w": 1.62, "h": 1.64,
        "name": "Phòng chính — Dưới-Trái (gần A2)",
        "guide": "Cách tường trái ~81 cm, cách tường dưới ~82 cm (tâm góc phần tư Dưới-Trái)",
    },
    3: {
        "x": 1.62, "y": 1.64, "w": 1.61, "h": 1.64,
        "name": "Phòng chính — Dưới-Phải (lối ra hành lang)",
        "guide": "Cách Tủ lạnh ~81 cm, cách tường dưới ~82 cm (tâm góc phần tư Dưới-Phải)",
    },
    4: {
        "x": 3.23, "y": 2.05, "w": 2.09, "h": 0.63,
        "name": "Hành lang Bếp & Cửa ra vào (gần A1)",
        "guide": "Đứng giữa hành lang bếp (trước cửa WC, giữa mép Tủ và cửa ra vào, y=236 cm)",
    },
    5: {
        "x": 3.89, "y": 0.00, "w": 1.22, "h": 1.91,
        "name": "Phòng tắm / WC",
        "guide": "Đứng giữa phòng tắm / WC (cách tường trái WC ~56 cm, cách cửa WC ~86 cm)",
    },
}

# Đồ thị liền kề hợp lệ của 6 Zone (không nối xuyên tường WC hay xuyên Tủ)
ZONE6_ADJACENCY = {
    0: (1, 2, 3),     # Thông thoáng trong phòng chính
    1: (0, 2, 3),
    2: (0, 1, 3),
    3: (0, 1, 2, 4),  # Lối ra hành lang bếp
    4: (3, 5),        # Nối phòng chính <-> hành lang <-> cửa WC
    5: (4,),          # Chỉ ra/vào qua cửa WC (Zone 4)
}


def get_zone6_id(x, y):
    """Xác định Zone ID (0..5) tương ứng với tọa độ (x, y)."""
    px, py = float(x), float(y)
    for zid, zr in ZONE6_RECTS.items():
        if (
            zr["x"] <= px <= zr["x"] + zr["w"] + 1e-9
            and zr["y"] <= py <= zr["y"] + zr["h"] + 1e-9
        ):
            return zid
    best_id = 0
    best_d2 = float("inf")
    for zid, (cx, cy) in ZONE6_CENTERS.items():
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
    """Ép tọa độ (x, y) về điểm đi lại được gần nhất nếu lọt vào vật cản hoặc tường."""
    cx = max(margin, min(ROOM_WIDTH - margin, float(x)))
    cy = max(margin, min(ROOM_LENGTH - margin, float(y)))
    if is_walkable(cx, cy, margin=margin):
        return (cx, cy)

    grid = _get_walkable_grid(margin=margin, step=0.05)
    if not grid:
        return ZONE6_CENTERS[0]

    best_pt = grid[0]
    best_d2 = float("inf")
    for px, py in grid:
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_pt = (px, py)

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
        return "Phòng tắm / WC"
    if x >= 3.23:
        return "Hành lang Bếp"
    return "Phòng chính"


# ==========================================
# 3. CẤU HÌNH VỊ TRÍ ANCHOR (ANCHOR TOPOLOGY)
# ==========================================
ANCHORS = {
    "A1": {"pos": (5.32, 2.68), "name": "Anchor 1 (Cuối hành lang bếp, cạnh cửa ra vào & tủ bếp)"},
    "A2": {"pos": (0.0, 3.28), "name": "Anchor 2 (Góc dưới-trái phòng chính)"},
    "A3": {"pos": (0.0, 0.0), "name": "Anchor 3 (Góc trên-trái phòng chính)"},
}
ANCHOR_IDS = list(ANCHORS.keys())
ANCHOR_MINORS = {aid: idx + 1 for idx, aid in enumerate(ANCHOR_IDS)}

# ==========================================
# 4. THÔNG SỐ VẬT LÝ & KÊNH TRUYỀN BLE (RF)
# ==========================================
TAG_BEACON_UUID = "FDA50693-A4E2-4FB1-AFC0-C6FE071BFCD0"
TAG_MAJOR = 10001
TAG_MINOR = 19999

TX_POWER_DBM = 3.0          # Công suất phát Anchor tối ưu cho phòng nhỏ (+3 dBm giảm multipath)
RSSI_AT_1M = -58.0          # Giá trị dự phòng ở +3 dBm (thực tế fit P0_b riêng từng Anchor từ dữ liệu)
PATH_LOSS_EXPONENT = 2.0

# ==========================================
# 5. CẤU HÌNH HỆ THỐNG & TRUYỀN THÔNG (MQTT)
# ==========================================
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
MQTT_TAG_TOPIC = "ips/tag/rssi"     # Topic chính: Tag ESP32-S3 gửi thống kê on-chip [A1, A2, A3]
MQTT_ACK_TOPIC = "ips/tag/ack"      # Tùy chọn đo RTT (tắt mặc định để không gây nhiễu Wi-Fi/BLE)
MQTT_TOPIC_PREFIX = "ips/anchors"   # Hỗ trợ tương thích ngược khi đọc từng Anchor
MQTT_CLIENT_ID = "IPS_Central_Server"

SAMPLE_WINDOW_MS = 400      # Cửa sổ đồng bộ dữ liệu khớp firmware Tag (400ms = 2.5Hz)
ANCHOR_TIMEOUT_SEC = 3.0    # Quá 3.0s không nhận được gói tin -> coi là OFFLINE
STATS_WINDOW_SIZE = 30      # Số mẫu gần nhất (~12s ở 2.5Hz) để tính Mean / Std / Variance R

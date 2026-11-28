# CHECKLIST DỰ ÁN ĐỊNH VỊ TRONG NHÀ (IPS — BLE RSSI)

> **Không gian thử nghiệm thực tế:** `5.32 m × 3.28 m` (Phòng chính + Hành lang bếp + WC, có ràng buộc vật cản không đi xuyên qua)  
> **Kiến trúc hiện tại:** 3 Anchor (`ESP32 DevKit V1`) phát iBeacon → 1 Tag (`ESP32-S3`) quét & gửi vector RSSI qua WiFi/MQTT (`200 ms/lần`) → Server/Dashboard Python  
> **Cập nhật lần cuối:** 27/11/2026

---

## TỔNG QUAN TIẾN ĐỘ

| Giai đoạn | Trạng thái | Ghi chú |
| :--- | :--- | :--- |
| 1. Hạ tầng & Môi trường | **Hoàn thành** | `.venv` Python 3.13, Driver CP210x, Mosquitto 2.1.4 LAN, Firewall |
| 2. Phần cứng & Firmware | **Hoàn thành (3/3 Anchor + 1 Tag)** | Tag S3 (`COM3`) và cả 3 Anchor `A1, A2, A3` đã nạp xong; chờ test đồng thời 3 Anchor |
| 3. Mặt bằng & Dashboard | **Hoàn thành** | Đồng bộ `5.32m × 3.28m` + vật cản; `run_gui.py` mở trong ~0.38s |
| 4. Hiệu chỉnh RF & Đo nhiễu | **Chưa bắt đầu** | Chờ đủ 3 Anchor & gắn cố định để đo `data/noise_calibration.csv` |
| 5. Thu dữ liệu & Train ML | **Chưa bắt đầu** | Thu 12 Zones + quỹ đạo thật → chạy `evaluate.py` tạo model |
| 6. Kiểm thử Demo & Báo cáo | **Chưa bắt đầu** | Demo live + cập nhật `BAO_CAO_WORKFLOW_NANG_CAP.md` & Slide |

---

## PHẦN 1 — NHỮNG VIỆC ĐÃ HOÀN THÀNH

### 1. Hạ tầng & Môi trường phát triển
- [x] Khởi tạo môi trường ảo Python 3.13 tại `.venv` và cài đầy đủ `requirements.txt` (`numpy`, `scipy`, `scikit-learn`, `pandas`, `paho-mqtt`, `pygame`, `fastapi`, `uvicorn`, `joblib`, `matplotlib`).
- [x] Tạo `.gitignore` bỏ qua `.venv/`, `__pycache__/`, `reports/`, `data/*.csv`, `models/*.joblib`, `models/*.pkl`.
- [x] Cài đặt driver USB-UART Silicon Labs CP210x cho ESP32 DevKit V1.
- [x] Cài đặt và cấu hình Mosquitto MQTT Broker 2.1.4 lắng nghe mạng LAN (`0.0.0.0:1883`) kèm rule Windows Firewall cổng `1883` (`tools/mosquitto_lan.conf`).

### 2. Kiến trúc đảo vai & Firmware ESP32 Core v4.0.0
- [x] Chuyển sang kiến trúc đảo vai (Anchor phát iBeacon chu kỳ `25–35 ms`, `BLEAdvType::ConnectableScannable`, `+9 dBm`, `TARGET_MAJOR=10001`; Tag S3 quét `scan.setInterval(50)`, `scan.setWindow(35)` và publish `[A1, A2, A3]` mỗi `200 ms`).
- [x] Hoàn thiện và nạp firmware `firmware/tag_esp32s3/tag_esp32s3.ino` lên ESP32-S3 (`COM3`, `ENABLE_MQTT=1`, WiFi `6-P402`, Broker `192.168.110.149:1883`, `WIFI_PS_MIN_MODEM`, `ESP_COEX_PREFER_BALANCE`, hỗ trợ `seq` + RTT ping-pong trên `ips/tag/ack`).
- [x] Hoàn thiện firmware `firmware/anchor_esp32/anchor_esp32.ino` và nạp đủ 3 Anchor:
  - `A1` (`ANCHOR_INDEX=1`, MAC `38:3e:51:c2:42:d8`)
  - `A2` (`ANCHOR_INDEX=2`, MAC `38:3e:51:c1:54:70`)
  - `A3` (`ANCHOR_INDEX=3`, MAC `38:3e:51:c1:47:40`)
- [x] Đo kiểm hiệu năng BLE + MQTT thực tế với `A1`, `A2` và Tag S3 qua `tools/measure_mqtt_latency.py --samples 100`:
  - Tỷ lệ null BLE: `A1 = 2.0%` (`1.53` gói/200ms), `A2 = 8.0%` (`1.20` gói/200ms).
  - Độ trễ MQTT: `RTT Mean = 39.61 ms` (`1-way = 19.80 ms`), `Δt Mean = 199.73 ms`, `Jitter = 13.90 ms`, **0/100** mất gói MQTT, ước lượng E2E `~258.8 ms`.

### 3. Mặt bằng phòng thực tế, Ràng buộc vật cản & Dashboard
- [x] Chuẩn hóa hình học mặt bằng phòng `5.32 m × 3.28 m` theo bản vẽ đo đạc thực tế trong `config.py`:
  - Tọa độ 3 Anchor: `A1(0.0, 0.0)`, `A2(0.0, 3.28)`, `A3(3.89, 0.0)` — góc trên-trái trong WC (dự phòng `A4(3.23, 0.0)`).
  - Vùng cấm đi (`OBSTACLES`): `Tủ`, `Tủ lạnh`, `Khe tủ lạnh`, `Tủ bếp`, `Hộp KT`, và các đoạn `Tường WC` (`WC_ZONE`, `WC_DOOR`).
  - 12 tâm `ZONE_CENTERS` hợp lệ + `WALK_WAYPOINTS` + hàm `is_walkable()`, `project_to_walkable()`, `get_region_name()`.
- [x] Đồng bộ hình học & ràng buộc không gian cho các module cốt lõi:
  - `core/localizer.py`: `DirectCoordinateLocalizer.predict_step()` gọi `config.project_to_walkable()`.
  - `tools/mock_anchor_publisher.py`: mô phỏng đi bộ dọc `config.WALK_WAYPOINTS`.
  - `evaluate.py`: benchmark trên tập hợp lệ & vẽ `OBSTACLES` + `WC_ZONE` lên biểu đồ heatmap/quỹ đạo.
- [x] Xây dựng lại Dashboard `run_gui.py` (giao diện ngang `1220 × 680`, tỷ lệ `1:1`):
  - Hiển thị đầy đủ mặt bằng, vật cản tô sọc/màu, cánh cửa WC, phím tắt `[D]` kích thước, `[Z]` 12 Zones, `[C]` vòng tròn RF, `[R]` reset stats, `[ESC]` thoát.
  - Đã xử lý lỗi đứng lúc khởi động: gỡ import nặng top-level, nạp model qua daemon thread, dùng `CallbackAPIVersion.VERSION2`, kết nối `127.0.0.1:1883` -> mở cửa sổ / chụp snapshot trong `~0.38s` và kết nối MQTT thành công.
  - Đã kiểm tra trực quan ảnh chụp giao diện tại `reports/dashboard_preview.png`.
- [x] Dọn dẹp các file Kalman/giả lập tạm cũ và giữ bộ công cụ chính (`data_collector.py`, `main_server.py`, `core/localizer.py`, `tools/analyze_calibration.py`, `tools/measure_mqtt_latency.py`, `tools/mock_anchor_publisher.py`, `evaluate.py`).

---

## PHẦN 2 — NHỮNG VIỆC CẦN LÀM TIẾP THEO (THEO THỨ TỰ)

### Giai đoạn A — Hoàn thiện phần cứng & Lắp đặt
- [x] **Nạp firmware cho Anchor thứ 3 (`A3`):** Đã đổi `#define ANCHOR_INDEX 3` và nạp thành công qua `COM4` (MAC `38:3e:51:c1:47:40`, xác nhận `[A3] Tx: +9 dBm`).
- [x] **Kiểm tra độ ổn định đủ cả 3 Anchor + 1 Tag:** Đã thu 200 khung tĩnh (`A1 null=11.0%`, `A2 null=11.0%`, `A3 null=8.0%`) và hiệu chỉnh bộ lọc Kalman 1D từng kênh (`core/kalman1d.py` + `config.KALMAN_PARAMS`: `A1 R=4.0/Q=0.3`, `A2 R=19.78/Q=1.0`, `A3 R=49.59/Q=0.5`, giảm phương sai nhiễu `89.4%–93.0%`).
  ```powershell
  .\.venv\Scripts\python.exe tools\measure_mqtt_latency.py --samples 100
  .\.venv\Scripts\python.exe run_gui.py
  ```
- [x] **Gắn cố định 3 Anchor lên tường thực tế** tại `A1(0.0, 0.0)`, `A2(0.0, 3.28)`, `A3(3.89, 0.0)` trong WC (đã hoàn tất lắp & thu 1.200 mẫu thật).
- [ ] *(Tùy chọn nếu sóng vào WC/hành lang bị che khuất nặng)* Đánh giá độ suy hao xuyên tường WC; cân nhắc bổ sung Anchor 4 tại `(3.23, 0.0)` ở mép tủ phòng chính.

### Giai đoạn B — Hiệu chỉnh RF & Đo nhiễu thực địa
- [x] **Thu dữ liệu đo nhiễu tĩnh & Path Loss:** Đã thu 200 khung tĩnh qua `tools/calibrate_kalman1d.py` → `data/noise_calibration.csv` + `data/kalman_static_raw.csv`.
- [x] **Phân tích hệ số suy hao & phương sai nhiễu `R`:** Đã chạy `tools/analyze_calibration.py` trên dữ liệu thật: `RSSI_AT_1M = -58.98 dBm`, `n = 2.04` (`A1 R=4.0/Q=0.3`, `A2 R=19.78/Q=1.0`, `A3 R=49.59/Q=0.5`).
- [x] **Cập nhật tham số RF thực đo vào `config.py`** (`RSSI_AT_1M = -59.0`, `PATH_LOSS_EXPONENT = 2.04`, `KALMAN_PARAMS`).

### Giai đoạn C — Thu thập tập dữ liệu thực tế (Fingerprinting)
- [x] **Chuẩn hóa tương thích MQTT:** Đã đồng bộ `127.0.0.1` + `CallbackAPIVersion.VERSION2` cho `run_gui.py` và `data_collector.py`.
- [x] **Thu dữ liệu Train tại 12 `ZONE_CENTERS`:** Đã thu đủ `1.200` mẫu (`12 Zones × 100 mẫu`, `0` null) vào `data/fingerprint_dataset.csv` (đã sửa đồng bộ hoán vị nhãn `1↔3, 2↔6, 5↔7`, `r = -0.4272`, `Raw+RF Mean = 0.772 m`). *(Có thể bổ sung thêm điểm tự do ở cửa WC/hành lang nếu cần).*
- [ ] **Thu thêm tập Test di chuyển thực tế (Walk Test):** Chạy `.\.venv\Scripts\python.exe tools\record_walk_test.py` ghi lại 1 lượt đi bộ thật (~45–60s) từ `Z0 -> Z2 -> Z5 -> Z9 -> Z10 -> Z9 -> Z11 (WC) -> ... -> Z0` vào `data/walk_test.csv` rồi chạy lại `evaluate.py` để lấy số liệu động ngoài tập Train.

### Giai đoạn D — Huấn luyện, Đánh giá & Tối ưu thuật toán
- [x] **Chạy benchmark & huấn luyện mô hình Direct ML trên dữ liệu thật:** Đã benchmark 32 tổ hợp trên 1.200 mẫu thật qua `evaluate.py` (`RF-raw-W3` tốt nhất: `Mean=0.535m, P90=1.267m`) và xuất `models/direct_regressor.joblib` + `models/hybrid_localizer.joblib`.
- [x] **Triển khai chiến lược Hồi quy + HMM ràng buộc bản đồ (`M1–M5`):** Đã hoàn tất [PLAN_HMM_STRATEGY.md](PLAN_HMM_STRATEGY.md) (`M1–M5`), Ablation 4 mô hình trên dữ liệu thật đạt **`Mean = 0.562m | P90 = 1.099m | Region = 91.7% | WallCross = 1.8% | Latency = 5.66ms`**, sẵn sàng `[H]` Heatmap & `[M]` so sánh live trên `run_gui.py`. *(Còn `M6`: tinh chỉnh sau khi có `data/walk_test.csv` và cập nhật báo cáo).*

### Giai đoạn E — Kiểm thử Live Demo & Hoàn thiện Báo cáo
- [ ] **Chạy kiểm thử Live toàn hệ thống trên Dashboard:** Khởi chạy `run_gui.py` khi đã có `models/direct_regressor.joblib`, đi kiểm tra thực tế từng khu vực (Phòng chính, Hành lang bếp, WC) và đối chiếu KPI:
  - Sai số định vị trung bình đạt mục tiêu (`1–3 m` hoặc tốt hơn).
  - Độ trễ phản hồi `< 500 ms`.
  - Điểm Tag hiển thị mượt, không nhảy xuyên qua `Tủ`, `Tủ lạnh`, `Tủ bếp`, `Hộp KT`.
- [ ] **Dọn thư mục firmware cũ (nếu không còn dùng):** Xem xét xóa hoặc lưu trữ `firmware/esp32_ble_receiver/` và `firmware/esp32_ble_transmitter/` sau khi đã chốt kiến trúc đảo vai.
- [ ] **Cập nhật tài liệu báo cáo & slide thuyết trình:** Cập nhật `BAO_CAO_WORKFLOW_NANG_CAP.md` và `28_10_2026_Nhóm 13.pptx` cho khớp với kiến trúc thực tế (đảo vai Anchor phát / Tag thu, mặt bằng phòng `5.32m × 3.28m` kèm vật cản, bảng kết quả đo thực địa và ảnh chụp từ `reports/`).

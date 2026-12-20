# BLE RSSI Indoor Localization — Phiên bản 6 Zone (ML Ensemble + Chốt tâm Zone)

Hệ thống định vị trong nhà bằng **BLE RSSI (3 Anchor ESP32 + 1 Tag ESP32-S3)** trên mặt bằng thực tế `5.32 m × 3.28 m`, phân loại **6 Zone** chốt cứng tâm Zone bằng **ML Soft-Voting Ensemble (`RF + ET + SVM`) + 14 đặc trưng `EnvDiff-14` (`rssi_max` on-chip) + Ma trận chuyển `6×6`**.

## 1. Kiến trúc phần cứng & Bố cục 6 Zone
- **3 Anchor ESP32 DevKit V1** phát iBeacon đồng bộ **`+3 dBm`**, chu kỳ quảng bá lệch pha chống đụng gói:
  - `A1 (5.32, 2.68)`: Cuối hành lang bếp, cạnh cửa ra vào & tủ bếp (`25–33 ms`)
  - `A2 (0.00, 3.28)`: Góc dưới-trái phòng chính (`29–37 ms`)
  - `A3 (0.00, 0.00)`: Góc trên-trái phòng chính (`31–41 ms`)
- **1 Tag ESP32-S3** quét BLE (`ESP_COEX_PREFER_BT`, MQTT 1 chiều, `SCAN_DURATION_MS = 5 phút`) và lọc thống kê on-chip mỗi **`400 ms` (`2.5 Hz`)** xuất `rssi` (Median), `rssi_max` (Upper-Envelope), `rssi_iqr` (p75–p25), `counts` lên topic `ips/tag/rssi`.
- **6 Zone đi lại được** (`config.ZONE6_RECTS`):
  - `Z0`: Phòng chính — Trên-Trái (gần `A3`)
  - `Z1`: Phòng chính — Trên-Phải (cạnh Tủ)
  - `Z2`: Phòng chính — Dưới-Trái (gần `A2`)
  - `Z3`: Phòng chính — Dưới-Phải (lối ra hành lang)
  - `Z4`: Hành lang Bếp & Cửa ra vào (gần `A1`)
  - `Z5`: Phòng tắm / WC

## 2. Cấu trúc thư mục
```text
indoor localization/
├── config.py                     # Mặt bằng 5.32×3.28m, vật cản, tọa độ 3 Anchor & 6 Zone
├── run_gui.py                    # Dashboard trực quan 6 Zone (Pygame + MQTT live)
├── main_server.py                # CLI giám sát RSSI thô & phương sai từ MQTT
├── core/
│   ├── __init__.py
│   ├── zone6_ml.py               # Bộ phân loại chính: Ensemble (RF+ET+SVM) + EnvDiff-14 + 6×6 HMM
│   └── zone6_hmm.py              # Baseline đối chiếu: Fingerprint (rssi_max) + 6×6 HMM
├── data/
│   └── rf_6zones.csv             # Dữ liệu chuẩn 6 Zone (+3 dBm / 400ms on-chip stats)
├── firmware/
│   ├── anchor_esp32/             # Firmware phát iBeacon +3 dBm lệch pha cho 3 Anchor
│   └── tag_esp32s3/              # Firmware quét BLE & thống kê on-chip 400ms cho Tag
└── tools/
    ├── collect_6zones.py         # Thu dữ liệu 6 Zone, Live Monitor, Walk-Test & 5-Fold CV
    ├── test_zone6.py             # Kiểm thử & benchmark bộ định vị 6 Zone
    ├── mock_anchor_publisher.py  # Giả lập Tag gửi MQTT chuẩn format 400ms
    └── mosquitto_lan.conf        # Cấu hình MQTT Broker LAN
```

## 3. Quy trình sử dụng

### Bước 1: Thu dữ liệu 6 Zone (`150` khung ≈ `60 giây` / Zone ở `400 ms`)
```powershell
.\.venv\Scripts\python.exe tools\collect_6zones.py
```
- Chọn `[1]` để thu mới toàn bộ 6 Zone vào `data/rf_6zones.csv`.
- Chọn `[2]` để đo cập nhật lại lẻ 1–2 Zone nếu cần.
- Chọn `[3]` để xem báo cáo ma trận tách sóng `6×6` trên `rssi_max` và benchmark 5-Fold Block CV.
- Chọn `[4]` để xem Live Monitor (`cur / med / σ / cnt / null%`).
- Chọn `[5]` để ghi bài đi bộ thực tế vào `data/walk_6zones.csv` (ML sẽ tự gộp thêm khi train).

### Bước 2: Chạy Dashboard định vị live
```powershell
.\.venv\Scripts\python.exe run_gui.py
```
- Phím tắt trong cửa sổ: **`[V]`** đổi nóng `ml / fingerprint`, **`[Z]`** bật/tắt 6 Zone, **`[H]`** heatmap, **`[C]`** vòng RF, **`[R]`** reset, **`[ESC]`** thoát.

### Bước 3: Chạy kiểm thử tự động
```powershell
.\.venv\Scripts\python.exe tools\test_zone6.py
```

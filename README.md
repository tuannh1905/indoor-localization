# HỆ THỐNG ĐỊNH VỊ TRONG NHÀ (IPS) BLE RSSI - HỒI QUY TRỰC TIẾP & HMM
**Đồ án Hệ thống Nhúng & Định vị Trong nhà - Nhóm 13**

> 📄 **Tài liệu Báo cáo Thiết kế Tổng thể:** [BAO_CAO_WORKFLOW_NANG_CAP.md](file:///d:/Project/indoor%20localization/BAO_CAO_WORKFLOW_NANG_CAP.md).
> *(Kiến trúc phần cứng chuẩn: **3 Anchor ESP32 DevKit V1 PHÁT iBeacon cố định** → **1 Node Tag ESP32-S3 THU & gom mảng `[A1, A2, A3]`** gửi qua Serial hoặc WiFi/MQTT về Server xử lý.)*

---

## 1. Cấu trúc Thư mục Dự án Hiện tại

```text
d:\Project\indoor localization\
├── config.py                     # Cấu hình phòng, vị trí Anchor, MQTT (ips/tag/rssi)
├── core/
│   ├── localizer.py              # Khung Hồi quy Trực tiếp Tọa độ (KNN, RF, MLP, SVR + Preprocessors + Sliding Window)
│   ├── ml_model.py               # Mô hình phân loại Zone (GNB / Softmax KNN)
│   └── hmm_filter.py             # Bộ lọc HMM Forward Recursive Filter
├── tools/
│   ├── mock_anchor_publisher.py  # Giả lập Tag ESP32-S3 phát JSON [A1, A2, A3] lên MQTT
│   └── analyze_calibration.py    # Phân tích phương sai nhiễu R, hồi quy Path Loss & vẽ biểu đồ
├── firmware/
│   ├── tag_esp32s3/              # Tag ESP32-S3 (THU BLE iBeacon, gom mảng [A1, A2, A3] mỗi 200ms)
│   ├── anchor_esp32/             # 3 Anchor ESP32 DevKit V1 (PHÁT iBeacon +9 dBm, Minor = 1/2/3, 100ms)
│   ├── esp32_ble_transmitter/    # Firmware test phát BLE cho ESP32 thường
│   └── esp32_ble_receiver/       # Firmware test thu BLE & đo phương sai nhiễu R trên Serial
├── data_collector.py             # Thu mẫu 3 chế độ: Đo nhiễu R / 12 Zones / Tọa độ (x, y) tự do
├── evaluate.py                   # Benchmark các tổ hợp mô hình & xuất biểu đồ CDF / Heatmap / Quỹ đạo
├── main_server.py                # Server giám sát MQTT & in Mean / Std / Variance R theo thời gian thực
├── run_gui.py                    # Dashboard Pygame theo dõi trạng thái Anchor và thống kê nhiễu RSSI
└── requirements.txt              # Các thư viện Python cần thiết
```

---

## 2. Cài đặt Môi trường Python

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 3. Chạy Thử nghiệm Ngay (Không cần Phần cứng)

1. **Chạy benchmark & xuất biểu đồ cho nhánh Hồi quy Trực tiếp Tọa độ:**
   ```powershell
   .\.venv\Scripts\python.exe evaluate.py --synthetic-demo
   ```
   Kết quả biểu đồ được lưu tại `reports/` (`cdf_error.png`, `spatial_error_heatmap.png`, `trajectory_comparison.png`).

2. **Kiểm thử phân tích phương sai nhiễu & Path Loss:**
   ```powershell
   .\.venv\Scripts\python.exe tools/analyze_calibration.py --demo
   ```

3. **Kiểm thử giả lập gói tin MQTT từ Tag ESP32-S3:**
   ```powershell
   .\.venv\Scripts\python.exe tools/mock_anchor_publisher.py --dry-run --steps 5
   ```

---

## 4. Quy trình Triển khai Phần cứng & Thu thập Dữ liệu Thực tế

1. **Nạp Firmware ESP32 (Chuẩn ESP32 Core v4.0.0):**
   - **Tag ESP32-S3 (THU):** Mở [tag_esp32s3.ino](file:///d:/Project/indoor%20localization/firmware/tag_esp32s3/tag_esp32s3.ino), chọn board `ESP32S3 Dev Module`. Mặc định xuất JSON `[A1, A2, A3]` qua Serial (`115200` baud). Khi truyền không dây, cài `PubSubClient`, điền WiFi/IP Broker và đặt `#define ENABLE_MQTT 1`.
   - **3 Anchor ESP32 DevKit V1 (PHÁT):** Mở [anchor_esp32.ino](file:///d:/Project/indoor%20localization/firmware/anchor_esp32/anchor_esp32.ino), chọn board `ESP32 Dev Module`, lần lượt đổi `#define ANCHOR_INDEX` thành `1`, `2`, `3` rồi nạp cho 3 mạch (không cần WiFi/MQTT).
2. **Đo nhiễu thực tế & Thu dữ liệu tọa độ `(x, y)`:**
   ```powershell
   .\.venv\Scripts\python.exe data_collector.py
   ```
   - Chế độ `[1]`: Thu `data/noise_calibration.csv` tại các mốc tĩnh để tính phương sai `R = σ²`.
   - Chế độ `[2]` / `[3]`: Thu `data/fingerprint_dataset.csv` kèm cột `x, y` theo tâm 12 Zones hoặc tọa độ tự do.
3. **Phân tích dữ liệu thật & Train/Đánh giá mô hình:**
   ```powershell
   .\.venv\Scripts\python.exe tools/analyze_calibration.py
   .\.venv\Scripts\python.exe evaluate.py
   ```

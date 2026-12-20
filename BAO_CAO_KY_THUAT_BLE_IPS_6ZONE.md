# BÁO CÁO KỸ THUẬT CHI TIẾT
## HỆ THỐNG ĐỊNH VỊ TRONG NHÀ BLE RSSI — KIẾN TRÚC 6 ZONE CHỐT TÂM BẰNG RANDOM FOREST (150 CÂY, 6 ĐẶC TRƯNG `EnvP75-6`) & MA TRẬN CHUYỂN TRẠNG THÁI `6×6`

- **Phạm vi triển khai:** Mặt bằng phòng thực tế `5.32 m × 3.28 m` (`17.45 m²`) gồm Phòng chính, Hành lang Bếp và Phòng tắm / WC (có tường ngăn gạch, tủ quần áo, tủ lạnh, tủ bếp, hộp kỹ thuật).
- **Kho mã nguồn:** [https://github.com/tuannh1905/indoor-localization](https://github.com/tuannh1905/indoor-localization)
- **Ngày hoàn thiện báo cáo:** 20/12/2026

---

## 1. Tổng quan bài toán & Động lực thiết kế

### 1.1. Thách thức vật lý của BLE RSSI trong nhà
Định vị trong nhà bằng cường độ tín hiệu thu BLE (`RSSI`, băng tần `2.4 GHz`, bước sóng $\lambda \approx 12.5\text{ cm}$) chịu 4 nguồn nhiễu vật lý lớn:
1. **Suy hao đa đường (Multipath Fading):** Sóng phản xạ từ tường, trần, tủ và thiết bị kim loại giao thoa phá hủy tạo ra các gai tụt đột biến `-12` đến `-25 dB`.
2. **Lệch độ lợi giữa 3 kênh quảng bá BLE (Channel 37, 38, 39):** Cùng một vị trí nhưng 3 kênh có thể chênh nhau `5–15 dB`.
3. **Hiệu ứng che chắn cơ thể người (Body Shadowing):** Cơ thể người chứa ~70% nước hấp thụ mạnh sóng `2.4 GHz`; chỉ cần xoay lưng lại Anchor làm tín hiệu suy giảm `8–12 dB`.
4. **Xung đột anten Wi-Fi / BLE (Coexistence) trên ESP32-S3:** Tag vừa quét BLE vừa truyền MQTT qua Wi-Fi trên chung 1 anten `2.4 GHz`.

### 1.2. Quá trình tiến hóa kiến trúc & Quyết định thiết kế cốt lõi

| Giai đoạn | Phương án thử nghiệm | Hạn chế thực tế gặp phải | Quyết định cải tiến |
| :--- | :--- | :--- | :--- |
| **V1** | 13 Zone / 323 đỉnh + LDPL / Grid HMM | Độ phân giải lưới (`< 0.5 m`) mịn hơn độ phân giải vật lý BLE (`1.5–2.0 m`), quá nhiều tham số, vị trí nhảy giật. | Chấp nhận giảm độ phân giải không gian xuống **6 Zone** phù hợp thực tế vật lý BLE. |
| **V2** | Hồi quy tọa độ `(x, y)` & LDPL chiều ngược + Trilateration lặp | Sai số `6 dB` bị hàm mũ khuếch đại lệch khoảng cách gấp đôi; tường WC thổi khoảng cách lên `11–13 m` (`Acc = 53.7–61.6%`, `Z1` chỉ đạt `2–6%`). | **Loại bỏ hoàn toàn mô hình vật lý LDPL và hồi quy tọa độ chi tiết**; chuyển sang **phân loại 6 Zone chốt cứng tại tâm Zone** bằng ML. |
| **V3** | Ensemble 3 mô hình (`RF+ET+SVM`) + `14` đặc trưng (`med` + `p75`) | Phân tích tương quan cho thấy `6` cột `med_*` trùng lặp tới `r = 0.950–0.986` với `p75_*` và nhiễu hơn; xếp chồng 3 mô hình phức tạp không cần thiết. | Rút gọn còn **`RandomForest` (150 cây) + `6` đặc trưng `EnvP75-6`**: **vượt độ chính xác (`81.0%` vs `80.7%`), kháng dịch `±3 dB` tốt nhất (`69.6%`)**, nhanh và dễ bảo vệ. |

---

## 2. Kiến trúc tổng thể hệ thống

Hệ thống áp dụng **kiến trúc Tag thu chủ động (Inverted Architecture)**: 3 Anchor chỉ phát BLE iBeacon (không cần Wi-Fi), 1 Tag ESP32-S3 quét đồng thời 3 Anchor, lọc thống kê trực tiếp trên vi điều khiển rồi đẩy 1 gói JSON duy nhất qua MQTT 1 chiều về máy chủ PC xử lý và hiển thị thời gian thực.

```mermaid
flowchart LR
    subgraph HW["Tầng Phần cứng RF (2.4 GHz)"]
        A1["Anchor A1 (ESP32)<br/>+3 dBm | 25-33ms<br/>(5.32, 2.68)"]
        A2["Anchor A2 (ESP32)<br/>+3 dBm | 29-37ms<br/>(0.00, 3.28)"]
        A3["Anchor A3 (ESP32)<br/>+3 dBm | 31-41ms<br/>(0.00, 0.00)"]
        TAG["Tag ESP32-S3<br/>BLE Scan (PREFER_BT)<br/>On-chip 400ms: Med / Max / IQR"]
        A1 -- "iBeacon Minor=1" --> TAG
        A2 -- "iBeacon Minor=2" --> TAG
        A3 -- "iBeacon Minor=3" --> TAG
    end

    subgraph NET["Truyền thông 1 chiều"]
        MQTT["Mosquitto MQTT Broker<br/>Topic: ips/tag/rssi (2.5 Hz)<br/>(Tắt ACK ping-pong)"]
    end

    subgraph PC["Tầng Xử lý Định vị 6 Zone (PC Python)"]
        FE["Trích xuất 6 đặc trưng (EnvP75-6)<br/>rssi_max on-chip | W=5 (2.0s)<br/>Missing-Floor (-92 dBm)"]
        RF["RandomForest (150 cây)<br/>Bagging Ensemble gọn nhẹ<br/>max_depth=10, min_leaf=3"]
        HMM["Bộ lọc Ma trận 6×6 đối xứng<br/>+ Hysteresis (confirm=2, margin=0.12)"]
        GUI["Pygame Dashboard 1:1<br/>Chốt cứng tâm Zone + Heatmap"]
        FE --> RF --> HMM --> GUI
    end

    TAG -- "Wi-Fi JSON 1 chiều" --> MQTT --> FE
```

---

## 3. Thiết kế Không gian 6 Zone & Bố trí Phần cứng

### 3.1. Mặt bằng thực tế (`5.32 m × 3.28 m`) và 4 mạch ESP32 đồng bộ
| Node | Vi điều khiển & Địa chỉ MAC | Tọa độ `(x, y)` | Vị trí lắp đặt thực tế | Cấu hình RF |
| :--- | :--- | :---: | :--- | :--- |
| **Anchor `A1`** | ESP32-D0WD-V3 (`38:3e:51:c2:42:d8`) | `(5.32, 2.68)` | Cuối hành lang bếp, cạnh cửa ra vào & tủ bếp | `+3 dBm`, `25–33 ms` |
| **Anchor `A2`** | ESP32-D0WD-V3 (`38:3e:51:c1:54:70`) | `(0.00, 3.28)` | Góc dưới-trái phòng chính | `+3 dBm`, `29–37 ms` |
| **Anchor `A3`** | ESP32-D0WD-V3 (`38:3e:51:c1:47:40`) | `(0.00, 0.00)` | Góc trên-trái phòng chính | `+3 dBm`, `31–41 ms` |
| **Tag `TAG_S3`** | ESP32-S3 QFN56 (`14:c1:9f:ce:60:50`) | Di động | Cầm tay trước ngực (~1.0–1.2 m) | `400 ms (2.5 Hz)`, `PREFER_BT` |

### 3.2. Phân hoạch 6 Zone & Đồ thị liên thông (`config.py`)
| Zone ID | Vùng `[x, y, w, h]` (m) | Tâm cố định `(x, y)` | Tên khu vực chức năng | Zone kề hợp lệ |
| :---: | :---: | :---: | :--- | :---: |
| **`Z0`** | `[0.00, 0.00, 1.62, 1.64]` | `(0.81, 0.82)` | Phòng chính — Trên-Trái (gần `A3`) | `Z1, Z2, Z3` |
| **`Z1`** | `[1.62, 0.00, 1.61, 1.64]` | `(2.42, 0.82)` | Phòng chính — Trên-Phải (cạnh Tủ) | `Z0, Z2, Z3` |
| **`Z2`** | `[0.00, 1.64, 1.62, 1.64]` | `(0.81, 2.46)` | Phòng chính — Dưới-Trái (gần `A2`) | `Z0, Z1, Z3` |
| **`Z3`** | `[1.62, 1.64, 1.61, 1.64]` | `(2.42, 2.46)` | Phòng chính — Dưới-Phải (lối hành lang) | `Z0, Z1, Z2, Z4` |
| **`Z4`** | `[3.23, 2.05, 2.09, 0.63]` | `(4.28, 2.36)` | Hành lang Bếp & Cửa ra vào (gần `A1`) | `Z3, Z5` |
| **`Z5`** | `[3.89, 0.00, 1.22, 1.91]` | `(4.45, 1.05)` | Phòng tắm / WC (tường gạch kín) | `Z4` *(chỉ qua cửa WC)* |

---

## 4. Tối ưu hóa Firmware Phần cứng (ESP32 Arduino Core v4.0.0)

### 4.1. Firmware Anchor (`firmware/anchor_esp32/anchor_esp32.ino`)
- **Hạ công suất phát `+9 dBm → +3 dBm` đồng bộ cả 3 mạch (`MEASURED_POWER_1M = -62`):** Cắt mạnh sóng phản xạ đa đường trong phòng `17.45 m²`, tạo độ dốc tín hiệu rõ giữa các Zone.
- **Lệch pha chu kỳ quảng bá theo cặp số nguyên tố cùng nhau:** `A1 (25–33 ms)`, `A2 (29–37 ms)`, `A3 (31–41 ms)` ở chế độ `ConnectableScannable (ADV_IND)` để chống đụng gói đồng pha.

### 4.2. Firmware Tag ESP32-S3 (`firmware/tag_esp32s3/tag_esp32s3.ino`)
- **Ưu tiên anten BLE (`ESP_COEX_PREFER_BT`) + Tắt MQTT ACK ping-pong (`ENABLE_RTT_ACK = 0`):** Cắt một nửa lưu lượng Wi-Fi trên chung anten `2.4 GHz`, nâng cửa sổ quét lên `42/50 ms`.
- **Cửa sổ `400 ms` (`2.5 Hz`) + Thống kê on-chip bằng mảng tĩnh `72 byte` (`int8_t rssiSamples[3][24]`):** Xuất đồng thời `rssi` (Median), **`rssi_max` (Upper-Envelope)**, `rssi_iqr` (`p75 - p25`) và `counts`.
- **Tăng `SCAN_DURATION_MS` lên `300 s` (5 phút) & Buffer JSON tĩnh `char payload[512]`:** Loại bỏ đơ quét chu kỳ 30 giây và chống phân mảnh RAM Heap.

### 4.3. Hiệu quả trước và sau tối ưu phần cứng
| Chỉ số đo thực tế | Firmware cũ (`200 ms`, `+9 dBm`) | Firmware mới (`400 ms`, `+3 dBm`) | Mức cải thiện |
| :--- | :---: | :---: | :--- |
| **Tỷ lệ mất gói `NULL` toàn tập** | `6.0% – 26.7%` (TB ~`13%`) | **`0.11% (A1) / 0.22% (A2) / 0.78% (A3)`** | **Giảm 20–30 lần** |
| **Số gói BLE / cửa sổ / Anchor** | `1.3 – 1.8` gói | **`3.3 – 4.5` gói** (tĩnh `4–8` gói) | Phủ đủ 3 kênh 37/38/39 |
| **Độ lệch chuẩn tín hiệu tĩnh (Serial)** | `6.5 – 9.0 dB` | **`0.4 – 1.4 dB`** trên `rssi_max` | **Giảm nhiễu 5–10×** |
| **Đơ quét chu kỳ 30s (`max dt`)** | `2.66 – 7.71 s` thường xuyên | **`0.51 – 0.64 s`** (`Z0, Z1, Z2`) | Triệt tiêu kẹt khung |

---

## 5. Thiết kế 6 Đặc trưng (`EnvP75-6`) & Thuật toán `RandomForest + HMM 6×6`

### 5.1. Cơ sở khoa học của việc rút gọn từ `14` xuống `6` đặc trưng
Phân tích ma trận tương quan trên tập dữ liệu thực đo chứng minh toàn bộ 6 đặc trưng trung vị (`med_*`) có tương quan rất cao với nhóm phân vị trên `p75_*` (`r = 0.950 – 0.986`), trong khi chất lượng phân loại của nhóm `med_*` thấp hơn hẳn (`73.7%` so với `81.4%` của `p75_*`). Do đó, việc loại bỏ hoàn toàn nhóm `med_*` giúp tránh loãng nút chia trong `RandomForest`, đồng thời loại bỏ 2 đặc trưng tổ hợp bậc 2 (`room_mean`, `dom_margin`) giúp đạt **độ bền dịch mức `±3 dB` cao nhất (`69.6%`)** với cấu trúc tối giản nhất!

Từ chuỗi **`rssi_max` on-chip** qua cửa sổ trượt **`W = 5` khung (`2.0 s` ở `400 ms`)** kết hợp cơ chế **Missing-Floor (`-92.0 dBm` sau `>= 2` khung `NULL` liên tiếp)**, tính phân vị trên $p_k = P_{75}(B_k)$ cho từng Anchor $k \in \{1, 2, 3\}$ để tạo vector **6 đặc trưng `EnvP75-6`**:

$$\mathbf{x}_t = \big[\;\underbrace{p_1,\; p_2,\; p_3}_{\text{Mức đỉnh tuyệt đối } (3)},\;\underbrace{p_1 - p_2,\; p_1 - p_3,\; p_2 - p_3}_{\text{Hiệu cặp tương đối kháng dịch mức } (3)}\;\big] \in \mathbb{R}^{6}$$

- **3 đặc trưng mức đỉnh tuyệt đối (`p75_A1`, `p75_A2`, `p75_A3`):** Bám sát tia trực tiếp (LOS/dominant path), cắt sạch các gai tụt đa đường và tách mạnh các vùng suy hao tường (như Phòng tắm `Z5` bị tường gạch chắn).
- **3 đặc trưng hiệu cặp tương đối (`p75_A1-A2`, `p75_A1-A3`, `p75_A2-A3`):** Bất biến khi toàn bộ 3 Anchor cùng dịch mức $\Delta\text{ dB}$ do thay đổi cách cầm Tag hoặc xoay người (giúp độ bền `±3 dB` tăng `+4.8%` so với chỉ dùng 3 đặc trưng `p75` thô), đồng thời cho phép cây quyết định thực hiện các nhát cắt chéo sắc nét.

### 5.2. Bộ phân loại `RandomForest` (150 cây) & Ma trận chuyển `6×6`
- **Tầng phân loại (Bagging Ensemble gọn nhẹ):** Sử dụng duy nhất **`RandomForestClassifier`** (`150` cây, `max_depth = 10`, `min_samples_leaf = 3`). Bản thân RandomForest đã là một thuật toán Ensemble Learning mạnh, không cần chuẩn hóa `StandardScaler` hay xếp chồng thêm `ExtraTrees + SVM`.
- **Làm dịu xác suất phát xạ:** $L_t(z) = \big(\max(10^{-4},\; P_{\text{RF}}(z \mid \mathbf{x}_t))\big)^{0.65}$.
- **Lọc thời gian Forward HMM `6×6` đối xứng (Metropolis–Hastings, `stay_prob = 0.72`, $\epsilon = 0.01$):** Cấm nhảy xuyên tường từ Phòng chính (`Z0..Z3`) sang Phòng tắm (`Z5`) ($A_{z,5} = 0.0017$):

$$A = \begin{bmatrix}
0.7376 & 0.0941 & 0.0941 & 0.0710 & 0.0017 & 0.0017 \\
0.0941 & 0.7376 & 0.0941 & 0.0710 & 0.0017 & 0.0017 \\
0.0941 & 0.0941 & 0.7376 & 0.0710 & 0.0017 & 0.0017 \\
0.0710 & 0.0710 & 0.0710 & 0.7145 & 0.0710 & 0.0017 \\
0.0017 & 0.0017 & 0.0017 & 0.0710 & 0.7838 & 0.1403 \\
0.0017 & 0.0017 & 0.0017 & 0.0017 & 0.1403 & 0.8531
\end{bmatrix}$$

$$\mathbf{b}_t^- = (A^T)^k \mathbf{b}_{t-1}, \qquad \mathbf{b}_t(z) = \frac{b_t^-(z) L_t(z)}{\sum_{j=0}^5 b_t^-(j) L_t(j)}, \qquad k = \text{clip}\!\left(\text{round}\!\left(\frac{\Delta t}{0.40}\right), 1, 8\right)$$

- **Hysteresis (`confirm = 2`, `margin = 0.12`, chuyển nhanh nếu dẫn `>= 0.35`)** khóa nhãn ổn định và chốt cứng tọa độ tại đúng tâm `ZONE6_CENTERS[zone_id]`.

---

## 6. Kết quả thực nghiệm & Nghiên cứu đối chứng (`5-Fold Contiguous Block CV`)

### 6.1. So sánh rút gọn mô hình & đặc trưng (`14F → 3F`)
Đánh giá không rò rỉ dữ liệu thời gian trên `900` mẫu di chuyển chậm liên tục ([rf_6zones.csv](file:///d:/Project/indoor%20localization/data/rf_6zones.csv)), kèm kiểm định độ bền khi dịch mức chung **`±3 dB`**:

| Cấu hình (Mô hình + Đặc trưng) | Số cột | Acc (5-Fold) | Macro-F1 | Độ bền `±3 dB` | Z0 / Z1 / Z2 / Z3 / Z4 / Z5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LDPL chiều ngược + Trilateration *(đã loại)* | 3 | `59.2%` | — | — | 80 / 3 / 48 / 57 / 68 / 100 |
| `Fingerprint` (`rssi_max`, `W=5`) | 3 | `61.3%` | — | — | 77 / 27 / 25 / 80 / 69 / 89 |
| `ML cũ` (`old15 + ChipMax`, `ET W=3`) | 15 | `71.1%` | — | — | 72 / 71 / 47 / 80 / 69 / 87 |
| `RandomForest` — `3F` (chỉ `p75` thô) | 3 | `80.2%` | `80.0%` | `64.8%` | 71 / 81 / 57 / 85 / 91 / 95 |
| `Ensemble (RF+ET+SVM)` — `14F` | 14 | `80.7%` | `80.5%` | `67.4%` | 73 / 89 / 59 / 83 / 85 / 95 |
| **`RandomForest (150 cây)` — `6F (EnvP75-6)` (Chốt)** | **6** | **`81.0%`** | **`80.8%`** | **`69.6%`** | **71 / 91 / 62 / 83 / 85 / 94** |

### 6.2. Ma trận nhầm lẫn & Precision / Recall / F1 của mô hình chính (`RF-150 + 6F`)

| Thật \ Dự đoán | Z0 | Z1 | Z2 | Z3 | Z4 | Z5 | Recall | Precision | **F1-Score** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Z0`** | **106** | 12 | 23 | 9 | 0 | 0 | `70.7%` | `83.5%` | **`76.5%`** |
| **`Z1`** | 0 | **136** | 8 | 6 | 0 | 0 | **`90.7%`** | `71.2%` | **`79.8%`** |
| **`Z2`** | 21 | 36 | **93** | 0 | 0 | 0 | `62.0%` | `71.5%` | **`66.4%`** |
| **`Z3`** | 0 | 7 | 6 | **125** | 9 | 3 | **`83.3%`** | `83.9%` | **`83.6%`** |
| **`Z4`** | 0 | 0 | 0 | 9 | **128** | 13 | **`85.3%`** | **`87.7%`** | **`86.5%`** |
| **`Z5`** | 0 | 0 | 0 | 0 | 9 | **141** | **`94.0%`** | **`89.8%`** | **`91.9%`** |

- **Tổng kết:** Accuracy **`81.0%`**, Macro-F1 **`80.8%`**, `0%` lỗi nhảy xuyên tường `Z0–Z2 ↔ Z4–Z5`, thời gian suy luận thực tế chỉ **`~6–11 ms`** / khung `400 ms`.

### 6.3. Mức độ đóng góp của 6 đặc trưng (`Feature Importance` — cân bằng tuyệt đối)

| Hạng | Đặc trưng | Tỷ trọng (`RF-150`) | Vai trò vật lý |
| :---: | :--- | :---: | :--- |
| 1 | `p75_A3` | **`22.38%`** | Đỉnh sóng góc trên-trái (`Z0` vs phần còn lại) |
| 2 | `p75_A1 - A3` | **`21.61%`** | Chênh lệch trục ngang trái ↔ phải (kháng dịch mức) |
| 3 | `p75_A2` | **`19.31%`** | Đỉnh sóng góc dưới-trái (`Z2` & suy hao sâu ở `Z5`) |
| 4 | `p75_A1 - A2` | **`17.00%`** | Chênh lệch chéo hành lang ↔ dưới-trái (`Z3, Z4` vs `Z1, Z2`) |
| 5 | `p75_A1` | **`10.86%`** | Đỉnh sóng hành lang bếp (`Z3, Z4`) |
| 6 | `p75_A2 - A3` | **`8.83%`** | Chênh lệch trục dọc trên ↔ dưới (`Z1` vs `Z2`) |

### 6.4. Kết quả kiểm thử thực tế trực tiếp (`run_gui.py`)
Khi chạy live trên mặt bằng thật với bộ 4 mạch đồng bộ (`+3 dBm / 400 ms`):
- Hệ thống định vị **rất chính xác và mượt**, gần như không nhận sai khi đứng ổn định và di chuyển qua lại giữa các khu vực (`Z3, Z4, Z5` khóa cực chắc).
- Tại cụm 3 ô mở phòng chính (`Z0, Z1, Z2`), trong `1–2` giây đầu khi vừa bước vào có thể dao động thoáng qua do độ trễ tích lũy cửa sổ `W = 5`, nhưng sau đó bộ lọc `RF-150 + HMM 6×6` **tự hội tụ và khóa vững về đúng Zone chuẩn**.

---

## 7. Hạn chế hiện tại & Hướng phát triển tiếp theo
1. **Độ phân tách tự nhiên giữa `Z1` và `Z2` còn hẹp khi xoay người:** Có thể xử lý triệt để bằng cách bổ sung **Anchor thứ 4 (`A4`)** tại góc Trên-Phải cạnh Tủ (`3.23, 0.00`) — firmware và code Python đã hỗ trợ sẵn `NUM_ANCHORS = 4`.
2. **Độ trễ chuyển trạng thái (~`1.5–2.0 s`):** Có thể giảm trễ khi đi bộ bằng cách thu thêm 1 lượt đi bộ thực tế (`data/walk_6zones.csv`, `[5]` trong `collect_6zones.py`) hoặc kết hợp cảm biến **IMU (PDR)** để phân biệt trạng thái đứng yên vs đang bước đi.
3. **Phụ thuộc hiệu chuẩn theo mặt bằng:** Khi thay đổi bố cục nội thất lớn hoặc dời vị trí Anchor, cần chạy lại `tools/collect_6zones.py` (~6 phút).

---

## 8. Hướng dẫn vận hành nhanh
```powershell
# 1. Thu dữ liệu 6 Zone [1], cập nhật lẻ [2], báo cáo 5-Fold CV [3], Live Monitor [4], Walk-test [5]
.\.venv\Scripts\python.exe tools\collect_6zones.py

# 2. Chạy Dashboard định vị thời gian thực (phím [V] đổi giữa RF-150 6F và Fingerprint)
.\.venv\Scripts\python.exe run_gui.py

# 3. Chạy kiểm thử tự động & benchmark 5-Fold Block CV
.\.venv\Scripts\python.exe tools\test_zone6.py
```

# BÁO CÁO KỸ THUẬT CHI TIẾT
## HỆ THỐNG ĐỊNH VỊ TRONG NHÀ BLE RSSI — KIẾN TRÚC 6 ZONE CHỐT TÂM BẰNG RANDOM FOREST (150 CÂY, 6 ĐẶC TRƯNG `EnvMax-6`) & MA TRẬN CHUYỂN TRẠNG THÁI `6×6`

- **Phạm vi triển khai:** Mặt bằng phòng thực tế `5.32 m × 3.28 m` (`17.45 m²`) gồm Phòng chính, Hành lang Bếp và Phòng tắm / WC (có tường ngăn gạch, tủ quần áo, tủ lạnh, tủ bếp, hộp kỹ thuật).
- **Kho mã nguồn:** [https://github.com/tuannh1905/indoor-localization](https://github.com/tuannh1905/indoor-localization)
- **Ngày hoàn thiện báo cáo:** 20/12/2026

---

## 1. Tổng quan bài toán & Động lực thiết kế

### 1.1. Thách thức vật lý của BLE RSSI trong nhà
Định vị trong nhà bằng cường độ tín hiệu thu BLE (`RSSI`, băng tần `2.4 GHz`, bước sóng $\lambda \approx 12.5\text{ cm}$) chịu 4 nguồn nhiễu vật lý lớn:
1. **Suy hao đa đường (Multipath Fading):** Sóng phản xạ từ tường, trần, tủ và thiết bị kim loại giao thoa phá hủy tạo ra các gai tụt đột biến `-12` đến `-25 dB` (phân bố nhiễu lệch trái nặng).
2. **Lệch độ lợi giữa 3 kênh quảng bá BLE (Channel 37, 38, 39):** Cùng một vị trí nhưng 3 kênh có thể chênh nhau `5–15 dB`.
3. **Hiệu ứng che chắn cơ thể người (Body Shadowing):** Cơ thể người chứa ~70% nước hấp thụ mạnh sóng `2.4 GHz`; chỉ cần xoay lưng lại Anchor làm tín hiệu suy giảm `8–12 dB`.
4. **Xung đột anten Wi-Fi / BLE (Coexistence) trên ESP32-S3:** Tag vừa quét BLE vừa truyền MQTT qua Wi-Fi trên chung 1 anten `2.4 GHz`.

### 1.2. Quá trình tiến hóa kiến trúc & Quyết định tinh gọn cốt lõi

| Giai đoạn | Phương án thử nghiệm | Hạn chế thực tế phát hiện | Quyết định cải tiến |
| :--- | :--- | :--- | :--- |
| **V1** | 13 Zone / 323 đỉnh + LDPL / Grid HMM | Độ phân giải lưới (`< 0.5 m`) mịn hơn độ phân giải vật lý BLE (`1.5–2.0 m`), quá nhiều tham số, vị trí nhảy giật. | Chấp nhận giảm độ phân giải không gian xuống **6 Zone** phù hợp độ phân giải thực của BLE. |
| **V2** | Hồi quy tọa độ `(x, y)` & LDPL chiều ngược + Trilateration lặp | Sai số `6 dB` bị hàm mũ khuếch đại lệch khoảng cách gấp đôi; tường WC thổi khoảng cách lên `11–13 m` (`Acc = 53.7–61.6%`, `Z1` chỉ đạt `2–6%`). | **Loại bỏ hoàn toàn mô hình vật lý LDPL và hồi quy tọa độ**; chuyển sang **phân loại 6 Zone chốt cứng tại tâm Zone** bằng ML. |
| **V3** | Ensemble 3 mô hình (`RF+ET+SVM`) + `14` đặc trưng (`med` + `p75`) | `6` cột `med_*` trùng lặp tới `r = 0.950–0.986` với nhóm đỉnh và nhiễu hơn (`-7.7%`); xếp chồng 3 mô hình phức tạp không cần thiết. | Rút gọn về 1 mô hình **`RandomForest` (150 cây)** + **`6` đặc trưng lấy đỉnh `Max` (`EnvMax-6`)**. |
| **V4 (Chốt)** | Firmware (`+3 dBm / 400 ms`) + **`RF-150 (6F EnvMax-6)`** + HMM `6×6` | **Accuracy `81.3%`, Macro-F1 `81.3%` (cao nhất), mọi Zone `>= 70%`, độ bền `±3 dB` đạt `72.4%`**, cực dễ giải thích và suy luận nhanh. | Kiến trúc chính thức của hệ thống. |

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
        FE["Trích xuất 6 đặc trưng (EnvMax-6)<br/>Max(5) trên rssi_max (2.0s)<br/>+ 3 hiệu cặp + Missing-Floor (-92 dBm)"]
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
- **Lệch pha chu kỳ quảng bá theo cặp số nguyên tố cùng nhau:** `A1 (25–33 ms)`, `A2 (29–37 ms)`, `A3 (31–41 ms)` ở chế độ `ConnectableScannable (ADV_IND)` chống đụng gói đồng pha.

### 4.2. Firmware Tag ESP32-S3 (`firmware/tag_esp32s3/tag_esp32s3.ino`)
- **Ưu tiên anten BLE (`ESP_COEX_PREFER_BT`) + Tắt MQTT ACK ping-pong (`ENABLE_RTT_ACK = 0`):** Giảm một nửa lưu lượng Wi-Fi trên chung anten `2.4 GHz`, nâng cửa sổ quét lên `42/50 ms`.
- **Cửa sổ `400 ms` (`2.5 Hz`) + Thống kê on-chip bằng mảng tĩnh `72 byte` (`int8_t rssiSamples[3][24]`):** Xuất đồng thời `rssi` (Median), **`rssi_max` (Peak)**, `rssi_iqr` và `counts`.
- **Tăng `SCAN_DURATION_MS` lên `300 s` (5 phút) & Buffer JSON tĩnh `char payload[512]`:** Loại bỏ đơ quét chu kỳ 30 giây và chống phân mảnh RAM Heap.

### 4.3. Hiệu quả trước và sau tối ưu phần cứng
| Chỉ số đo thực tế | Firmware cũ (`200 ms`, `+9 dBm`) | Firmware mới (`400 ms`, `+3 dBm`) | Mức cải thiện |
| :--- | :---: | :---: | :--- |
| **Tỷ lệ mất gói `NULL` toàn tập** | `6.0% – 26.7%` (TB ~`13%`) | **`0.11% (A1) / 0.22% (A2) / 0.78% (A3)`** | **Giảm 20–30 lần** |
| **Số gói BLE / cửa sổ / Anchor** | `1.3 – 1.8` gói | **`3.3 – 4.5` gói** (tĩnh `4–8` gói) | Phủ đủ 3 kênh 37/38/39 |
| **Độ lệch chuẩn tín hiệu tĩnh (Serial)** | `6.5 – 9.0 dB` | **`0.4 – 1.4 dB`** trên `rssi_max` | **Giảm nhiễu 5–10×** |
| **Đơ quét chu kỳ 30s (`max dt`)** | `2.66 – 7.71 s` thường xuyên | **`0.51 – 0.64 s`** (`Z0, Z1, Z2`) | Triệt tiêu kẹt khung |

---

## 5. Thiết kế 6 Đặc trưng (`EnvMax-6`) & Thuật toán `RandomForest + HMM 6×6`

### 5.1. Cơ sở vật lý & Quy trình rút gọn về đúng 6 đặc trưng `EnvMax-6`
Trong môi trường BLE trong nhà, nhiễu đa đường và che chắn cơ thể mang tính **lệch trái (hầu như chỉ làm tụt RSSI xuống sâu, không tự khuếch đại vọt lên)**. Do đó, giá trị **đỉnh lớn nhất (`Max`)** trong cửa sổ trượt `W = 5` khung (`2.0 giây` ở `400 ms`) của kênh `rssi_max` on-chip bám sát nhất tia truyền thẳng (LOS/dominant path) và gạt bỏ hoàn toàn các nhịp tụt sóng!

Từ bộ đệm trượt $B_k$ gồm 5 khung gần nhất của từng Anchor $k \in \{1, 2, 3\}$ (kèm **Missing-Floor `-92.0 dBm`** khi mất `>= 2` khung liên tiếp), lấy $m_k = \max(B_k)$ rồi xây dựng vector **6 đặc trưng `EnvMax-6`**:

$$\mathbf{x}_t = \big[\;\underbrace{m_1,\; m_2,\; m_3}_{\text{3 mức đỉnh tuyệt đối (dBm)}},\;\underbrace{m_1 - m_2,\; m_1 - m_3,\; m_2 - m_3}_{\text{3 hiệu cặp tương đối kháng dịch mức (dB)}}\;\big] \in \mathbb{R}^{6}$$

- **3 đặc trưng mức đỉnh tuyệt đối (`max_A1`, `max_A2`, `max_A3`):** Phản ánh khoảng cách và mức suy hao tường (tách mạnh Phòng tắm `Z5`).
- **3 đặc trưng hiệu cặp tương đối (`max_A1-A2`, `max_A1-A3`, `max_A2-A3`):** Triệt tiêu sai số dịch mức chung $\Delta_{\text{chung}}$ khi thay đổi cách cầm Tag hoặc xoay người (Differential RSSI), đồng thời cho phép mỗi nút cây trong `RandomForest` cắt chéo trực tiếp mặt phẳng phân cách giữa 2 Zone chỉ bằng 1 nhát cắt!

### 5.2. Bộ phân loại `RandomForest` (150 cây) & Ma trận chuyển `6×6`
- **Tầng phân loại (Bagging Ensemble gọn nhẹ):** Dùng duy nhất **`RandomForestClassifier`** (`150` cây, `max_depth = 10`, `min_samples_leaf = 3`) — không cần chuẩn hóa hay xếp chồng nhiều họ mô hình.
- **Làm dịu xác suất phát xạ:** $L_t(z) = \big(\max(10^{-4},\; P_{\text{RF}}(z \mid \mathbf{x}_t))\big)^{0.65}$.
- **Lọc thời gian Forward HMM `6×6` đối xứng (`stay_prob = 0.72`, $\epsilon = 0.01$):** Cấm nhảy xuyên tường từ Phòng chính (`Z0..Z3`) sang Phòng tắm (`Z5`) ($A_{z,5} = 0.0017$):

$$A = \begin{bmatrix}
0.7376 & 0.0941 & 0.0941 & 0.0710 & 0.0017 & 0.0017 \\
0.0941 & 0.7376 & 0.0941 & 0.0710 & 0.0017 & 0.0017 \\
0.0941 & 0.0941 & 0.7376 & 0.0710 & 0.0017 & 0.0017 \\
0.0710 & 0.0710 & 0.0710 & 0.7145 & 0.0710 & 0.0017 \\
0.0017 & 0.0017 & 0.0017 & 0.0710 & 0.7838 & 0.1403 \\
0.0017 & 0.0017 & 0.0017 & 0.0017 & 0.1403 & 0.8531
\end{bmatrix}$$

$$\mathbf{b}_t^- = (A^T)^k \mathbf{b}_{t-1}, \qquad \mathbf{b}_t(z) = \frac{b_t^-(z) L_t(z)}{\sum_{j=0}^5 b_t^-(j) L_t(j)}, \qquad k = \text{clip}\!\left(\text{round}\!\left(\frac{\Delta t}{0.40}\right), 1, 8\right)$$

- **Hysteresis (`confirm = 2`, `margin = 0.12`, chuyển ngay nếu dẫn `>= 0.35`)** khóa nhãn ổn định và chốt cứng tọa độ tại tâm `ZONE6_CENTERS[zone_id]`.

---

## 6. Kết quả thực nghiệm & Nghiên cứu đối chứng (`5-Fold Contiguous Block CV`)

### 6.1. Ablation Study 1 — Chứng minh phép tổng hợp `Max` vượt trội `Mean` và `Median` (giữ nguyên `RF-150`, `6F`, `W=5`)

| Phép tổng hợp trên 5 khung | Acc sạch (5-Fold) | Macro-F1 | **Độ bền dịch `±3 dB`** | Flips | Z0 / Z1 / Z2 / Z3 / Z4 / Z5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `p25` *(số yếu thứ 2)* | `70.2%` | `70.4%` | `61.6%` | `70` | 68 / 66 / 51 / 67 / 79 / 91 |
| `Mean` *(trung bình cộng)* | `74.1%` | `74.0%` | `65.8%` | `60` | 68 / 79 / 54 / 77 / 83 / 83 |
| `Median (p50)` *(trung vị)* | `73.4%` | `73.3%` | `65.2%` | `63` | 66 / 74 / 49 / 76 / 83 / 93 |
| `p75` *(số mạnh thứ 2)* | `81.3%` | `81.1%` | `69.6%` | `55` | 69 / 92 / 65 / 83 / 85 / 94 |
| **`Max` *(giá trị lớn nhất — Chốt)*** | **`81.3%`** | **`81.3%`** | **`72.4%` (Cao nhất!)** | **`53`** | **75 / 83 / 70 / 83 / 83 / 93** |

- `Max` vượt **`Median`** tới **`+7.9%`**, vượt **`Mean`** **`+7.2%`**, đạt **độ bền dịch mức `±3 dB` cao nhất (`72.4%`)**, giảm `Flips` thấp nhất (`53`), và giúp **tất cả 6/6 Zone đều đạt `>= 70%`** (nâng `Z2` từ `49% → 70%`!).

### 6.2. Ablation Study 2 — So sánh toàn bộ các họ mô hình & số lượng đặc trưng

| Cấu hình (Mô hình + Đặc trưng) | Số cột | Acc (5-Fold) | Macro-F1 | Độ bền `±3 dB` |
| :--- | :---: | :---: | :---: | :---: |
| LDPL chiều ngược + Trilateration *(đã loại)* | 3 | `59.2%` | — | — |
| `Fingerprint` (`rssi_max`, `W=5`) | 3 | `61.3%` | — | — |
| `ML cũ` (`old15 + ChipMax`, `ET W=3`) | 15 | `71.1%` | — | — |
| `RandomForest` — `3F` (chỉ 3 cột đỉnh thô) | 3 | `80.2%` | `80.0%` | `64.8%` |
| `Ensemble (RF+ET+SVM)` — `14F` | 14 | `80.7%` | `80.5%` | `67.4%` |
| **`RandomForest (150 cây)` — `6F (EnvMax-6)` (Chốt)** | **6** | **`81.3%`** | **`81.3%`** | **`72.4%`** |

### 6.3. Ma trận nhầm lẫn & Precision / Recall / F1 của mô hình chính (`RF-150 + EnvMax-6`)

| Thật \ Dự đoán | Z0 | Z1 | Z2 | Z3 | Z4 | Z5 | Recall | Precision | **F1-Score** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Z0`** | **113** | 3 | 25 | 9 | 0 | 0 | `75.3%` | `82.5%` | **`78.7%`** |
| **`Z1`** | 0 | **125** | 21 | 4 | 0 | 0 | **`83.3%`** | `79.1%` | **`81.2%`** |
| **`Z2`** | 20 | 25 | **105** | 0 | 0 | 0 | **`70.0%`** | `68.2%` | **`69.1%`** |
| **`Z3`** | 4 | 5 | 3 | **125** | 8 | 5 | **`83.3%`** | `82.2%` | **`82.8%`** |
| **`Z4`** | 0 | 0 | 0 | 14 | **124** | 12 | **`82.7%`** | **`87.3%`** | **`84.9%`** |
| **`Z5`** | 0 | 0 | 0 | 0 | 10 | **140** | **`93.3%`** | **`89.2%`** | **`91.2%`** |

- **Tổng kết:** Accuracy **`81.3%`**, Macro-F1 **`81.3%`**, **tất cả 6 Zone đều đạt Recall `>= 70%`**, `0%` lỗi nhảy xuyên tường `Z0–Z2 ↔ Z4–Z5`, thời gian huấn luyện `~285 ms` và suy luận `~11.6 ms`/khung.

### 6.4. Mức độ đóng góp của 6 đặc trưng (`Feature Importance`)

| Hạng | Đặc trưng | Tỷ trọng (`RF-150`) | Vai trò vật lý |
| :---: | :--- | :---: | :--- |
| 1 | `max_A3` | **`25.60%`** | Đỉnh sóng góc trên-trái (`Z0` vs phần còn lại) |
| 2 | `max_A1 - A3` | **`20.06%`** | Chênh lệch trục ngang trái ↔ phải (kháng dịch mức) |
| 3 | `max_A1 - A2` | **`18.62%`** | Chênh lệch chéo hành lang ↔ dưới-trái (`Z3, Z4` vs `Z1, Z2`) |
| 4 | `max_A2` | **`15.83%`** | Đỉnh sóng góc dưới-trái (`Z2` & suy hao sâu ở `Z5`) |
| 5 | `max_A1` | **`12.26%`** | Đỉnh sóng hành lang bếp (`Z3, Z4`) |
| 6 | `max_A2 - A3` | **`7.63%`** | Chênh lệch trục dọc trên ↔ dưới (`Z1` vs `Z2`) |

### 6.5. Kết quả kiểm thử thực tế trực tiếp (`run_gui.py`)
Khi chạy live trên mặt bằng thật với bộ 4 mạch đồng bộ (`+3 dBm / 400 ms`): hệ thống định vị **rất ổn định và chính xác**, gần như không nhận sai khi đứng yên và di chuyển giữa các khu vực (`Z3, Z4, Z5` khóa cực chắc); ở cụm 3 ô mở phòng chính (`Z0, Z1, Z2`) có thể dao động thoáng qua ban đầu nhưng sau đó tự hội tụ và quay về đúng Zone chuẩn.

---

## 7. Hạn chế hiện tại & Hướng phát triển tiếp theo
1. **Độ phân tách tự nhiên giữa `Z1` và `Z2` còn hẹp khi xoay người:** Bổ sung **Anchor thứ 4 (`A4`)** tại góc Trên-Phải cạnh Tủ (`3.23, 0.00`) — firmware và code Python đã hỗ trợ sẵn `NUM_ANCHORS = 4` — sẽ triệt tiêu hoàn toàn đối xứng này.
2. **Độ trễ chuyển trạng thái (~`1.5–2.0 s`):** Có thể giảm trễ khi đi bộ bằng cách thu thêm 1 lượt đi bộ thực tế (`data/walk_6zones.csv`, `[5]` trong `collect_6zones.py`) hoặc kết hợp cảm biến **IMU (PDR)**.
3. **Phụ thuộc hiệu chuẩn theo mặt bằng:** Khi thay đổi bố cục nội thất lớn hoặc dời vị trí Anchor, cần chạy lại `tools/collect_6zones.py` (~6 phút).

---

## 8. Hướng dẫn vận hành nhanh
```powershell
# 1. Thu dữ liệu 6 Zone [1], cập nhật lẻ [2], báo cáo 5-Fold CV [3], Live Monitor [4], Walk-test [5]
.\.venv\Scripts\python.exe tools\collect_6zones.py

# 2. Chạy Dashboard định vị thời gian thực (phím [V] đổi giữa RF-150 6F-Max và Fingerprint)
.\.venv\Scripts\python.exe run_gui.py

# 3. Chạy kiểm thử tự động & benchmark 5-Fold Block CV
.\.venv\Scripts\python.exe tools\test_zone6.py
```

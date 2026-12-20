# BÁO CÁO KỸ THUẬT CHI TIẾT
## HỆ THỐNG ĐỊNH VỊ TRONG NHÀ BLE RSSI — KIẾN TRÚC 6 ZONE CHỐT TÂM BẰNG ML ENSEMBLE (`EnvDiff-14`) & MA TRẬN CHUYỂN TRẠNG THÁI `6×6`

- **Phạm vi triển khai:** Mặt bằng phòng thực tế `5.32 m × 3.28 m` (`17.45 m²`) gồm Phòng chính, Hành lang Bếp và Phòng tắm / WC (có tường ngăn gạch, tủ quần áo, tủ lạnh, tủ bếp, hộp kỹ thuật).
- **Kho mã nguồn:** [https://github.com/tuannh1905/indoor-localization](https://github.com/tuannh1905/indoor-localization)
- **Ngày hoàn thiện báo cáo:** 20/12/2026

---

## 1. Tổng quan bài toán & Động lực thiết kế

### 1.1. Thách thức vật lý của BLE RSSI trong nhà
Định vị trong nhà bằng cường độ tín hiệu thu BLE (`RSSI`, băng tần `2.4 GHz`, bước sóng $\lambda \approx 12.5\text{ cm}$) chịu 4 nguồn nhiễu vật lý lớn:
1. **Suy hao đa đường (Multipath Fading):** Sóng phản xạ từ tường, trần, tủ và thiết bị kim loại giao thoa phá hủy tạo ra các gai tụt đột biến `-12` đến `-25 dB`.
2. **Lệch độ lợi giữa 3 kênh quảng bá BLE (Channel 37, 38, 39):** Cùng một vị trí nhưng 3 kênh có thể chênh nhau `5–15 dB`.
3. **Hiệu ứng che chắn cơ thể người (Body Shadowing):** Cơ thể người chứa ~70% nước, hấp thụ mạnh sóng `2.4 GHz`; chỉ cần xoay lưng lại Anchor làm tín hiệu suy giảm `8–12 dB`.
4. **Xung đột anten Wi-Fi / BLE (Coexistence) trên ESP32-S3:** Tag vừa quét BLE vừa truyền MQTT qua Wi-Fi trên chung 1 anten `2.4 GHz`.

### 1.2. Quá trình tiến hóa kiến trúc & Quyết định thiết kế cốt lõi
Qua nhiều vòng thực nghiệm đo đạc trên phần cứng thật, dự án đã rút ra các quyết định mang tính bước ngoặt:

| Giai đoạn | Phương án thử nghiệm | Vấn đề thực tế gặp phải | Quyết định cải tiến |
| :--- | :--- | :--- | :--- |
| **V1** | 13 Zone / 323 đỉnh + LDPL / Grid HMM | Độ phân giải lưới (`< 0.5m`) mịn hơn khả năng phân giải vật lý của BLE (`1.5–2.0m`), quá nhiều tham số, vị trí nhảy loạn. | Chấp nhận giảm độ phân giải không gian xuống **6 Zone** phù hợp độ phân giải thực của BLE. |
| **V2** | Hồi quy tọa độ `(x, y)` liên tục & LDPL chiều ngược + Trilateration lặp | Sai số `6 dB` bị hàm mũ $10^{\Delta/(10n)}$ khuếch đại sai khoảng cách gấp đôi; tường WC thổi khoảng cách lên `11–13 m` (`Acc = 53.7–61.6%`, `Z1` chỉ đạt `2–6%`). | **Loại bỏ hoàn toàn mô hình vật lý LDPL và hồi quy tọa độ chi tiết**; chuyển sang **phân loại 6 Zone chốt cứng tọa độ tại tâm Zone** bằng Machine Learning. |
| **V3** | Firmware Tag `200 ms`, Anchor `+9 dBm`, 3 đặc trưng thô | Tỷ lệ `NULL` lên tới `10–27%`, đơ quét `2.6–7.7s` mỗi `30s`, sóng `+9 dBm` phản xạ ngập phòng, `3` đặc trưng thô không kháng được xoay người. | Tối ưu đồng bộ **Firmware phần cứng (Cấp 1 + Cấp 2)** và thiết kế **14 đặc trưng `EnvDiff-14`** trên kênh `rssi_max` on-chip + **Soft-Voting Ensemble + HMM 6×6**. |

---

## 2. Kiến trúc tổng thể hệ thống

Hệ thống áp dụng **kiến trúc Tag thu chủ động (Inverted Architecture)**: 3 Anchor chỉ phát BLE iBeacon (không cần Wi-Fi), 1 Tag ESP32-S3 quét đồng thời 3 Anchor, lọc thống kê trực tiếp trên vi điều khiển rồi đẩy 1 gói JSON duy nhất qua MQTT về máy chủ PC xử lý và hiển thị thời gian thực.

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
        MQTT["Mosquitto MQTT Broker<br/>Topic: ips/tag/rssi (2.5 Hz)<br/>(Không echo ACK)"]
    end

    subgraph PC["Tầng Xử lý Định vị 6 Zone (PC Python)"]
        FE["Trích xuất EnvDiff-14<br/>rssi_max on-chip | W=5 (2.0s)<br/>Missing-Floor (-92 dBm)"]
        ENS["Soft-Voting Ensemble<br/>RF (w=2) + ET (w=1) + SVM RBF (w=2)"]
        HMM["Bộ lọc Ma trận 6×6 đối xứng<br/>+ Hysteresis (confirm=2, margin=0.12)"]
        GUI["Pygame Dashboard 1:1<br/>Chốt cứng tâm Zone + Heatmap"]
        FE --> ENS --> HMM --> GUI
    end

    TAG -- "Wi-Fi JSON 1 chiều" --> MQTT --> FE
```

---

## 3. Thiết kế Không gian 6 Zone & Bố trí Phần cứng

### 3.1. Mặt bằng thực tế (`5.32 m × 3.28 m`) và 3 Anchor BLE
Gốc tọa độ `(0, 0)` đặt tại góc trên-trái phòng chính, trục `X` tăng sang phải (`0 → 5.32 m`), trục `Y` tăng xuống dưới (`0 → 3.28 m`).

| Node | Chip / MAC đã kiểm chứng | Tọa độ `(x, y)` | Vị trí vật lý | Công suất / Chu kỳ |
| :--- | :--- | :---: | :--- | :--- |
| **Anchor `A1`** | ESP32-D0WD-V3 (`38:3e:51:c2:42:d8`) | `(5.32, 2.68)` | Cuối hành lang bếp, cạnh cửa ra vào & tủ bếp | `+3 dBm`, `25–33 ms` |
| **Anchor `A2`** | ESP32-D0WD-V3 (`38:3e:51:c1:54:70`) | `(0.00, 3.28)` | Góc dưới-trái phòng chính | `+3 dBm`, `29–37 ms` |
| **Anchor `A3`** | ESP32-D0WD-V3 (`38:3e:51:c1:47:40`) | `(0.00, 0.00)` | Góc trên-trái phòng chính | `+3 dBm`, `31–41 ms` |
| **Tag `TAG_S3`** | ESP32-S3 QFN56 (`14:c1:9f:ce:60:50`) | Di động | Cầm tay trước ngực (~1.0–1.2 m) | Quét `400 ms` (`2.5 Hz`) |

### 3.2. Phân hoạch 6 Zone & Đồ thị liên thông vật lý (`config.py`)

| Zone ID | Vùng hình chữ nhật `[x, y, w, h]` (m) | Tâm hiển thị cố định `(x, y)` | Tên khu vực | Zone liền kề hợp lệ (`ZONE6_ADJACENCY`) |
| :---: | :---: | :---: | :--- | :---: |
| **`Z0`** | `[0.00, 0.00, 1.62, 1.64]` | `(0.81, 0.82)` | Phòng chính — Trên-Trái (gần `A3`) | `Z1, Z2, Z3` |
| **`Z1`** | `[1.62, 0.00, 1.61, 1.64]` | `(2.42, 0.82)` | Phòng chính — Trên-Phải (cạnh Tủ) | `Z0, Z2, Z3` |
| **`Z2`** | `[0.00, 1.64, 1.62, 1.64]` | `(0.81, 2.46)` | Phòng chính — Dưới-Trái (gần `A2`) | `Z0, Z1, Z3` |
| **`Z3`** | `[1.62, 1.64, 1.61, 1.64]` | `(2.42, 2.46)` | Phòng chính — Dưới-Phải (lối hành lang) | `Z0, Z1, Z2, Z4` |
| **`Z4`** | `[3.23, 2.05, 2.09, 0.63]` | `(4.28, 2.36)` | Hành lang Bếp & Cửa ra vào (gần `A1`) | `Z3, Z5` |
| **`Z5`** | `[3.89, 0.00, 1.22, 1.91]` | `(4.45, 1.05)` | Phòng tắm / WC (tường gạch kín) | `Z4` *(chỉ qua cửa WC)* |

---

## 4. Tối ưu hóa Firmware Phần cứng (ESP32 Arduino Core v4.0.0)

### 4.1. Nâng cấp Anchor (`firmware/anchor_esp32/anchor_esp32.ino`)
1. **Hạ công suất phát từ `+9 dBm` xuống `+3 dBm` (`MEASURED_POWER_1M = -62`):** Trong diện tích nhỏ `17.45 m²`, mức `+9 dBm` làm sóng phản xạ đa đường bao trùm toàn phòng, xóa nhòa độ dốc khoảng cách. Giảm về `+3 dBm` đồng bộ cả 3 mạch giúp phân tầng tín hiệu rõ nét hơn.
2. **Lệch pha chu kỳ quảng bá theo cặp số nguyên tố cùng nhau:** Thay vì cả 3 Anchor cùng phát `25–35 ms` gây khóa pha đụng gói, firmware tự động cấu hình theo `ANCHOR_INDEX`: `A1 (25–33 ms)`, `A2 (29–37 ms)`, `A3 (31–41 ms)`. Dùng kiểu `ConnectableScannable (ADV_IND)` để chip BLE 4.2 không tự kẹp chu kỳ tối thiểu về `100 ms`.

### 4.2. Nâng cấp Tag ESP32-S3 (`firmware/tag_esp32s3/tag_esp32s3.ino`)
1. **Ưu tiên anten cho BLE (`ESP_COEX_PREFER_BT`) & Tắt MQTT ACK ping-pong (`ENABLE_RTT_ACK = 0`):** Cắt bỏ hoàn toàn lưu lượng Wi-Fi RX từ PC echo về Tag, tăng cửa sổ quét lên `42 / 50 ms`, triệt tiêu tranh chấp anten Wi-Fi ↔ BLE.
2. **Tăng chu kỳ gom mẫu từ `200 ms` (`5 Hz`) → `400 ms` (`2.5 Hz`):** Đảm bảo mỗi cửa sổ gom đủ nhiều gói trên cả 3 kênh quảng bá `37/38/39` đồng thời giảm một nửa tần suất bật phát Wi-Fi.
3. **Thống kê trực tiếp trên chip bằng mảng tĩnh `72 byte` (`int8_t rssiSamples[3][24]`):** Sắp xếp chèn tại chỗ (`insertionSortInt8`) cuối mỗi cửa sổ để tính đồng thời:
   - `rssi`: Trung vị (`Median`)
   - **`rssi_max`**: Giá trị đỉnh (`Upper-Envelope`) — bám tia trực tiếp, miễn nhiễm các kênh bị deep-fade!
   - `rssi_iqr`: Độ trải giữa `p75 - p25`
   - `counts`: Số gói BLE thu được trong cửa sổ `400 ms`
4. **Tăng `SCAN_DURATION_MS` từ `30 s` → `300 s` (5 phút):** Triệt tiêu hiện tượng đơ quét `2.5–7.7 giây` định kỳ mỗi 30 giây.
5. **Định dạng JSON không phân mảnh Heap:** Thay toàn bộ phép nối `String +=` bằng buffer tĩnh `char payload[512]` + `vsnprintf` và đặt `mqttClient.setSocketTimeout(2)`.

### 4.3. Hiệu quả định lượng trước và sau tối ưu phần cứng

| Chỉ số đo thực tế từ CSV | Firmware cũ (`200 ms`, `+9 dBm`) | Firmware mới (`400 ms`, `+3 dBm` đồng bộ) | Mức cải thiện |
| :--- | :---: | :---: | :--- |
| **Tỷ lệ mất gói `NULL` toàn tập** | `6.0% – 26.7%` (TB ~`13%`) | **`0.11% (A1) / 0.22% (A2) / 0.78% (A3)`** | **Giảm 20–30 lần** |
| **Số gói BLE / cửa sổ / Anchor** | `1.3 – 1.8` gói | **`3.3 – 4.5` gói** (Serial tĩnh đạt `4–8` gói) | Phủ đủ 3 kênh 37/38/39 |
| **Độ lệch chuẩn tín hiệu tĩnh (Serial)** | `6.5 – 9.0 dB` | **`0.4 – 1.4 dB`** trên `rssi_max` | **Giảm nhiễu 5–10×** |
| **Đơ quét chu kỳ 30s (`max dt`)** | `2.66 – 7.71 s` thường xuyên | **`0.51 – 0.64 s`** (trên `Z0, Z1, Z2`) | Chấm dứt kẹt khung |

---

## 5. Thiết kế Đặc trưng (`EnvDiff-14`) & Thuật toán Định vị ML + HMM

### 5.1. Bộ 14 đặc trưng không dư thừa `EnvDiff-14` (`core/zone6_ml.py`)
Thay vì sử dụng `rssi` (Median — vẫn chịu tác động khi 2/3 kênh quảng bá bị fade), hệ thống sử dụng trực tiếp chuỗi **`rssi_max` on-chip** qua cửa sổ trượt **`W = 5` khung (`2.0 giây` ở `400 ms`)** cho mỗi Anchor $k \in \{1, 2, 3\}$:

- **Cơ chế Missing-Floor chống kẹt khi mất gói dài:** Nếu Anchor $k$ mất `1` khung lẻ → bỏ qua để chống rớt gói ngẫu nhiên; nếu mất **`>= 2` khung liên tiếp (`>= 0.8 s`)** → nạp mức sàn yếu **`-92.0 dBm`** vào bộ đệm để tận dụng thông tin vật lý *"không thấy Anchor = đang ở xa / sau tường kín"*.
- Từ bộ đệm trượt `W = 5` của `rssi_max`, tính trung vị $e_k = \text{median}(B_k)$ và phân vị trên $p_k = P_{75}(B_k)$, tạo thành vector **14 đặc trưng**:

$$\mathbf{x}_t = \big[\;\underbrace{e_1, e_2, e_3}_{\text{Mức nền } (3)},\;\underbrace{p_1, p_2, p_3}_{\text{Đỉnh đường bao } (3)},\;\underbrace{e_1-e_2,\; e_1-e_3,\; e_2-e_3}_{\text{Hiệu cặp nền } (3)},\;\underbrace{p_1-p_2,\; p_1-p_3,\; p_2-p_3}_{\text{Hiệu cặp đỉnh } (3)},\;\underbrace{\bar{e}}_{\text{NL phòng } (1)},\;\underbrace{p_{(1)} - p_{(2)}}_{\text{Biên độ thắng } (1)}\;\big]$$

**Ý nghĩa vật lý của từng nhóm đặc trưng:**
1. **`e` (`med_A1..A3`) & `p` (`p75_A1..A3`):** Nắm bắt mức tín hiệu tuyệt đối và hình dáng phân bố phía trên (tách mạnh `Z1` phân bố gọn khỏi `Z2` có đỉnh trên vươn cao hơn).
2. **`diff_med` & `diff_p75`:** Triệt tiêu sai số dịch mức chung ($\Delta\text{ dB}$) khi người dùng thay đổi cách cầm Tag hoặc xoay nhẹ người; cho phép cây quyết định thực hiện các nhát cắt chéo trong không gian 3D.
3. **`room_mean` ($\bar{e} = \frac{1}{3}\sum e_k$):** Phản ánh tổng suy hao không gian, tách gọn **Phòng tắm `Z5`** sau 2 lớp tường gạch khỏi phần còn lại chỉ bằng 1 ngưỡng cắt.
4. **`dom_margin` ($p_{(1)} - p_{(2)}$):** Độ chênh giữa Anchor mạnh nhất và mạnh thứ nhì, tách ngay các vùng gần Anchor (`Z0`, `Z4`) khỏi các vùng cân bằng giữa phòng (`Z1`, `Z2`).

### 5.2. Bộ phân loại Soft-Voting Ensemble (`RF + ET + Calibrated SVM`)
Mỗi bước thời gian, vector $\mathbf{x}_t \in \mathbb{R}^{14}$ được đưa vào tổ hợp bỏ phiếu mềm gồm 3 bộ phân loại bổ trợ nhau:
- **RandomForest** (`150` cây, `max_depth=10`, `min_samples_leaf=3`, trọng số `2`): Tách phi tuyến sắc nét, bền với dữ liệu đa cụm.
- **ExtraTrees** (`150` cây, `max_depth=10`, `min_samples_leaf=3`, trọng số `1`): Tăng tính đa dạng, chống quá khớp.
- **Calibrated SVM (RBF kernel)** (`StandardScaler → CalibratedClassifierCV(SVC(C=2.0))`, trọng số `2`): Tạo **ranh giới quyết định cong mượt**, giảm giật ở vùng giao thoa giữa các Zone.

Xác suất phát xạ hậu xử lý được làm dịu bằng lũy thừa $\gamma = 0.65$ để tránh một khung nhiễu lẻ áp đảo hoàn toàn bộ lọc thời gian:

$$L_t(z) = \big(\max(10^{-4},\; P_{\text{ens}}(z \mid \mathbf{x}_t))\big)^{0.65}$$

### 5.3. Lọc thời gian bằng Ma trận chuyển trạng thái `6×6` đối xứng & Hysteresis
Ma trận chuyển trạng thái $A \in \mathbb{R}^{6 \times 6}$ được xây dựng từ đồ thị liền kề hợp lệ `ZONE6_ADJACENCY` bằng chuẩn hóa đối xứng **Metropolis–Hastings** (`stay_prob = 0.72`, hệ số tự phục hồi $\epsilon = 0.01$ để chống kẹt trạng thái):

- Tổng mỗi hàng và tổng mỗi cột đều bằng `1` (phân phối dừng đồng đều `1/6`, không thiên vị Zone nào).
- Cấm nhảy xuyên tường trực tiếp từ Phòng chính (`Z0..Z3`) sang Phòng tắm (`Z5`): $A_{z, 5} = 0.0017$ (chỉ có xác suất nền tự phục hồi $\epsilon/6$).

$$A = \begin{bmatrix}
0.7376 & 0.0941 & 0.0941 & 0.0710 & 0.0017 & 0.0017 \\
0.0941 & 0.7376 & 0.0941 & 0.0710 & 0.0017 & 0.0017 \\
0.0941 & 0.0941 & 0.7376 & 0.0710 & 0.0017 & 0.0017 \\
0.0710 & 0.0710 & 0.0710 & 0.7145 & 0.0710 & 0.0017 \\
0.0017 & 0.0017 & 0.0017 & 0.0710 & 0.7838 & 0.1403 \\
0.0017 & 0.0017 & 0.0017 & 0.0017 & 0.1403 & 0.8531
\end{bmatrix}$$

Cập nhật niềm tin theo thuật toán **Forward HMM** (có tự điều chỉnh số bước $k = \text{clip}(\text{round}(\Delta t / 0.40), 1, 8)$ nếu trễ mạng):

$$\mathbf{b}_t^- = (A^T)^k \mathbf{b}_{t-1}, \qquad \mathbf{b}_t = \frac{\mathbf{b}_t^- \odot \mathbf{L}_t}{\sum_{z=0}^5 b_t^-(z) L_t(z)}$$

Cuối cùng, **Hysteresis** (`hyst_confirm = 2` khung, `hyst_margin = 0.12`, chuyển ngay nếu vượt trội `>= 0.35`) khóa nhãn Zone ổn định rồi **chốt cứng tọa độ hiển thị tại đúng `ZONE6_CENTERS[zone_id]`**.

---

## 6. Bộ dữ liệu thực nghiệm & Kết quả đánh giá định lượng

### 6.1. Dữ liệu thực đo (`data/rf_6zones.csv`)
- **Quy mô:** `900` khung đồng bộ (`150` khung ≈ `60 giây` / Zone) thu trong điều kiện **di chuyển chậm liên tục và xoay nhẹ trong ruột từng Zone** (chừa biên `~30 cm`) ở cấu hình `+3 dBm` cả 3 Anchor + Tag `400 ms`.
- **Thống kê RF thực đo theo từng Zone:**

| Zone | `dt` med | `A1` (`med` / **`max`**, `std_max`, `cnt`) | `A2` (`med` / **`max`**, `std_max`, `cnt`) | `A3` (`med` / **`max`**, `std_max`, `cnt`) |
| :---: | :---: | :---: | :---: | :---: |
| **`Z0`** | `0.409s` | `-61.5` / **`-57.0`** (`±4.6`, `4.0`) | `-63.5` / **`-59.0`** (`±5.6`, `3.5`) | `-49.0` / **`-45.0`** (`±8.1`, `3.3`) |
| **`Z1`** | `0.409s` | `-60.5` / **`-56.0`** (`±4.2`, `3.9`) | `-62.0` / **`-58.0`** (`±3.7`, `3.5`) | `-60.8` / **`-56.0`** (`±5.4`, `3.3`) |
| **`Z2`** | `0.409s` | `-61.0` / **`-56.0`** (`±3.5`, `3.9`) | `-62.0` / **`-57.0`** (`±5.1`, `3.4`) | `-61.5` / **`-56.0`** (`±7.8`, `3.1`) |
| **`Z3`** | `0.409s` | `-54.0` / **`-49.0`** (`±5.3`, `4.0`) | `-67.0` / **`-62.0`** (`±5.0`, `3.5`) | `-63.0` / **`-58.0`** (`±4.0`, `3.3`) |
| **`Z4`** | `0.409s` | `-50.2` / **`-42.0`** (`±8.4`, `4.5`) | `-70.2` / **`-65.0`** (`±5.7`, `3.9`) | `-69.5` / **`-65.0`** (`±5.0`, `3.5`) |
| **`Z5`** | `0.409s` | `-61.2` / **`-56.0`** (`±5.4`, `4.2`) | `-78.0` / **`-75.0`** (`±4.0`, `3.4`) | `-77.0` / **`-73.0`** (`±4.0`, `3.3`) |

- **Ma trận phân tách sóng `6×6` trên `rssi_max` (đơn vị dB):** 14/15 cặp tách từ **`8.3 dB` đến `32.3 dB`** (`Z0↔Z1 = 11.1`, `Z0↔Z2 = 11.2`, `Z1↔Z3 = 8.3`, `Z2↔Z3 = 8.8`, `Z3↔Z4 = 10.3`, `Z4↔Z5 = 19.0`, `Z0↔Z5 = 32.3 dB`); duy nhất cặp chéo `Z1 ↔ Z2` có trung vị sát nhau (`1.0 dB`) do đối xứng khoảng cách tới `A3` và hiệu ứng Tủ đồ chắn tia `Z1 → A1`.

### 6.2. Nghiên cứu đối chứng các phương pháp (Ablation Study — `5-Fold Contiguous Block CV`)
Để tránh tuyệt đối rò rỉ dữ liệu từ cửa sổ trượt `W`, đánh giá sử dụng **kiểm định chéo 5 đoạn thời gian nối tiếp độc lập** (mỗi fold giữ nguyên 1 khối `30` khung liên tiếp = `12 giây` chưa từng thấy làm tập test):

| Phương pháp / Bộ đặc trưng | Accuracy tổng | Z0 | Z1 | Z2 | Z3 | Z4 | Z5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vật lý: LDPL chiều ngược + Trilateration lặp *(đã loại)* | `53.7–61.6%` | 79% | 2–6% | 51% | 67% | 70% | 100% |
| Baseline: `Fingerprint` (`rssi_max`, `W=5`) | `61.3%` | 77% | 27% | 25% | 80% | 69% | 89% |
| ML cũ: `old15 + ChipMax` (`ExtraTrees`, `W=3`) | `71.1%` | 72% | 71% | 47% | 80% | 69% | 87% |
| `EnvDiff-14` + `ExtraTrees` (`W=5`) | `78.0%` | 69% | 86% | 57% | 84% | 83% | 89% |
| `EnvDiff-14` + `SVM RBF` (`W=5`) | `78.2%` | 72% | 79% | 59% | 85% | 87% | 87% |
| `EnvDiff-14` + `RandomForest` (`W=5`) | `79.2%` | 71% | 82% | 62% | 82% | 84% | 95% |
| **Chính thức: `EnvDiff-14` + `Ensemble (RF+ET+SVM)` (`W=5`)** | **`80.9%`** | **73%** | **90%** | **57%** | **83%** | **88%** | **95%** |

### 6.3. Ma trận nhầm lẫn & Precision / Recall / F1 của mô hình chính (`80.9%`)

| Thật \ Dự đoán | Z0 | Z1 | Z2 | Z3 | Z4 | Z5 | Recall | Precision | **F1-Score** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Z0`** | **109** | 12 | 20 | 9 | 0 | 0 | `72.7%` | `81.3%` | **`76.8%`** |
| **`Z1`** | 0 | **135** | 9 | 6 | 0 | 0 | **`90.0%`** | `67.5%` | **`77.1%`** |
| **`Z2`** | 23 | 41 | **86** | 0 | 0 | 0 | `57.3%` | `74.8%` | **`64.9%`** |
| **`Z3`** | 2 | 12 | 0 | **124** | 8 | 4 | **`82.7%`** | `81.6%` | **`82.1%`** |
| **`Z4`** | 0 | 0 | 0 | 13 | **132** | 5 | **`88.0%`** | **`89.2%`** | **`88.6%`** |
| **`Z5`** | 0 | 0 | 0 | 0 | 8 | **142** | **`94.7%`** | **`94.0%`** | **`94.4%`** |

- **Độ ổn định nhãn:** Tỷ lệ nhảy nhãn (`Flip rate`) chỉ **`4.9%`** (`44/900` khung) dù người thu di chuyển và xoay liên tục.
- **Không xảy ra lỗi xuyên tường:** `0` khung nào từ `Z0, Z1, Z2` nhảy nhầm vào `Z4` hoặc `Z5`, và `0` khung từ `Z5` (WC) nhảy xuyên tường sang phòng chính (`Z0..Z3`).
- **Tốc độ xử lý thời gian thực:** Trung bình **`11.84 ms`** (`P95 = 13.82 ms`), chỉ chiếm **`< 3%`** ngân sách thời gian của mỗi chu kỳ `400 ms`.

### 6.4. Mức độ đóng góp của 14 đặc trưng (`Feature Importance` trung bình từ RF & ET)

| Hạng | Đặc trưng | Tỷ trọng TB | RF | ET | Vai trò thực tế |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `p75_A3` | **`11.95%`** | `13.03%` | `10.86%` | Đỉnh sóng từ góc trên-trái (`Z0` vs phần còn lại) |
| 2 | `p75_A1-A3` | **`10.20%`** | `10.57%` | `9.82%` | Trục ngang trái ↔ phải kháng xoay người |
| 3 | `med_A3` | **`9.50%`** | `9.33%` | `9.68%` | Mức nền `A3` |
| 4 | `room_mean` | **`9.13%`** | `10.16%` | `8.09%` | Tách gọn phòng tắm `Z5` sau tường gạch |
| 5 | `p75_A1-A2` | **`8.77%`** | `10.12%` | `7.42%` | Phân tách `Z3/Z4` khỏi `Z1/Z2` |
| 6 | `p75_A2` | `7.82%` | `7.63%` | `8.02%` | Mức đỉnh góc dưới-trái (`Z2`) |
| 7 | `med_A1-A3` | `7.41%` | `8.23%` | `6.58%` | Hiệu cặp nền ngang |
| 8 | `med_A2` | `6.54%` | `5.67%` | `7.41%` | Mức nền `A2` |
| 9 | `p75_A1` | `6.33%` | `5.66%` | `6.99%` | Đỉnh sóng hành lang (`Z3`, `Z4`) |
| 10 | `dom_margin` | `6.09%` | `4.74%` | `7.43%` | Độ nổi trội Anchor mạnh nhất (`Z0`, `Z4` vs `Z1`, `Z2`) |
| 11 | `med_A1-A2` | `5.16%` | `4.73%` | `5.58%` | Hiệu cặp nền `A1-A2` |
| 12 | `med_A1` | `4.21%` | `3.87%` | `4.56%` | Mức nền hành lang |
| 13 | `p75_A2-A3` | `3.90%` | `3.68%` | `4.11%` | Trục dọc trên ↔ dưới (`Z1` vs `Z2`) |
| 14 | `med_A2-A3` | `3.01%` | `2.57%` | `3.45%` | Hiệu cặp nền trục dọc |

> Cả **14/14 đặc trưng** đều đóng góp thực chất (`3.0% – 12.0%`), không có đặc trưng thừa hay nhiễu. Đặc biệt, nhóm đặc trưng mới bổ sung (`p75_*`, `room_mean`, `dom_margin`) chiếm các vị trí cao nhất!

### 6.5. Đánh giá kiểm thử thực tế trực tiếp (`run_gui.py`)
Khi chạy live trực tiếp trên mặt bằng thật với bộ 4 mạch đồng bộ (`+3 dBm` / `400 ms`):
- Hệ thống định vị **rất chính xác và mượt**, gần như không nhận sai khi đứng ổn định và di chuyển qua lại giữa các khu vực (`Z3`, `Z4`, `Z5` khóa cực chắc).
- Ở cụm 3 ô mở trong phòng chính (`Z0, Z1, Z2`), trong `1–2` giây đầu khi mới bước vào có thể dao động thoáng qua giữa các ô kề nhau do độ trễ tích lũy cửa sổ `W = 5` (`2.0 s`), nhưng sau đó bộ lọc `Ensemble + HMM 6×6` **tự hội tụ và khóa vững về đúng Zone chuẩn**.

---

## 7. Hạn chế hiện tại & Hướng phát triển tiếp theo

### Hạn chế còn tồn tại
1. **Độ phân tách tự nhiên giữa `Z1` và `Z2` còn hẹp:** Với chỉ 3 Anchor đặt tại 2 góc tường trái (`A2, A3`) và cuối hành lang (`A1`), góc `Z1` (Trên-Phải) không có Anchor cục bộ và bị Tủ đồ che tia từ `A1`, dẫn đến thời gian hội tụ ban đầu ở cụm `Z0–Z1–Z2` dài hơn so với `Z3–Z4–Z5`.
2. **Độ trễ hội tụ ban đầu (~`1.5–2.0 giây`):** Là đánh đổi trực tiếp của cửa sổ `W = 5` (`400 ms × 5`) nhằm đạt độ ổn định cao trước nhiễu xoay thân người.
3. **Phụ thuộc hiệu chuẩn theo mặt bằng (Site Survey):** Nếu thay đổi lớn bố cục nội thất hoặc vị trí Anchor, cần thu lại `data/rf_6zones.csv` (~6 phút).

### Hướng mở rộng & Nâng cấp
1. **Bổ sung Anchor thứ 4 (`A4`) tại góc Trên-Phải cạnh Tủ (`3.23, 0.00`):** Code firmware (`NUM_ANCHORS`) và Python (`config.ANCHORS`) đã thiết kế sẵn hỗ trợ mở rộng 4 Anchor — chỉ cần thêm `A4` là triệt tiêu hoàn toàn tính đối xứng `Z1 ↔ Z2`, đẩy độ chính xác cụm phòng chính lên `> 95%`.
2. **Tích hợp dữ liệu đi bộ thực tế (`data/walk_6zones.csv`):** Sử dụng chức năng `[5]` trong `tools/collect_6zones.py` để ghi 1 lượt đi bộ thực tế; `Zone6MLLocalizer` đã hỗ trợ tự động gộp dữ liệu đi bộ (với trọng số ×2) nhằm giảm thời gian trễ chuyển Zone ở `Z0–Z1–Z2`.
3. **Kết hợp cảm biến IMU (gia tốc kế / bước chân — PDR):** Dùng IMU phát hiện trạng thái *đứng yên* (tăng `stay_prob → 0.95` để khóa chết nhãn) vs *đang đi bộ* (giảm `stay_prob → 0.55` để chuyển Zone tức thì).

---

## 8. Hướng dẫn vận hành nhanh hệ thống

```powershell
# 1. Kiểm tra Live Monitor [4], thu mẫu 6 Zone [1], cập nhật lẻ Zone [2], hoặc phân tích [3]
.\.venv\Scripts\python.exe tools\collect_6zones.py

# 2. Chạy Dashboard định vị thời gian thực (phím [V] đổi giữa ML Ensemble và Fingerprint)
.\.venv\Scripts\python.exe run_gui.py

# 3. Chạy bộ kiểm thử tự động & benchmark 5-Fold Block CV
.\.venv\Scripts\python.exe tools\test_zone6.py
```

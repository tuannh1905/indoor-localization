# KẾ HOẠCH CHIẾN LƯỢC ĐỊNH VỊ: UNCERTAINTY-AWARE REGRESSION + MAP-CONSTRAINED GEODESIC HMM

> **Vai trò trong đồ án:** Đóng góp thuật toán cốt lõi (Core Contribution) sau bước huấn luyện mô hình Machine Learning trên dữ liệu thật.  
> **Mục tiêu:** Biến đầu ra tọa độ liên tục vốn dễ nhiễu/nhảy cóc của Regressor thành quỹ đạo bám sát thực tế vật lý phòng `5.32 m × 3.28 m` — **không đi xuyên tường WC, không nhảy xuyên tủ/bếp, và giữ đúng độ tin cậy khi tín hiệu BLE rớt gói**.  
> **Liên kết theo dõi tổng thể:** [CHECKLIST.md](CHECKLIST.md)

---

## 1. BÀI TOÁN SAU KHI CÓ MÔ HÌNH ML & LÝ DO CHỌN KIẾN TRÚC LAI

Sau khi thu thập dữ liệu thực địa và huấn luyện mô hình hồi quy tọa độ (`DirectCoordinateLocalizer`: Random Forest / KNN / SVR / MLP) trong `core/localizer.py`, ta thu được ước lượng tọa độ thô $\hat{\mathbf{p}}_t = (\hat{x}_t, \hat{y}_t)$ ở chu kỳ `200 ms` (`5 Hz`). Tuy nhiên, nếu chỉ dừng ở `Regressor + project_to_walkable()` thì hệ thống vẫn gặp 4 hạn chế lớn trong môi trường phòng thực:

1. **Nhảy xuyên vật cản (Wall/Obstacle Teleportation):** Khi sóng BLE từ `A1`, `A2`, `A3` suy hao qua tường WC hoặc bị che bởi `Tủ` (`47×205 cm`), tọa độ $\hat{\mathbf{p}}_t$ có thể nhảy thẳng từ **Phòng chính** (`x ≈ 2.8 m`) sang **Nhà vệ sinh (WC)** (`x ≈ 4.3 m`) chỉ trong `200 ms`, dù thực tế người đi bộ bắt buộc phải đi vòng qua **Hành lang bếp** và **Cửa WC** (`71 cm`).
2. **Mù thông tin độ bất định (Overconfident Outlier):** Khi một Anchor bị `null` hoặc nhiễu Fast Fading kéo $\hat{\mathbf{p}}_t$ lệch `1.5–2.0 m`, bộ lọc không biết rằng mẫu này kém tin cậy hơn mẫu bình thường.
3. **Điểm yếu của `HMMGridFilter` cũ (`core/hmm_filter.py`):** Thiết kế ban đầu chia lưới thô `3 × 4 = 12 Zones` đều nhau và cho phép đi chéo 8 hướng tùy ý giữa mọi ô liền kề — hoàn toàn mù trước vách tường WC (`19 cm` / `21 cm`), `Tủ`, `Tủ bếp` và lỗ cửa `WC_DOOR` (`71 cm`).
4. **Rung giật vi mô & Sai lệch khi đứng yên:** Mô hình hồi quy dự đoán độc lập từng khung thời gian dễ gây hiệu ứng rung điểm Tag trên Dashboard dù người dùng đứng yên.

### Đóng góp cốt lõi của đồ án
Kết hợp **Hồi quy Tọa độ Có Độ Bất Định (Uncertainty-Aware Direct Regression)** làm bộ sinh bằng chứng quan sát (*Emission*) với **Mô hình Markov Ẩn Ràng buộc Bản đồ Trắc địa (Map-Constrained Geodesic HMM)** đóng vai trò bộ máy suy luận ngữ cảnh không–thời gian (*Spatiotemporal Reasoning Engine*):

- **ML lo phần "tín hiệu RF → vị trí thô + độ tin cậy":** Tận dụng khả năng học phi tuyến từ dữ liệu Fingerprint thực địa mà không cần giả định mô hình Log-distance lý tưởng.
- **HMM lo phần "tri thức vật lý & kiến trúc phòng":** Mã hóa toàn bộ cấu trúc tường, đồ nội thất, cửa ra vào và giới hạn vận tốc người đi bộ vào ma trận chuyển tiếp $\mathbf{A}$, ép hệ thống chỉ cho phép **những quỹ đạo có thể xảy ra trong thực tế**.

---

## 2. KIẾN TRÚC PIPELINE ĐỀ XUẤT

```mermaid
flowchart LR
    RSSI["Vector RSSI 200ms\n[A1, A2, A3] + null flags"] --> PREP["Tien xu ly\nRolling Median / MA / Gate"]
    PREP --> REG["Direct Regressor\n(RF / KNN / SVR / MLP)"]
    REG --> P_RAW["Toa do tho p_hat_t\n+ Do bat dinh sigma_eff_t"]
    P_RAW --> EMIT["Adaptive Gaussian Emission\nE_t tren N trang thai di duoc"]
    MAP["Ban do 5.32x3.28m\nOBSTACLES + WC_DOOR"] --> GRAPH["Walkable Graph G(V,E)\nluoi 0.20m, N = 323"]
    GRAPH --> TMAT["Ma tran chuyen tiep trac dia A\n(dua tren d_geo va van toc)"]
    TMAT --> HMM["Geodesic HMM\nForward Filter (Belief b_t)"]
    EMIT --> HMM
    HMM --> DEC["Local-Mode Geodesic\nCentroid Decoder"]
    DEC --> OUT["Toa do cuoi (x, y)\n+ Region + Belief Heatmap"]
```

---

## 3. THIẾT KẾ TOÁN HỌC CHI TIẾT 5 THÀNH PHẦN

### 3.1. Đồ thị Trạng thái Đi lại được ($\mathcal{G} = (V, E)$)
Thay vì `12` ô chữ nhật thô như `HMMGridFilter` cũ, ta rời rạc hóa **duy nhất phần diện tích đi lại được** trong `config.is_walkable(x, y, margin=0.08)` thành lưới đều bước $\Delta s = 0.20\text{ m}$:
- Tổng diện tích phòng `5.32 × 3.28 ≈ 17.45 m²`, sau khi trừ `Tủ`, `Tủ lạnh`, `Tủ bếp`, `Hộp KT` và các đoạn `Tường WC`, số nút hợp lệ đã kiểm chứng đạt **$N = 323$ nút** (liên thông 100%, gồm `6` nút tại khe cửa WC `71 cm`).
- Với $N = 323$, phép nhân $\mathbf{A}^T \mathbf{b}_{t-1}$ có kích thước `323 × 323` — chạy thực tế mất **`0.036 ms` mỗi chu kỳ `200 ms`** trên CPU laptop.
- **Cắt cạnh xuyên vật cản (Line-of-Sight Edge Pruning):** Hai nút $i, j \in V$ (xét trong lân cận `8` hướng / bán kính $\le 0.40\text{ m}$) chỉ được nối cạnh $e_{ij} \in E$ nếu đoạn thẳng nối $\mathbf{s}_i$ và $\mathbf{s}_j$ **không cắt bất kỳ hộp vật cản nào** trong `config.OBSTACLES` (kiểm tra lấy mẫu đoạn thẳng + va chạm AABB có biên an toàn).
- **Hệ quả kiến trúc:** Mọi đường đi trên $\mathcal{G}$ từ **Phòng chính** sang **Nhà vệ sinh (WC)** bắt buộc phải đi qua **Hành lang bếp** và lọt qua đúng khe cửa `WC_DOOR` (`x ∈ [3.93, 4.64], y = 1.91`).

### 3.2. Ma trận Chuyển tiếp Trắc địa ($\mathbf{A}$)
Tính trước một lần khi khởi động (bằng thuật toán Floyd–Warshall hoặc Multi-source Dijkstra trên $\mathcal{G}$) bảng **khoảng cách trắc địa** $d_{\text{geo}}(i, j)$ — độ dài đường đi bộ ngắn nhất hợp lệ giữa mọi cặp trạng thái $i, j \in V$ (không nối được thì $d_{\text{geo}}(i,j) = +\infty$).

Xác suất chuyển trạng thái trong 1 bước thời gian $\Delta t = 0.2\text{ s}$ được mô hình hóa theo phân phối vật lý của người đi bộ:

$$A_{i,j}^{\text{raw}} = \begin{cases} p_{\text{stay}}, & i = j \\ \exp\!\left(-\dfrac{d_{\text{geo}}(i, j)^2}{2\sigma_{\text{move}}^2}\right) + \varepsilon_{\text{recover}}, & i \neq j \text{ và } d_{\text{geo}}(i, j) \le d_{\max} \\ \varepsilon_{\text{recover}}, & d_{\text{geo}}(i, j) > d_{\max} \end{cases}$$

$$A_{i,j} = \frac{A_{i,j}^{\text{raw}}}{\sum_{k=1}^{N} A_{i,k}^{\text{raw}}}$$

Trong đó:
- $p_{\text{stay}} \in [0.45, 0.65]$: Xác suất người đứng yên hoặc dao động trong cùng ô `0.25 m` suốt `200 ms`.
- $\sigma_{\text{move}} \approx v_{\text{walk}} \cdot \Delta t \approx 1.0 \times 0.2 = 0.20\text{ m}$ (có thể đặt `0.25 m` để khớp bước lưới).
- $d_{\max} = v_{\max} \cdot \Delta t \approx 2.2 \times 0.2 = 0.44\text{ m}$ (lấy `0.55 m` để bao gồm đi chéo): Chặn bước nhảy phi vật lý vượt quá tốc độ đi bộ nhanh.
- $\varepsilon_{\text{recover}} \approx 10^{-5}$: Sàn xác suất phục hồi rất nhỏ, giúp HMM **không bị khóa chết vĩnh viễn** nếu người dùng bị che chắn lâu rồi bất ngờ xuất hiện ở khu vực khác, nhưng vẫn chặn triệt để nhiễu nhảy cóc tức thời (1–3 khung hình).
- **Xử lý rớt gói theo thời gian thực ($\Delta t_{\text{eff}}$):** Nếu hệ thống mất liên tiếp $k$ khung hình (`dt_gap = k * 0.2s`), bước dự đoán áp dụng lũy thừa $\mathbf{A}^k$ (hoặc nới $\sigma_{\text{move}} \leftarrow \sigma_{\text{move}}\sqrt{k}$, $d_{\max} \leftarrow d_{\max}\cdot k$) trước khi cập nhật quan sát mới.

### 3.3. Cầu nối Hồi quy → HMM (Uncertainty-Aware Gaussian Emission)
Với tọa độ thô $\hat{\mathbf{p}}_t = (\hat{x}_t, \hat{y}_t)$ từ `DirectCoordinateLocalizer`, độ tương thích của trạng thái $\mathbf{s}_i = (x_i, y_i)$ được tính bằng nhân Gaussian thích nghi:

$$E_t(i) = \exp\!\left(-\frac{\|\mathbf{s}_i - \hat{\mathbf{p}}_t\|_2^2}{2\sigma_{\text{eff},t}^2}\right) + \delta$$

Điểm mới quan trọng là $\sigma_{\text{eff},t}$ **không cố định**, mà tự động co giãn theo độ tin cậy tức thời của khung RSSI thứ $t$:

$$\sigma_{\text{eff},t} = \sqrt{\sigma_{\text{reg}}^2 + (\alpha \cdot u_t)^2 + n_{\text{miss},t} \cdot \beta_{\text{miss}}^2}$$

Trong đó:
- $\sigma_{\text{reg}}$: Sai số nền (baseline RMSE, ví dụ `0.65 m`) đo được qua Cross-Validation của Regressor trên tập dữ liệu thực tế.
- $u_t$: Độ bất định nội tại (*Epistemic Spread*) trích xuất trực tiếp từ mô hình ML tại thời điểm $t$:
  - Với **Random Forest**: độ lệch chuẩn dự đoán giữa $M$ cây quyết định (`std` của các cây theo trục $x, y$). Khi tín hiệu lạ hoặc nằm vùng biên ranh giới, các cây tán xạ mạnh → $u_t$ lớn → $\sigma_{\text{eff},t}$ mở rộng → HMM bám nhiều hơn vào quán tính quỹ đạo cũ thay vì tin mù quáng vào điểm nhiễu.
  - Với **KNN**: khoảng cách trung bình tới $K$ láng giềng gần nhất trong không gian RSSI (càng xa tập huấn luyện → $u_t$ càng lớn).
- $n_{\text{miss},t} \in \{0, 1, 2\}$: Số Anchor bị `null` trong cửa sổ `200 ms` vừa nhận (`\beta_{\text{miss}} \approx 0.45\text{ m}`). Nếu chỉ bắt được 1–2 Anchor, HMM tự động "dè dặt" trước $\hat{\mathbf{p}}_t$.
- $\delta = 10^{-6}$: Hằng số chống underflow số học khi nhân phân phối.

**Cập nhật niềm tin (Forward Filtering):**

$$\mathbf{b}_{t|t-1} = \mathbf{A}^T \mathbf{b}_{t-1}, \qquad \mathbf{b}_t = \frac{\mathbf{E}_t \odot \mathbf{b}_{t|t-1}}{\sum_{j=1}^{N} E_t(j)\, b_{t|t-1}(j)}$$

### 3.4. Giải mã Tọa độ Tránh "Bẫy Xuyên Tường" (Local-Mode Geodesic Centroid)
- **Vấn đề của Weighted Centroid truyền thống:** Khi $\mathbf{b}_t$ có 2 đỉnh xác suất ở hai bên tường (ví dụ `55%` ở Phòng chính cạnh tủ và `45%` ở Hành lang bếp/WC), trung bình trọng số toàn cục $\sum b_t(i)\mathbf{s}_i$ sẽ rơi **vào giữa bức tường hoặc vào giữa Tủ** — dù cả hai nút đều nằm ở vùng đi được!
- **Giải pháp Online (cho Live Dashboard `200 ms`):** Dùng **Local-Mode Geodesic Centroid**:
  1. Tìm trạng thái MAP (đỉnh xác suất cao nhất): $i^* = \arg\max_i b_t(i)$.
  2. Chỉ lấy tập lân cận **nối thông trắc địa** quanh đỉnh này:
     $$\mathcal{N}_{\text{local}}(i^*) = \{ i \in V : d_{\text{geo}}(i, i^*) \le r_{\text{local}} \} \quad (r_{\text{local}} \approx 0.60\text{ m})$$
  3. Tính tọa độ liên tục mượt trên tập $\mathcal{N}_{\text{local}}(i^*)$ và chuẩn hóa cuối qua `config.project_to_walkable(...)`:
     $$\hat{\mathbf{x}}_t^{\text{HMM}} = \text{ProjectToWalkable}\!\left(\frac{\sum_{i \in \mathcal{N}_{\text{local}}(i^*)} b_t(i)\, \mathbf{s}_i}{\sum_{i \in \mathcal{N}_{\text{local}}(i^*)} b_t(i)}\right)$$
- **Giải pháp Offline (cho đánh giá quỹ đạo sau thu mẫu):** Hỗ trợ thêm **Viterbi** (hoặc Fixed-Lag Forward–Backward Smoother độ trễ `2–3` khung = `0.4–0.6 s`) để kiểm tra độ trơn quỹ đạo tốt nhất có thể dùng cho phân tích báo cáo.

### 3.5. Trực quan hóa Belief & So sánh Trực tiếp trên Dashboard
Bổ sung trên `run_gui.py`:
- Phím `[H]` bật/tắt **Belief Heatmap** ($\mathbf{b}_t$ tô màu theo xác suất trên từng ô `0.25 m` đi lại được — nhìn thấy ngay "đám mây niềm tin" co cụm khi đứng rõ, giãn ra khi mất Anchor, và len qua cửa WC `71 cm` khi đi vào WC).
- Phím `[M]` bật/tắt **Chế độ so sánh kép**: vẽ đồng thời điểm mờ `Raw Regressor` (màu cam/xám) và điểm chính `Regression + Geodesic HMM` (màu đỏ + đuôi quỹ đạo xanh) để chứng minh trực quan lúc demo bảo vệ đồ án.

---

## 4. KẾ HOẠCH THÍ NGHIỆM ĐỐI CHỨNG (ABLATION STUDY)

Để chứng minh rõ ràng **Regression + Map-Constrained Geodesic HMM** là đóng góp vượt trội chứ không phải cảm tính, `evaluate.py` cần so sánh **4 cấu hình** trên cùng tập **Walk Test thực tế** (người dùng đi bộ Phòng chính → Hành lang bếp → WC → Hành lang → Phòng chính):

| Ký hiệu | Cấu hình đối chứng | Ý nghĩa kiểm chứng |
| :--- | :--- | :--- |
| **B1** | Raw Regressor + `project_to_walkable` | Đường cơ sở thuần ML theo từng khung |
| **B2** | Regressor + Lọc thời gian không bản đồ (`Median3` / `Kalman 2D`) | Chứng minh lọc mượt thuần túy **vẫn cắt góc xuyên tường** |
| **B3** | 12-Zone Classifier (`GNB`/`KNN`) + Naive 3×4 HMM (`HMMGridFilter` cũ) | So sánh kiến trúc lưới cũ với đồ thị trắc địa mới |
| **P1 (Đề xuất)** | **Uncertainty-Aware Regressor + Map-Constrained Geodesic HMM** | Pipeline đầy đủ có tri thức bản đồ + độ bất định |

### 5 Chỉ số đánh giá bắt buộc
1. **Sai số Euclidean (m):** Mean, Median, P90 và đồ thị CDF (`cdf_error.png`).
2. **Độ chính xác nhận diện khu vực (Region Accuracy %):** Phân biệt đúng 3 vùng `Phòng chính` / `Hành lang Bếp` / `Nhà vệ sinh (WC)`.
3. **Tỷ lệ nhảy xuyên vật cản (Wall-Crossing / Illegal-Jump Rate %):** Tỷ lệ bước chuyển liên tiếp $t-1 \to t$ mà đoạn nối $\hat{\mathbf{x}}_{t-1}\hat{\mathbf{x}}_t$ cắt qua `OBSTACLES` hoặc có tốc độ vượt ngưỡng $d_{\text{geo}}(\hat{\mathbf{x}}_{t-1}, \hat{\mathbf{x}}_t) / \Delta t > 2.5\text{ m/s}$ — **đây là chỉ số thuyết phục nhất cho đóng góp HMM bản đồ**.
4. **Độ rung tĩnh (Static Jitter / Drift):** Độ lệch chuẩn vị trí khi đứng yên `30 s` tại 1 điểm.
5. **Độ trễ thuật toán (ms/frame):** Đảm bảo `< 5 ms` (tổng E2E giữ dưới `300 ms`).

---

## 5. BẢNG SIÊU THAM SỐ KHỞI ĐIỂM & CÁC BẪY KỸ THUẬT

| Tham số | Giá trị khởi điểm | Ý nghĩa / Ghi chú hiệu chỉnh |
| :--- | :--- | :--- |
| `grid_step` ($\Delta s$) | `0.20 m` | Cân bằng mịn không gian (`N = 323` nút, `6` nút cửa WC) & tốc độ `0.036 ms/frame` |
| `obstacle_margin` | `0.08 m` | Khớp `config.is_walkable(..., margin=0.08)` |
| `stay_prob` ($p_{\text{stay}}$) | `0.55` | Quá cao (`>0.8`) sẽ gây trễ khi bắt đầu bước đi |
| `sigma_move` ($\sigma_{\text{move}}$) | `0.25 m` | Khớp bước đi bộ `~1 m/s` trong `200 ms` + độ phân giải lưới |
| `max_step` ($d_{\max}$) | `0.55 m` | Giới hạn bước nhảy hợp lệ mỗi `200 ms` |
| `recover_floor` ($\varepsilon_{\text{recover}}$) | `1e-5` | Đủ nhỏ để chặn gai 1–3 mẫu, đủ lớn để tự phục hồi sau `~1–2s` |
| `sigma_reg` ($\sigma_{\text{reg}}$) | `0.65 m` | Cập nhật theo RMSE Cross-Validation thật của Regressor |
| `miss_penalty` ($\beta_{\text{miss}}$) | `0.45 m` | Nới $\sigma_{\text{eff},t}$ mỗi khi có Anchor bị `null` |
| `local_radius` ($r_{\text{local}}$) | `0.60 m` | Bán kính gom nút quanh MAP $i^*$ khi giải mã Centroid |

### Các bẫy cần tránh khi triển khai
- **Bẫy 1 — Rớt toàn bộ kết nối qua cửa WC quá hẹp:** Cửa WC rộng `71 cm`, trừ `margin = 0.08 m` hai bên còn `55 cm`. Với bước lưới `0.25 m`, cần kiểm tra chắc chắn có **ít nhất 2 hàng/cột nút đi xuyên qua được** đoạn `x ∈ [3.93, 4.64], y ∈ [1.85, 2.15]` ngay khi test unit cho `map_graph.py`.
- **Bẫy 2 — Over-smoothing (Lì/trễ khi rẽ vào Hành lang hoặc WC):** Nếu $\sigma_{\text{reg}}$ đặt quá lớn hoặc $p_{\text{stay}} > 0.75$, điểm sẽ bị kẹt lại Phòng chính lâu. Cần kiểm tra trực tiếp trên chuỗi Walk Test thật.
- **Bẫy 3 — Ngắt quãng chuỗi mẫu train vs test:** Khi đánh giá bằng Cross-Validation trên dữ liệu tĩnh, tuyệt đối giữ nguyên theo nhóm (`GroupKFold` / tách Walk Test riêng) để không làm rò rỉ dữ liệu giữa Train và Test.

---

## 6. LỘ TRÌNH TRIỂN KHAI & THEO DÕI TIẾN ĐỘ (MILESTONES)

- [x] **M1 — Xây dựng `core/map_graph.py` (Đồ thị không gian đi lại được & Khoảng cách Trắc địa):**
  - Sinh `N = 323` nút hợp lệ (`Δs = 0.20 m`) dựa trên `config.is_walkable()`.
  - Viết hàm kiểm tra đoạn thẳng cắt `config.OBSTACLES` (`segment_intersects_obstacles(p1, p2)`).
  - Precompute ma trận `geodesic_dist (323, 323)` bằng Dijkstra.
  - Unit test đạt (`tools/test_hmm_strategy.py`): đồ thị liên thông `100%` (`6` nút tại khe cửa WC), đường đi `(2.50, 1.00) -> (4.45, 1.05)` dài `3.78 m` (`17` bước qua Hành lang bếp & `WC_DOOR` so với `1.95 m` chim bay), ảnh `reports/map_graph_preview.png`.

- [x] **M2 — Xây dựng `core/regression_hmm.py` (`MapConstrainedHMM`):**
  - Cài đặt ma trận chuyển tiếp `A` từ `geodesic_dist`, hỗ trợ `dt_gap` khi rớt gói (`A^k`).
  - Cài đặt `compute_emission(pred_xy, uncertainty_m, num_missing)`.
  - Cài đặt `step(...)` trả về `pos`, `belief`, `map_state`, `region`, `effective_sigma`, `latency_ms` và `viterbi_decode(...)` offline.
  - Stress-test đạt (`tools/test_hmm_strategy.py`, 240 bước có `15%` gai xuyên tường + `10%` mất Anchor): `Raw + Clamp` (`Mean=0.875m`, `P90=1.895m`, `Region=72.5%`, `WallCross=79.5%`) → **`Geodesic HMM Online`** (`Mean=0.666m`, `P90=0.999m`, `Region=77.9%`, **`WallCross=1.7%`**, `Latency=0.036 ms/frame`), ảnh `reports/hmm_stress_test.png`.

- [x] **M3 — Mở rộng `core/localizer.py` xuất Độ bất định & Pipeline lai:**
  - Cập nhật `DirectCoordinateLocalizer.predict_step()` trả thêm `"uncertainty_m"` (tính từ độ phân tán các cây trong Random Forest `< 0.5 ms` qua `tree_.predict` hoặc khoảng cách KNN) và `"num_missing"`.
  - Bổ sung lớp bọc `HybridLocalizationPipeline` kết hợp `DirectCoordinateLocalizer` + `MapConstrainedHMM` (lưu/nạp qua `joblib`).

- [x] **M4 — Nâng cấp `evaluate.py` chạy Ablation Study 4 mô hình & 5 chỉ số:**
  - Benchmark 32 cấu hình (`4` model × `4` preproc × `2` window) trên `data/fingerprint_dataset.csv`: tốt nhất **`RF-raw-W3`** (`Mean = 0.535m`, `P90 = 1.267m`).
  - Ablation Study 4 cấu hình trên dữ liệu thật (`reports/ablation_comparison.png`, `reports/cdf_error.png`):
    - `B1: Raw+RF`: `Mean=0.785m | P90=1.781m | Region=87.5% | WallCross=55.3%`
    - `B2: DualKalman+RF`: `Mean=0.565m | P90=1.920m | Region=93.8% | WallCross=7.9%`
    - `B3: 12-Zone+NaiveHMM`: `Mean=0.594m | P90=1.186m | Region=89.2% | WallCross=18.4%`
    - **`P1: Proposed Hybrid`**: **`Mean=0.562m | P90=1.099m | Region=91.7% | WallCross=1.8% | Latency=5.66ms`**
  - Lưu model hoàn chỉnh (`1.200` mẫu): `models/direct_regressor.joblib` + `models/hybrid_localizer.joblib` (`sigma_reg = 0.887 m`).

- [x] **M5 — Nâng cấp `run_gui.py` trực quan hóa Belief Heatmap & So sánh Live:**
  - Tự động nạp `models/hybrid_localizer.joblib` qua luồng nền (ảnh snapshot khởi động ~`1.3s`).
  - Thêm phím `[H]` bật/tắt Belief Heatmap $\mathbf{b}_t$ trên `323` nút đi lại được và `[M]` bật/tắt điểm `Raw Regressor` màu cam để so sánh trực tiếp với `Geodesic HMM`.
  - Bổ sung `tools/record_walk_test.py` ghi chuỗi đi bộ thật -> `data/walk_test.csv`.

- [ ] **M6 — Hiệu chỉnh tham số trên dữ liệu thật & Đưa vào Báo cáo/Slide:**
  - Chạy Ablation trên dữ liệu thực địa thu từ 3 Anchor (`A1, A2, A3`) + Tag S3.
  - Chốt bộ tham số tối ưu (`stay_prob`, `sigma_reg`, `sigma_move`, `miss_penalty`, `local_radius`).
  - Cập nhật bảng số liệu thực nghiệm, sơ đồ kiến trúc và biểu đồ từ `reports/` vào `BAO_CAO_WORKFLOW_NANG_CAP.md` và slide bảo vệ.

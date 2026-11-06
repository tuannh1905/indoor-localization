import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. KALMAN FILTER 1D — phiên bản hoàn chỉnh
# ============================================================
class KalmanFilter1D:
    """
    Kalman Filter 1 chiều cho chuỗi RSSI.
    Giả định trạng thái là hằng số (thiết bị đứng yên tại thời điểm thu thập).
    """
    def __init__(self, initial_rssi, R, Q, P0=None, outlier_sigma=3.0):
        self.x_est = float(initial_rssi)
        self.P = float(P0) if P0 is not None else float(R)
        self.R = float(R)          # phương sai nhiễu đo lường
        self.Q = float(Q)          # phương sai nhiễu quá trình
        self.K = 0.0
        self.outlier_sigma = outlier_sigma
        self.skipped = 0           # đếm số mẫu bị loại

    def update(self, z):
        # --- Loại outlier trước khi cập nhật ---
        if abs(z - self.x_est) > self.outlier_sigma * np.sqrt(self.R):
            self.skipped += 1
            return self.x_est

        # --- Predict ---
        x_pred = self.x_est
        P_pred = self.P + self.Q

        # --- Update ---
        self.K = P_pred / (P_pred + self.R)
        self.x_est = x_pred + self.K * (z - x_pred)
        self.P = (1.0 - self.K) * P_pred

        return self.x_est


# ============================================================
# 2. HÀM LỌC TOÀN BỘ MẢNG 1 CHIỀU
# ============================================================
def filter_rssi_array(raw_array,
                      R=30.0,
                      Q=0.5,
                      warmup=15,
                      outlier_sigma=3.0,
                      P0=None):
    """
    Lọc một mảng RSSI 1 chiều bằng Kalman 1D.

    Tham số:
        raw_array     : list/ndarray RSSI thô
        R             : phương sai nhiễu đo (dBm^2). std ~5.5 dBm -> R=30
        Q             : phương sai nhiễu quá trình. 0.5 cho phép bám thay đổi vừa
        warmup        : số mẫu đầu dùng để khởi tạo x_est (trung bình)
        outlier_sigma : ngưỡng loại outlier (3σ)
        P0            : phương sai ước lượng ban đầu; None -> dùng R

    Trả về:
        filtered : ndarray cùng độ dài, các mẫu warmup đầu giữ nguyên raw
        kf       : đối tượng KalmanFilter1D (để xem K, P, skipped)
    """
    raw_array = np.asarray(raw_array, dtype=float)
    n = len(raw_array)
    if n == 0:
        return np.array([]), None

    warmup = min(warmup, n)
    init_val = float(np.mean(raw_array[:warmup])) if warmup > 0 else raw_array[0]

    kf = KalmanFilter1D(init_val, R=R, Q=Q, P0=P0, outlier_sigma=outlier_sigma)

    filtered = np.empty(n, dtype=float)
    # Các mẫu warm-up giữ nguyên raw (chưa đủ tin cậy để lọc)
    filtered[:warmup] = raw_array[:warmup]

    # Đưa các mẫu warm-up qua bộ lọc để cập nhật trạng thái
    for i in range(warmup):
        kf.update(raw_array[i])

    # Lọc phần còn lại
    for i in range(warmup, n):
        filtered[i] = kf.update(raw_array[i])

    return filtered, kf


# ============================================================
# 3. DEMO VỚI DỮ LIỆU GIẢ LẬP
# ============================================================
if _name_ == "_main_":
    np.random.seed(42)

    # Giả lập: một anchor, thiết bị đứng yên, RSSI chuẩn -75 dBm
    n_epochs = 200
    true_rssi = -75.0
    noise_std = 5.5          # khớp với dao động thực ±5–6 dBm
    raw = true_rssi + np.random.normal(0, noise_std, n_epochs)

    # Thêm vài outlier để kiểm tra bộ lọc
    outlier_idx = [40, 90, 150]
    raw[outlier_idx] = [-95, -58, -92]

    # --- Lọc ---
    filtered, kf = filter_rssi_array(
        raw, R=30.0, Q=0.5, warmup=15, outlier_sigma=3.0
    )

    # --- In log ---
    print(f"{'Epoch':^5} | {'Raw':^9} | {'Filtered':^10} | {'K':^8} | {'P':^8}")
    print("-" * 50)
    # In cách quãng để log gọn
    for i in range(0, n_epochs, 10):
        print(f"{i+1:^5d} | {raw[i]:^9.2f} | {filtered[i]:^10.2f} | "
              f"{kf.K:^8.4f} | {kf.P:^8.4f}")

    # --- Thống kê ---
    print("\n=== THỐNG KÊ ===")
    print(f"Số mẫu            : {n_epochs}")
    print(f"Outlier bị loại   : {kf.skipped}")
    print(f"Raw      mean/std : {raw.mean():.2f} / {raw.std():.2f}")
    print(f"Filtered mean/std : {filtered.mean():.2f} / {filtered.std():.2f}")
    print(f"Giá trị cuối      : {filtered[-1]:.2f} dBm (true = {true_rssi})")

    # --- Vẽ đồ thị ---
    plt.figure(figsize=(11, 5))
    plt.plot(raw, label="Raw RSSI", alpha=0.45, color="gray")
    plt.plot(filtered, label="Kalman 1D", linewidth=2, color="C0")
    plt.axhline(true_rssi, linestyle="--", color="green",
                label=f"True RSSI ({true_rssi} dBm)")
    plt.scatter(outlier_idx, raw[outlier_idx], color="red", zorder=5,
                label="Outlier")
    plt.xlabel("Epoch")
    plt.ylabel("RSSI (dBm)")
    plt.title("Kalman Filter 1D cho chuỗi RSSI (mảng 1 chiều)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

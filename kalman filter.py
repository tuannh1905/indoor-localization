import numpy as np
import matplotlib.pyplot as plt

# 1. ĐỊNH NGHĨA LỚP KALMAN FILTER 1D
class KalmanFilter1D:
    def __init__(self, initial_rssi, R, Q):
        self.x_est = initial_rssi  # Trạng thái ước lượng ban đầu, mức độ bất định của ước lượng RSSI
        self.P = 1.0               # Sai số ước lượng ban đầu
        self.R = R                 # Nhiễu đo lường (Measurement Noise)
        self.Q = Q                 # Nhiễu quá trình (Process Noise)
        self.K = 0.0               # Hệ số Kalman Gain

    def update(self, z):
        # Bước 1: Predict (Dự đoán)
        x_pred = self.x_est
        P_pred = self.P + self.Q

        # Bước 2: Update (Cập nhật)
        self.K = P_pred / (P_pred + self.R)
        self.x_est = x_pred + self.K * (z - x_pred)
        self.P = (1 - self.K) * P_pred

        return self.x_est

# 2. TẠO DỮ LIỆU GIẢ LẬP (50 EPOCHS)
np.random.seed(42)
n_epochs = 50  # Chạy 50 vòng lặp

# Giả sử Tag đứng yên, RSSI chuẩn của 3 Anchor là -65, -75, -85 dBm
true_rssi = np.array([-65.0, -75.0, -85.0])
noise_std = 4.0

raw_rssi_anchor1 = true_rssi[0] + np.random.normal(0, noise_std, n_epochs)
raw_rssi_anchor2 = true_rssi[1] + np.random.normal(0, noise_std, n_epochs)
raw_rssi_anchor3 = true_rssi[2] + np.random.normal(0, noise_std, n_epochs)

raw_measurements = list(zip(raw_rssi_anchor1, raw_rssi_anchor2, raw_rssi_anchor3))

# 3. CHẠY KALMAN FILTER & IN LOG TỪNG EPOCH
R_val = 16.0
Q_val = 0.1

kf1 = KalmanFilter1D(initial_rssi=raw_measurements[0][0], R=R_val, Q=Q_val)
kf2 = KalmanFilter1D(initial_rssi=raw_measurements[0][1], R=R_val, Q=Q_val)
kf3 = KalmanFilter1D(initial_rssi=raw_measurements[0][2], R=R_val, Q=Q_val)

filtered_anchor1, filtered_anchor2, filtered_anchor3 = [], [], []


print(f"{'Epoch':^5} | {'Raw Input [A1, A2, A3] (dBm)':^32} | {'Kalman Output [A1, A2, A3] (dBm)':^34} | {'Gain K':^8} | {'Error P':^8}")
print("-" * 97)

for epoch, z in enumerate(raw_measurements, 1):
    f1 = kf1.update(z[0])
    f2 = kf2.update(z[1])
    f3 = kf3.update(z[2])

    filtered_anchor1.append(f1)
    filtered_anchor2.append(f2)
    filtered_anchor3.append(f3)


    raw_str = f"[{z[0]:6.2f}, {z[1]:6.2f}, {z[2]:6.2f}]"
    filt_str = f"[{f1:6.2f}, {f2:6.2f}, {f3:6.2f}]"


    print(f"{epoch:^5d} | {raw_str:^32} | {filt_str:^34} | {kf1.K:^8.4f} | {kf1.P:^8.4f}")
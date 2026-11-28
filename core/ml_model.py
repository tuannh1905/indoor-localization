"""
TẦNG 3: HỌC MÁY CƠ SỞ (BASE ML - SPATIAL ESTIMATION)
Mô hình ước lượng không gian sinh ra xác suất mềm (Soft Evidence / Emission Probabilities).
Hỗ trợ Gaussian Naive Bayes (GNB) và Calibrated Softmax-KNN.
"""

import numpy as np
import os
import sys
import joblib
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class RSSIFingerprintModel:
    """
    Mô hình học máy phân loại Zone từ Vector RSSI:
    Đầu vào: Vector [RSSI_A1, RSSI_A2, RSSI_A3] (hoặc thêm A4)
    Đầu ra: Vector xác suất mềm kích thước (NUM_ZONES,), tổng bằng 1.0 (Emission Vector)
    """
    def __init__(self, model_type="gnb", temperature=3.0):
        """
        model_type: 'gnb' (Gaussian Naive Bayes) hoặc 'knn' (Distance-weighted KNN)
        temperature: Hệ số làm mềm xác suất (Softmax Temperature)
        """
        self.model_type = model_type.lower()
        self.temperature = float(temperature)
        self.num_zones = config.NUM_ZONES
        self.is_trained = False
        
        if self.model_type == "gnb":
            self.model = GaussianNB(var_smoothing=1e-2)
        elif self.model_type == "knn":
            self.model = KNeighborsClassifier(n_neighbors=5, weights="distance")
        else:
            raise ValueError(f"Unknown model_type: {model_type}. Dùng 'gnb' hoặc 'knn'.")

    def fit(self, X, y):
        """
        Huấn luyện mô hình:
        X: mảng (N, num_anchors)
        y: mảng nhãn Zone (0 đến num_zones - 1)
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        
        # Đảm bảo có đủ tất cả các class
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        self.is_trained = True
        return self

    def predict_proba(self, rssi_vector):
        """
        Dự đoán phân phối xác suất mềm trên các Zone (Emission Probabilities).
        Trả về mảng 1D độ dài NUM_ZONES với tổng = 1.0
        """
        if not self.is_trained:
            # Nếu chưa train, trả về phân phối đều (Uniform)
            return np.ones(self.num_zones, dtype=float) / self.num_zones

        rssi_vector = np.asarray(rssi_vector, dtype=float).reshape(1, -1)
        
        if self.model_type == "gnb":
            # GaussianNB có sẵn predict_proba
            raw_proba = self.model.predict_proba(rssi_vector)[0]
            # Mở rộng nếu tập dữ liệu train bị thiếu một vài class
            full_proba = np.zeros(self.num_zones, dtype=float)
            for idx, cls in enumerate(self.classes_):
                if cls < self.num_zones:
                    full_proba[cls] = raw_proba[idx]
        else:
            # KNN: Lấy khoảng cách tới các láng giềng gần nhất
            dists, indices = self.model.kneighbors(rssi_vector)
            dists = dists[0]
            indices = indices[0]
            
            # Tính điểm tích lũy cho từng Zone
            scores = np.zeros(self.num_zones, dtype=float)
            for d, idx in zip(dists, indices):
                label = self.model._y[idx]
                w = 1.0 / (d + 1e-5)
                scores[label] += w
                
            # Chuẩn hóa qua Softmax với Temperature
            exp_scores = np.exp(scores / self.temperature)
            full_proba = exp_scores / np.sum(exp_scores)

        # Tránh xác suất bằng 0 tuyệt đối để HMM không bị tràn số âm log
        full_proba = np.clip(full_proba, 1e-6, 1.0)
        full_proba /= np.sum(full_proba)
        return full_proba

    def save(self, filepath):
        joblib.dump({"model": self.model, "type": self.model_type, "classes": getattr(self, 'classes_', None)}, filepath)

    def load(self, filepath):
        data = joblib.load(filepath)
        self.model = data["model"]
        self.model_type = data["type"]
        self.classes_ = data["classes"]
        self.is_trained = True
        return self


def generate_synthetic_fingerprints(samples_per_zone=120, noise_std=3.5):
    """
    Hàm tự động sinh tập dữ liệu huấn luyện mẫu (Synthetic Fingerprint Dataset)
    Dựa trên mô hình Log-Distance Path Loss chuẩn của phòng 4m x 5m.
    Cho phép hệ thống chạy thử nghiệm ngay lập tức khi chưa có dữ liệu thực địa.
    """
    X = []
    y = []
    
    anchor_positions = [config.ANCHORS[aid]["pos"] for aid in config.ANCHOR_IDS]
    
    for zone_id, (zx, zy) in config.ZONE_CENTERS.items():
        for _ in range(samples_per_zone):
            # Điểm mẫu ngẫu nhiên nằm trong phạm vi ô Zone đó
            dx_max = config.ROOM_WIDTH / config.GRID_COLS / 2.0
            dy_max = config.ROOM_LENGTH / config.GRID_ROWS / 2.0
            
            sx = zx + np.random.uniform(-dx_max * 0.7, dx_max * 0.7)
            sy = zy + np.random.uniform(-dy_max * 0.7, dy_max * 0.7)
            
            rssi_sample = []
            for (ax, ay) in anchor_positions:
                dist = np.sqrt((sx - ax)**2 + (sy - ay)**2)
                dist = max(dist, 0.3)  # Tránh dist = 0
                
                # Log-distance path loss
                mean_rssi = config.RSSI_AT_1M - 10.0 * config.PATH_LOSS_EXPONENT * np.log10(dist)
                # Thêm nhiễu Gaussian (Shadowing & Multipath)
                actual_rssi = mean_rssi + np.random.normal(0, noise_std)
                rssi_sample.append(actual_rssi)
                
            X.append(rssi_sample)
            y.append(zone_id)
            
    return np.array(X, dtype=float), np.array(y, dtype=int)

"""
KHUNG MÔ HÌNH HỒI QUY TRỰC TIẾP TỌA ĐỘ (DIRECT COORDINATE REGRESSION LOCALIZER)
Đầu vào: Chuỗi RSSI theo thời gian [RSSI_A1, RSSI_A2, RSSI_A3] (hoặc thêm A4).
Đầu ra: Tọa độ liên tục (x, y) trong phòng 4m x 5m.

Kiến trúc dạng pluggable:
  Chuỗi RSSI thô -> Preprocessor (raw / median / ma / [sẵn sàng cắm Kalman 1D])
                 -> Sliding Window Buffer (W bước thời gian)
                 -> Regressor (KNN / Random Forest / MLP / SVR)
                 -> Boundary Clamping -> (x, y)
"""

from collections import deque
import os
import sys
import time
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ==============================================================================
# 1. CÁC BỘ TIỀN XỬ LÝ CHUỖI RSSI (PLUGGABLE PREPROCESSORS)
# ==============================================================================
class BaseRSSIPreprocessor:
    """Lớp cơ sở cho bộ tiền xử lý chuỗi vector RSSI theo từng kênh Anchor."""

    def __init__(self, num_anchors=len(config.ANCHOR_IDS)):
        self.num_anchors = int(num_anchors)

    def update(self, rssi_vec):
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError


class RawPreprocessor(BaseRSSIPreprocessor):
    """Giữ nguyên giá trị RSSI thô (Baseline)."""

    def update(self, rssi_vec):
        return np.asarray(rssi_vec, dtype=float).copy()

    def reset(self):
        pass


class RollingMedianPreprocessor(BaseRSSIPreprocessor):
    """Lọc trung vị trượt (Rolling Median) độc lập trên từng Anchor để cắt gai Fast Fading."""

    def __init__(self, num_anchors=len(config.ANCHOR_IDS), window=3):
        super().__init__(num_anchors)
        self.window = max(1, int(window))
        self.buffers = [deque(maxlen=self.window) for _ in range(self.num_anchors)]

    def update(self, rssi_vec):
        vec = np.asarray(rssi_vec, dtype=float)
        out = np.empty(self.num_anchors, dtype=float)
        for i in range(self.num_anchors):
            self.buffers[i].append(float(vec[i]))
            out[i] = float(np.median(self.buffers[i]))
        return out

    def reset(self):
        for buf in self.buffers:
            buf.clear()


class MovingAveragePreprocessor(BaseRSSIPreprocessor):
    """Lọc trung bình trượt (Moving Average) độc lập trên từng Anchor."""

    def __init__(self, num_anchors=len(config.ANCHOR_IDS), window=3):
        super().__init__(num_anchors)
        self.window = max(1, int(window))
        self.buffers = [deque(maxlen=self.window) for _ in range(self.num_anchors)]

    def update(self, rssi_vec):
        vec = np.asarray(rssi_vec, dtype=float)
        out = np.empty(self.num_anchors, dtype=float)
        for i in range(self.num_anchors):
            self.buffers[i].append(float(vec[i]))
            out[i] = float(np.mean(self.buffers[i]))
        return out

    def reset(self):
        for buf in self.buffers:
            buf.clear()


def create_preprocessor(name, num_anchors=len(config.ANCHOR_IDS)):
    """Khởi tạo bộ tiền xử lý theo tên: 'raw', 'median3', 'ma3', 'kalman1d', 'dual_kalman'."""
    key = (name or "raw").lower()
    if key == "raw":
        return RawPreprocessor(num_anchors=num_anchors)
    if key in ("median", "median3"):
        return RollingMedianPreprocessor(num_anchors=num_anchors, window=3)
    if key == "median5":
        return RollingMedianPreprocessor(num_anchors=num_anchors, window=5)
    if key in ("ma", "ma3"):
        return MovingAveragePreprocessor(num_anchors=num_anchors, window=3)
    if key == "ma5":
        return MovingAveragePreprocessor(num_anchors=num_anchors, window=5)
    if key in ("kalman", "kalman1d"):
        from core.kalman1d import AnchorKalmanBank
        return AnchorKalmanBank(anchor_ids=config.ANCHOR_IDS[:num_anchors], use_median=False)
    if key in ("dual_kalman", "dual"):
        from core.kalman1d import AnchorKalmanBank
        return AnchorKalmanBank(anchor_ids=config.ANCHOR_IDS[:num_anchors], use_median=True)
    raise ValueError(
        f"Preprocessor không hợp lệ: {name}. Hỗ trợ: raw, median3, median5, ma3, ma5, kalman1d, dual_kalman."
    )


# ==============================================================================
# 2. BỘ ĐỆM CỬA SỔ TRƯỢT THỜI GIAN (SLIDING WINDOW FEATURES)
# ==============================================================================
class SlidingWindowBuffer:
    """Ghép W vector RSSI gần nhất thành 1 vector đặc trưng chiều (num_anchors * W)."""

    def __init__(self, num_anchors=len(config.ANCHOR_IDS), window_size=1):
        self.num_anchors = int(num_anchors)
        self.window_size = max(1, int(window_size))
        self.frames = deque(maxlen=self.window_size)

    def push(self, vec):
        arr = np.asarray(vec, dtype=float).reshape(self.num_anchors)
        if len(self.frames) == 0 and self.window_size > 1:
            # Khởi tạo lấp đầy bằng khung đầu tiên để dự đoán ngay ở bước 1
            for _ in range(self.window_size - 1):
                self.frames.append(arr.copy())
        self.frames.append(arr.copy())
        return np.concatenate(list(self.frames), axis=0)

    def reset(self):
        self.frames.clear()


def _iter_group_slices(n_samples, group_ids):
    """Tách các đoạn chỉ số liên tiếp có cùng group_id để không nối chéo dữ liệu."""
    if group_ids is None:
        yield 0, n_samples
        return

    g = np.asarray(group_ids)
    if len(g) != n_samples:
        raise ValueError("Độ dài group_ids phải bằng số mẫu X.")
    if n_samples == 0:
        return

    start = 0
    for i in range(1, n_samples):
        if g[i] != g[start]:
            yield start, i
            start = i
    yield start, n_samples


def build_windowed_dataset(X, y, window_size=1, group_ids=None):
    """
    Chuyển chuỗi mẫu (N, A) -> ma trận đặc trưng cửa sổ trượt (M, A * W) và nhãn (M, 2).
    Nếu group_ids được cung cấp, cửa sổ trượt không bao giờ cắt ngang hai nhóm khác nhau.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    window_size = max(1, int(window_size))

    if window_size == 1:
        return X, y

    X_out = []
    y_out = []
    for start, end in _iter_group_slices(len(X), group_ids):
        seg_len = end - start
        if seg_len >= window_size:
            for idx in range(start + window_size - 1, end):
                feat = X[idx - window_size + 1 : idx + 1].reshape(-1)
                X_out.append(feat)
                y_out.append(y[idx])
        else:
            # Nếu đoạn ngắn hơn window_size, lặp phần tử đầu để giữ dữ liệu
            buf = SlidingWindowBuffer(num_anchors=X.shape[1], window_size=window_size)
            for idx in range(start, end):
                X_out.append(buf.push(X[idx]))
                y_out.append(y[idx])

    return np.asarray(X_out, dtype=float), np.asarray(y_out, dtype=float)


# ==============================================================================
# 3. MÔ HÌNH HỒI QUY TRỰC TIẾP TỌA ĐỘ (DIRECT COORDINATE LOCALIZER)
# ==============================================================================
class DirectCoordinateLocalizer:
    """
    Mô hình nhận chuỗi RSSI [A1, A2, A3] (hoặc kèm A4) và dự đoán trực tiếp (x, y).
    Hỗ trợ: 'knn', 'rf', 'mlp', 'svr'.
    """

    SUPPORTED_MODELS = ("knn", "rf", "mlp", "svr")

    def __init__(self, model_type="rf", preprocessor="raw", window_size=1, anchor_ids=None):
        self.model_type = model_type.lower()
        if self.model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"model_type '{model_type}' không hợp lệ. Chọn một trong: {self.SUPPORTED_MODELS}")

        self.preprocessor_name = (preprocessor or "raw").lower()
        self.window_size = max(1, int(window_size))
        self.anchor_ids = list(anchor_ids) if anchor_ids is not None else list(config.ANCHOR_IDS)
        self.num_anchors = len(self.anchor_ids)

        self.preprocessor = create_preprocessor(self.preprocessor_name, num_anchors=self.num_anchors)
        self.window_buffer = SlidingWindowBuffer(num_anchors=self.num_anchors, window_size=self.window_size)
        self.regressor = self._build_regressor(self.model_type)
        self._last_valid_rssi = np.full(self.num_anchors, -95.0, dtype=float)
        self.is_trained = False

    @staticmethod
    def _build_regressor(model_type):
        if model_type == "knn":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("reg", KNeighborsRegressor(n_neighbors=7, weights="distance")),
            ])
        if model_type == "rf":
            return RandomForestRegressor(
                n_estimators=150,
                max_depth=12,
                random_state=42,
                n_jobs=1,
            )
        if model_type == "mlp":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("reg", MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    max_iter=500,
                    early_stopping=True,
                    random_state=42,
                )),
            ])
        if model_type == "svr":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("reg", MultiOutputRegressor(SVR(C=10.0, gamma="scale"))),
            ])
        raise ValueError(f"Unsupported model_type: {model_type}")

    def _preprocess_training_matrix(self, X, group_ids=None):
        X = np.asarray(X, dtype=float)
        X_proc = np.empty_like(X, dtype=float)
        proc = create_preprocessor(self.preprocessor_name, num_anchors=self.num_anchors)
        for start, end in _iter_group_slices(len(X), group_ids):
            proc.reset()
            for idx in range(start, end):
                X_proc[idx] = proc.update(X[idx])
        return X_proc

    def fit(self, X, y, group_ids=None):
        """Huấn luyện mô hình hồi quy trên tập (X: (N, num_anchors), y: (N, 2))."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.num_anchors:
            raise ValueError(f"X phải có shape (N, {self.num_anchors}), nhận được {X.shape}")
        if y.ndim != 2 or y.shape[1] != 2:
            raise ValueError(f"y phải có shape (N, 2), nhận được {y.shape}")

        X_proc = self._preprocess_training_matrix(X, group_ids=group_ids)
        X_feat, y_feat = build_windowed_dataset(X_proc, y, window_size=self.window_size, group_ids=group_ids)
        self.regressor.fit(X_feat, y_feat)
        self.is_trained = True
        self.reset()
        return self

    def _to_vector_and_missing(self, raw_rssi):
        kalman_mode = self.preprocessor_name in ("kalman", "kalman1d", "dual_kalman", "dual")
        num_missing = 0
        if isinstance(raw_rssi, dict):
            vec = np.empty(self.num_anchors, dtype=float)
            for i, aid in enumerate(self.anchor_ids):
                val = raw_rssi.get(aid)
                if val is not None and np.isfinite(float(val)):
                    fval = float(val)
                    self._last_valid_rssi[i] = fval
                    vec[i] = fval
                else:
                    num_missing += 1
                    vec[i] = np.nan if kalman_mode else self._last_valid_rssi[i]
            return vec, num_missing

        arr_raw = np.asarray(raw_rssi, dtype=float).reshape(self.num_anchors)
        vec = np.empty(self.num_anchors, dtype=float)
        for i in range(self.num_anchors):
            if np.isfinite(arr_raw[i]):
                self._last_valid_rssi[i] = float(arr_raw[i])
                vec[i] = float(arr_raw[i])
            else:
                num_missing += 1
                vec[i] = np.nan if kalman_mode else self._last_valid_rssi[i]
        return vec, num_missing

    def _to_vector(self, raw_rssi):
        vec, _ = self._to_vector_and_missing(raw_rssi)
        return vec

    def _estimate_uncertainty(self, feat):
        """Ước lượng độ bất định (mét) trực tiếp từ mô hình hồi quy (tối ưu tốc độ < 1ms)."""
        if self.model_type == "rf" and hasattr(self.regressor, "estimators_"):
            f32 = np.asarray(feat, dtype=np.float32)
            tree_preds = np.asarray(
                [est.tree_.predict(f32)[0, :, 0] for est in self.regressor.estimators_],
                dtype=float,
            )
            var_xy = np.var(tree_preds, axis=0)
            u = float(np.sqrt(np.sum(var_xy)))
            return float(np.clip(u, 0.05, 2.5))

        if self.model_type == "knn" and hasattr(self.regressor, "named_steps"):
            scaler = self.regressor.named_steps.get("scaler")
            reg = self.regressor.named_steps.get("reg")
            if scaler is not None and reg is not None:
                dists, _ = reg.kneighbors(scaler.transform(feat))
                mean_d = float(np.mean(dists[0]))
                return float(np.clip(mean_d * 0.45, 0.15, 2.0))

        return 0.0

    def predict_step(self, raw_rssi):
        """Dự đoán tọa độ (x, y) + độ bất định cho 1 khung RSSI đến theo thời gian thực."""
        if not self.is_trained:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() hoặc load() trước.")

        t0 = time.perf_counter()
        raw_vec, num_missing = self._to_vector_and_missing(raw_rssi)
        filtered_vec = self.preprocessor.update(raw_vec)
        feat = self.window_buffer.push(filtered_vec).reshape(1, -1)

        pred = self.regressor.predict(feat)[0]
        x, y = config.project_to_walkable(pred[0], pred[1])
        uncertainty_m = self._estimate_uncertainty(feat)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "pos": (round(x, 4), round(y, 4)),
            "uncertainty_m": round(uncertainty_m, 4),
            "num_missing": int(num_missing),
            "filtered_rssi": {aid: round(float(filtered_vec[i]), 2) for i, aid in enumerate(self.anchor_ids)},
            "latency_ms": round(latency_ms, 3),
        }

    def predict_sequence(self, rssi_sequence, reset_state=True):
        """Dự đoán cả chuỗi đầu vào theo đúng thứ tự thời gian, trả về (coords (T, 2), avg_latency_ms)."""
        if reset_state:
            self.reset()
        preds = []
        latencies = []
        for frame in rssi_sequence:
            res = self.predict_step(frame)
            preds.append(res["pos"])
            latencies.append(res["latency_ms"])
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        return np.asarray(preds, dtype=float), avg_lat

    def reset(self):
        self.preprocessor.reset()
        self.window_buffer.reset()
        self._last_valid_rssi.fill(-95.0)

    def _to_payload(self):
        return {
            "model_type": self.model_type,
            "preprocessor_name": self.preprocessor_name,
            "window_size": self.window_size,
            "anchor_ids": self.anchor_ids,
            "regressor": self.regressor,
            "is_trained": self.is_trained,
        }

    @classmethod
    def _from_payload(cls, payload):
        obj = cls(
            model_type=payload["model_type"],
            preprocessor=payload["preprocessor_name"],
            window_size=payload["window_size"],
            anchor_ids=payload["anchor_ids"],
        )
        obj.regressor = payload["regressor"]
        obj.is_trained = payload["is_trained"]
        return obj

    def save(self, filepath):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        joblib.dump(self._to_payload(), filepath)

    @classmethod
    def load(cls, filepath):
        return cls._from_payload(joblib.load(filepath))


# ==============================================================================
# 4. PIPELINE LAI ĐẦY ĐỦ: REGRESSOR (+ ĐỘ BẤT ĐỊNH) + GEODESIC HMM
# ==============================================================================
class HybridLocalizationPipeline:
    """
    Kết hợp trọn vẹn:
      Preprocess (Dual Kalman 1D) -> DirectCoordinateLocalizer (pos + uncertainty)
      -> MapConstrainedHMM (ràng buộc đồ thị trắc địa mặt bằng thật).
    """

    def __init__(self, localizer, hmm=None, hmm_kwargs=None):
        from core.regression_hmm import MapConstrainedHMM

        self.localizer = localizer
        self.hmm_kwargs = dict(hmm_kwargs) if hmm_kwargs is not None else {}
        self.hmm = hmm if hmm is not None else MapConstrainedHMM(**self.hmm_kwargs)

    def reset(self):
        self.localizer.reset()
        self.hmm.reset()

    def predict_step(self, raw_rssi, dt_sec=None):
        reg_res = self.localizer.predict_step(raw_rssi)
        hmm_res = self.hmm.step(
            reg_res["pos"],
            uncertainty_m=reg_res["uncertainty_m"],
            num_missing=reg_res["num_missing"],
            dt_sec=dt_sec,
        )
        total_lat = round(float(reg_res["latency_ms"]) + float(hmm_res["latency_ms"]), 3)
        return {
            "pos": hmm_res["pos"],
            "raw_pos": reg_res["pos"],
            "region": hmm_res["region"],
            "uncertainty_m": reg_res["uncertainty_m"],
            "num_missing": reg_res["num_missing"],
            "effective_sigma": hmm_res["effective_sigma"],
            "belief": hmm_res["belief"],
            "map_state": hmm_res["map_state"],
            "filtered_rssi": reg_res["filtered_rssi"],
            "latency_ms": total_lat,
        }

    def predict_sequence(self, rssi_sequence, reset_state=True):
        if reset_state:
            self.reset()
        hmm_preds = []
        raw_preds = []
        latencies = []
        for frame in rssi_sequence:
            res = self.predict_step(frame)
            hmm_preds.append(res["pos"])
            raw_preds.append(res["raw_pos"])
            latencies.append(res["latency_ms"])
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        return np.asarray(hmm_preds, dtype=float), np.asarray(raw_preds, dtype=float), avg_lat

    def save(self, filepath):
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        payload = {
            "pipeline_type": "hybrid_regression_geodesic_hmm",
            "localizer": self.localizer._to_payload(),
            "hmm_kwargs": self.hmm_kwargs,
        }
        joblib.dump(payload, filepath)

    @classmethod
    def load(cls, filepath):
        payload = joblib.load(filepath)
        if "localizer" in payload:
            loc = DirectCoordinateLocalizer._from_payload(payload["localizer"])
            return cls(loc, hmm_kwargs=payload.get("hmm_kwargs", {}))
        # Tương thích nếu nạp file direct_regressor.joblib cũ
        loc = DirectCoordinateLocalizer._from_payload(payload)
        return cls(loc)

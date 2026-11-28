"""
TẦNG 2: BỘ LỌC KALMAN 1D & DUAL-STAGE (ROLLING MEDIAN + KALMAN 1D) CHO TỪNG ANCHOR
Xử lý độc lập từng kênh RSSI [A1, A2, A3]:
  - Tự động xử lý gói bị rớt (None / NaN) bằng pha Predict-Only (P += Q, giữ x mượt).
  - Cổng khử gai 3-sigma thích nghi (Huber-like R inflation): triệt xung nhọn Fast Fading
    nhưng vẫn bám theo khi người di chuyển thật (không bị khóa chết trạng thái).
"""

from collections import deque
import math
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _is_valid_rssi(val):
    if val is None:
        return False
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(fval)


class KalmanFilter1D:
    """Bộ lọc Kalman 1 chiều cho 1 kênh RSSI Anchor với cổng khử nhiễu đột biến."""

    def __init__(self, q=0.35, r=25.0, gate_sigma=3.0, initial_cov=100.0):
        self.q = float(q)
        self.r = max(1e-3, float(r))
        self.gate_sigma = float(gate_sigma)
        self.initial_cov = float(initial_cov)
        self.x = None
        self.p = self.initial_cov

    def reset(self):
        self.x = None
        self.p = self.initial_cov

    def update(self, measurement):
        """
        Cập nhật 1 bước đo RSSI.
        Nếu measurement là None / NaN -> chỉ chạy bước dự đoán (tăng P, giữ nguyên x).
        """
        if not _is_valid_rssi(measurement):
            if self.x is None:
                return -95.0
            self.p += self.q
            return float(self.x)

        z = float(measurement)
        if self.x is None:
            self.x = z
            self.p = min(self.r, self.initial_cov)
            return float(self.x)

        # 1. Predict
        p_pred = self.p + self.q

        # 2. Adaptive 3-sigma Innovation Gate (triệt xung gai nhưng không khóa chết bước nhảy thật)
        innov = z - self.x
        innov_std = math.sqrt(p_pred + self.r)
        r_eff = self.r
        if self.gate_sigma > 0.0 and innov_std > 1e-9:
            ratio = abs(innov) / (self.gate_sigma * innov_std)
            if ratio > 1.0:
                r_eff = self.r * (ratio * ratio)

        # 3. Update
        k_gain = p_pred / (p_pred + r_eff)
        self.x = self.x + k_gain * innov
        self.p = (1.0 - k_gain) * p_pred
        return float(self.x)


class DualStageAnchorFilter:
    """
    Bộ lọc Dual-Stage cho 1 kênh Anchor:
      Stage 1: Rolling Median (cửa sổ `median_window`) cắt gai 1 mẫu trên tín hiệu hợp lệ.
      Stage 2: KalmanFilter1D làm mượt nhiễu Gauss và giữ trạng thái khi rớt gói (None/NaN).
    """

    def __init__(self, q=0.35, r=25.0, median_window=3, gate_sigma=3.0):
        self.median_window = max(1, int(median_window))
        self.med_buf = deque(maxlen=self.median_window)
        self.kalman = KalmanFilter1D(q=q, r=r, gate_sigma=gate_sigma)

    def reset(self):
        self.med_buf.clear()
        self.kalman.reset()

    def update(self, measurement):
        if not _is_valid_rssi(measurement):
            return self.kalman.update(None)
        self.med_buf.append(float(measurement))
        med_val = float(np.median(self.med_buf))
        return self.kalman.update(med_val)


class AnchorKalmanBank:
    """
    Ngân hàng bộ lọc Kalman độc lập cho từng Anchor [A1, A2, A3] (hoặc A4),
    đọc cấu hình R, Q đã hiệu chỉnh từ `config.KALMAN_PARAMS`.
    Tương thích trực tiếp chuẩn Preprocessor (`update(vec)`, `reset()`) của `core/localizer.py`.
    """

    def __init__(self, anchor_ids=None, kalman_params=None, use_median=True):
        self.anchor_ids = list(anchor_ids) if anchor_ids is not None else list(config.ANCHOR_IDS)
        self.num_anchors = len(self.anchor_ids)
        self.use_median = bool(use_median)

        params_cfg = (
            kalman_params
            if kalman_params is not None
            else getattr(config, "KALMAN_PARAMS", {})
        )
        self.filters = []
        for aid in self.anchor_ids:
            p = params_cfg.get(aid, {})
            q = float(p.get("Q", 0.35))
            r = float(p.get("R", 25.0))
            gate = float(p.get("gate_sigma", 3.0))
            if self.use_median:
                self.filters.append(DualStageAnchorFilter(q=q, r=r, median_window=3, gate_sigma=gate))
            else:
                self.filters.append(KalmanFilter1D(q=q, r=r, gate_sigma=gate))

    def update(self, rssi_vec):
        out = np.empty(self.num_anchors, dtype=float)
        for i in range(self.num_anchors):
            val = rssi_vec[i] if i < len(rssi_vec) else None
            out[i] = self.filters[i].update(val)
        return out

    def reset(self):
        for flt in self.filters:
            flt.reset()

"""
M2: MÔ HÌNH MARKOV ẨN RÀNG BUỘC BẢN ĐỒ TRẮC ĐỊA (MAP-CONSTRAINED GEODESIC HMM)
Cầu nối giữa tọa độ dự đoán thô của Regressor (+ độ bất định) với tri thức
về vật cản, cửa ra vào và động học đi bộ trong mặt bằng phòng thực tế.
"""

import math
import os
import sys
import time

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.map_graph import get_default_map_graph


class MapConstrainedHMM:
    """
    HMM đệ quy trên đồ thị đi lại được WalkableMapGraph:
      - Ma trận chuyển tiếp A dựa trên khoảng cách trắc địa d_geo (chặn đi xuyên tường/tủ).
      - Emission thích nghi theo độ bất định mô hình ML và số Anchor bị rớt gói (null).
      - Giải mã Local-Mode Geodesic Centroid (online) và Viterbi (offline).
    """

    def __init__(
        self,
        map_graph=None,
        dt_nominal=0.2,
        stay_prob=0.55,
        sigma_move=0.25,
        max_step=0.55,
        recover_floor=1e-5,
        sigma_reg=0.65,
        uncertainty_scale=1.0,
        miss_penalty=0.45,
        local_radius=0.60,
        emission_floor=1e-6,
    ):
        self.graph = map_graph if map_graph is not None else get_default_map_graph()
        self.num_states = self.graph.num_states
        self.states = self.graph.states

        self.dt_nominal = float(dt_nominal)
        self.stay_prob = float(stay_prob)
        self.sigma_move = float(sigma_move)
        self.max_step = float(max_step)
        self.recover_floor = float(recover_floor)
        self.sigma_reg = float(sigma_reg)
        self.uncertainty_scale = float(uncertainty_scale)
        self.miss_penalty = float(miss_penalty)
        self.local_radius = float(local_radius)
        self.emission_floor = float(emission_floor)

        self.A = self._build_transition_matrix()
        self._AT_powers = {1: self.A.T.copy()}
        self.belief = np.ones(self.num_states, dtype=float) / self.num_states
        self._initialized = False

    def _build_transition_matrix(self):
        n = self.num_states
        gdist = self.graph.geodesic_dist
        A = np.full((n, n), self.recover_floor, dtype=float)

        for i in range(n):
            d_row = gdist[i]
            nbr_mask = (d_row > 0.0) & (d_row <= self.max_step)
            if np.any(nbr_mask):
                w = np.exp(-0.5 * (d_row[nbr_mask] / self.sigma_move) ** 2)
                w_sum = float(np.sum(w))
                if w_sum > 0.0:
                    w = w * ((1.0 - self.stay_prob) / w_sum)
                A[i, nbr_mask] += w
                A[i, i] = self.stay_prob
            else:
                A[i, i] = 1.0

            row_sum = float(np.sum(A[i]))
            if row_sum > 0.0:
                A[i, :] /= row_sum
        return A

    def reset(self, init_pos=None):
        """Reset trạng thái niềm tin về đều hoặc tập trung quanh init_pos."""
        if init_pos is None:
            self.belief = np.ones(self.num_states, dtype=float) / self.num_states
            self._initialized = False
        else:
            em, _ = self.compute_emission(init_pos, uncertainty_m=0.0, num_missing=0)
            self.belief = em / float(np.sum(em))
            self._initialized = True

    def compute_emission(self, pred_xy, uncertainty_m=0.0, num_missing=0):
        """
        Chuyển tọa độ thô từ Regressor thành phân phối quan sát trên N nút hợp lệ,
        có tự động mở rộng phương sai khi mẫu có độ bất định cao hoặc thiếu Anchor.
        """
        px, py = float(pred_xy[0]), float(pred_xy[1])
        u = max(0.0, float(uncertainty_m))
        n_miss = max(0, int(num_missing))

        sigma_eff = math.sqrt(
            self.sigma_reg ** 2
            + (self.uncertainty_scale * u) ** 2
            + n_miss * (self.miss_penalty ** 2)
        )
        sigma_eff = max(0.20, sigma_eff)

        dx = self.states[:, 0] - px
        dy = self.states[:, 1] - py
        d2 = dx * dx + dy * dy
        em = np.exp(-0.5 * d2 / (sigma_eff * sigma_eff)) + self.emission_floor
        return em, float(sigma_eff)

    def _get_AT_power(self, k):
        k = max(1, min(10, int(k)))
        mat = self._AT_powers.get(k)
        if mat is None:
            prev = self._get_AT_power(k - 1)
            mat = self._AT_powers[1] @ prev
            self._AT_powers[k] = mat
        return mat

    def predict_prior(self, dt_sec=None):
        """Lan truyền prior qua ma trận chuyển tiếp (hỗ trợ nới bước khi rớt gói)."""
        if dt_sec is None:
            k = 1
        else:
            k = max(1, min(10, int(round(float(dt_sec) / self.dt_nominal))))
        AT_k = self._get_AT_power(k)
        prior = AT_k @ self.belief
        total = float(np.sum(prior))
        if total > 0.0:
            prior /= total
        else:
            prior = np.ones(self.num_states, dtype=float) / self.num_states
        return prior

    def decode_local_centroid(self, belief=None):
        """
        Giải mã tọa độ theo cụm lân cận trắc địa quanh đỉnh MAP để tránh
        lỗi trung bình trọng số bị kéo xuyên tường khi belief có 2 đỉnh.
        """
        b = self.belief if belief is None else np.asarray(belief, dtype=float)
        i_star = int(np.argmax(b))
        local_idx = self.graph.get_local_neighbors(i_star, radius_m=self.local_radius)
        if len(local_idx) == 0:
            sx, sy = self.states[i_star]
            return config.project_to_walkable(sx, sy), i_star

        weights = b[local_idx]
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0:
            sx, sy = self.states[i_star]
            return config.project_to_walkable(sx, sy), i_star

        cx = float(np.sum(weights * self.states[local_idx, 0]) / w_sum)
        cy = float(np.sum(weights * self.states[local_idx, 1]) / w_sum)
        return config.project_to_walkable(cx, cy), i_star

    def step(self, pred_xy, uncertainty_m=0.0, num_missing=0, dt_sec=None):
        """Cập nhật HMM 1 bước thời gian thực cho tọa độ dự đoán mới."""
        t0 = time.perf_counter()
        raw_x, raw_y = float(pred_xy[0]), float(pred_xy[1])
        emission, sigma_eff = self.compute_emission((raw_x, raw_y), uncertainty_m, num_missing)

        if not self._initialized:
            em_sum = float(np.sum(emission))
            self.belief = emission / em_sum if em_sum > 0 else np.ones(self.num_states) / self.num_states
            self._initialized = True
        else:
            prior = self.predict_prior(dt_sec=dt_sec)
            posterior = emission * prior
            post_sum = float(np.sum(posterior))
            if post_sum > 0.0 and np.isfinite(post_sum):
                self.belief = posterior / post_sum
            else:
                self.belief = prior

        (x_out, y_out), map_state = self.decode_local_centroid(self.belief)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "pos": (round(x_out, 4), round(y_out, 4)),
            "raw_pos": (round(raw_x, 4), round(raw_y, 4)),
            "map_state": map_state,
            "region": config.get_region_name(x_out, y_out),
            "belief": self.belief.copy(),
            "effective_sigma": round(sigma_eff, 4),
            "latency_ms": round(latency_ms, 4),
        }

    def viterbi_decode(self, pred_sequence, uncertainties=None, num_missings=None):
        """Giải mã toàn chuỗi quỹ đạo tối ưu toàn cục (offline) bằng log-Viterbi."""
        T = len(pred_sequence)
        if T == 0:
            return np.empty(0, dtype=int), np.empty((0, 2), dtype=float)

        n = self.num_states
        logA = np.log(np.clip(self.A, 1e-12, 1.0))
        prev = np.zeros((T, n), dtype=int)

        u0 = uncertainties[0] if uncertainties is not None else 0.0
        m0 = num_missings[0] if num_missings is not None else 0
        em0, _ = self.compute_emission(pred_sequence[0], u0, m0)
        dp = np.log(np.clip(em0, 1e-12, 1.0))

        for t in range(1, T):
            ut = uncertainties[t] if uncertainties is not None else 0.0
            mt = num_missings[t] if num_missings is not None else 0
            emt, _ = self.compute_emission(pred_sequence[t], ut, mt)
            scores = dp[:, None] + logA
            best_prev = np.argmax(scores, axis=0)
            prev[t] = best_prev
            dp = scores[best_prev, np.arange(n)] + np.log(np.clip(emt, 1e-12, 1.0))

        states_idx = np.empty(T, dtype=int)
        states_idx[-1] = int(np.argmax(dp))
        for t in range(T - 1, 0, -1):
            states_idx[t - 1] = prev[t, states_idx[t]]

        coords_xy = self.states[states_idx].copy()
        return states_idx, coords_xy

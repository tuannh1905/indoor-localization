"""
BỘ ĐỊNH VỊ PHÂN LOẠI 6 ZONE CHÍNH — RANDOM FOREST (150 CÂY) + `EnvMax-6` (6 ĐẶC TRƯNG) + MA TRẬN 6×6
(Chế độ chốt tâm Zone: vị trí hiển thị cố định tại tâm Zone đang đứng, tối ưu độ chuẩn & độ bền ±3 dB)

Thiết kế 6 đặc trưng tối giản (`EnvMax-6`) bằng lấy ĐỈNH MAX trên cửa sổ trượt `W = 5` khung (`2.0 s` @ `400 ms`)
của kênh `rssi_max` on-chip (tự động fallback sang `rssi` khi dùng file CSV 3 cột cũ):
  • 3× Đỉnh đường bao Max(W) của [A1, A2, A3] (`m1, m2, m3`)         -> bám tia truyền thẳng (LOS), loại bỏ suy hao đa đường.
  • 3× Hiệu cặp đỉnh (`m1 - m2`, `m1 - m3`, `m2 - m3`)               -> kháng lệch mức sóng chung (±3 dB) khi xoay người.

Gia cố độ bền thực tế:
  • Missing-Floor (`-92.0 dBm`) sau `>= 2` khung mất gói liên tiếp (tránh giữ giá trị cũ khi vào WC).
  • `RandomForestClassifier` (150 cây, `max_depth=10`, `min_samples_leaf=3`) — Bagging Ensemble gọn nhẹ, nhanh (~4 ms/khung).
  • Ma trận chuyển trạng thái `6×6` đối xứng (`stay_prob = 0.72`, cấm nhảy xuyên tường sang Z5)
    + Hysteresis vững (`confirm = 2`, `margin = 0.12`).
"""

from collections import deque
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.zone6_hmm import (
    DEFAULT_6Z_CSV,
    build_6zone_transition_matrix,
    infer_csv_cadence_defaults,
)


DEFAULT_WALK_6Z_CSV = os.path.join(os.path.dirname(DEFAULT_6Z_CSV), "walk_6zones.csv")


class WindowFeatureExtractor:
    """
    Trích xuất 6 đặc trưng `EnvMax-6` thời gian thực cho [A1, A2, A3] (NaN-safe + Missing-Floor).
    Lấy giá trị lớn nhất Max(W) trên kênh `rssi_max` từ chip Tag 400ms (tự fallback `rssi` ở CSV cũ).
    """

    NUM_FEATURES = 6

    def __init__(
        self,
        num_anchors=3,
        window=5,
        init_rssi=(-58.0, -61.0, -59.0),
        use_chip_max=True,
        missing_floor=-92.0,
        missing_after=2,
    ):
        self.num_anchors = int(num_anchors)
        self.window = max(2, int(window))
        self.init_rssi = np.asarray(init_rssi[: self.num_anchors], dtype=float)
        self.use_chip_max = bool(use_chip_max)
        self.missing_floor = float(missing_floor)
        self.missing_after = max(1, int(missing_after))
        self.reset()

    def reset(self):
        self._bufs = [deque(maxlen=self.window) for _ in range(self.num_anchors)]
        self._miss_cnt = [0] * self.num_anchors
        self._last_max = self.init_rssi.copy()

    def update(self, raw_vec, max_vec=None):
        for k in range(self.num_anchors):
            v = np.nan
            if self.use_chip_max and max_vec is not None and k < len(max_vec) and np.isfinite(max_vec[k]):
                v = float(max_vec[k])
            elif raw_vec is not None and k < len(raw_vec) and np.isfinite(raw_vec[k]):
                v = float(raw_vec[k])

            if np.isfinite(v):
                self._miss_cnt[k] = 0
                self._bufs[k].append(v)
            else:
                self._miss_cnt[k] += 1
                if self._miss_cnt[k] >= self.missing_after:
                    self._bufs[k].append(self.missing_floor)

            if len(self._bufs[k]) > 0:
                self._last_max[k] = float(np.max(self._bufs[k]))

        em = self._last_max
        feat = np.array(
            [
                em[0], em[1], em[2],
                em[0] - em[1], em[0] - em[2], em[1] - em[2],
            ],
            dtype=float,
        )
        return feat, em.copy()


def extract_sequence_features(
    seq,
    window=5,
    init_rssi=(-58.0, -61.0, -59.0),
    max_seq=None,
    use_chip_max=True,
    missing_floor=-92.0,
    missing_after=2,
):
    ext = WindowFeatureExtractor(
        num_anchors=seq.shape[1],
        window=window,
        init_rssi=init_rssi,
        use_chip_max=use_chip_max,
        missing_floor=missing_floor,
        missing_after=missing_after,
    )
    feats = np.empty((len(seq), WindowFeatureExtractor.NUM_FEATURES), dtype=float)
    for t in range(len(seq)):
        mv = max_seq[t] if (max_seq is not None and t < len(max_seq)) else None
        feats[t], _ = ext.update(seq[t], max_vec=mv)
    return feats


class Zone6MLLocalizer:
    """Bộ phân loại 6 Zone bằng RandomForest (150 cây) + `EnvP75-6` (6 đặc trưng) + Ma trận chuyển 6×6."""

    def __init__(
        self,
        classifier,
        window=5,
        init_rssi=(-58.0, -61.0, -59.0),
        use_chip_max=True,
        missing_floor=-92.0,
        missing_after=2,
        prob_power=0.65,
        stay_prob=0.72,
        recovery_eps=0.01,
        hyst_margin=0.12,
        hyst_confirm=2,
        dt_nominal=None,
        fit_info=None,
    ):
        self.anchor_ids = list(config.ANCHOR_IDS)
        self.num_anchors = len(self.anchor_ids)
        self.num_zones = int(config.NUM_ZONES_6)
        self.states = np.asarray(
            [config.ZONE6_CENTERS[z] for z in range(self.num_zones)],
            dtype=float,
        )
        self.adjacency = dict(config.ZONE6_ADJACENCY)

        self.classifier = classifier
        self.window = max(2, int(window))
        self.init_rssi = np.asarray(init_rssi, dtype=float)
        self.use_chip_max = bool(use_chip_max)
        self.extractor = WindowFeatureExtractor(
            num_anchors=self.num_anchors,
            window=self.window,
            init_rssi=self.init_rssi,
            use_chip_max=self.use_chip_max,
            missing_floor=missing_floor,
            missing_after=missing_after,
        )

        self.prob_power = float(np.clip(prob_power, 0.25, 1.0))
        self.stay_prob = float(stay_prob)
        self.recovery_eps = float(recovery_eps)
        self.hyst_margin = max(0.0, float(hyst_margin))
        self.hyst_confirm = max(1, int(hyst_confirm))
        dt_def = config.SAMPLE_WINDOW_MS / 1000.0 if dt_nominal is None else float(dt_nominal)
        self.dt_nominal = max(0.05, dt_def)
        self.fit_info = dict(fit_info or {})

        self.A = build_6zone_transition_matrix(
            stay_prob=self.stay_prob,
            recovery_eps=self.recovery_eps,
            adjacency=self.adjacency,
            symmetric=True,
        )
        self._AT = self.A.T.copy()
        self.reset()

    def display_name(self):
        extra = "+Walk" if self.fit_info.get("used_walk_data") else ""
        src = "Max" if self.use_chip_max else "RSSI"
        return f"6-Zone ML: RF-150{extra} (6F-{src}-W{self.window}, Fixed Center)"

    def reset(self):
        self.extractor.reset()
        self.belief = np.full(self.num_zones, 1.0 / float(self.num_zones), dtype=float)
        self._initialized = False
        self._active_zone = None
        self._pending_zone = None
        self._pending_count = 0

    def _parse_vec(self, raw_obj):
        vec = np.full(self.num_anchors, np.nan, dtype=float)
        if raw_obj is None:
            return vec
        if isinstance(raw_obj, dict):
            for k, aid in enumerate(self.anchor_ids):
                v = raw_obj.get(aid)
                try:
                    fv = float(v) if v is not None else np.nan
                except (TypeError, ValueError):
                    fv = np.nan
                if np.isfinite(fv):
                    vec[k] = fv
        else:
            arr = list(raw_obj)
            for k in range(self.num_anchors):
                if k < len(arr):
                    try:
                        fv = float(arr[k]) if arr[k] is not None else np.nan
                    except (TypeError, ValueError):
                        fv = np.nan
                    if np.isfinite(fv):
                        vec[k] = fv
        return vec

    def _parse_frame(self, raw_rssi, rssi_max=None):
        """
        Hỗ trợ linh hoạt cả 3 kiểu đầu vào:
          1. Gói JSON đầy đủ từ Tag ESP32-S3: `{"rssi": {...}, "rssi_max": {...}, ...}`
          2. Dict đơn giản: `{"A1": -55.0, "A2": -60.0, "A3": -58.0}` (+ `rssi_max` tùy chọn)
          3. List/ndarray: `[-55.0, -60.0, -58.0]`
        """
        if isinstance(raw_rssi, dict) and ("rssi" in raw_rssi or "rssi_max" in raw_rssi or "vector" in raw_rssi):
            inner_rssi = raw_rssi.get("rssi")
            if inner_rssi is None:
                inner_rssi = raw_rssi.get("vector")
            if rssi_max is None:
                rssi_max = raw_rssi.get("rssi_max")
            raw_vec = self._parse_vec(inner_rssi)
        else:
            raw_vec = self._parse_vec(raw_rssi)

        max_vec = self._parse_vec(rssi_max) if rssi_max is not None else None
        return raw_vec, max_vec

    def _update_zone_with_hysteresis(self, belief):
        """Khóa vững nhãn Zone khi đứng yên; chỉ chuyển khi Zone mới dẫn chắc."""
        cand = int(np.argmax(belief))
        if self._active_zone is None:
            self._active_zone = cand
            self._pending_zone = None
            self._pending_count = 0
            return cand

        if cand == self._active_zone:
            self._pending_zone = None
            self._pending_count = 0
            return self._active_zone

        lead = float(belief[cand] - belief[self._active_zone])
        if lead >= 0.35:
            self._active_zone = cand
            self._pending_zone = None
            self._pending_count = 0
            return self._active_zone

        if cand == self._pending_zone:
            self._pending_count += 1
        else:
            self._pending_zone = cand
            self._pending_count = 1

        if self._pending_count >= self.hyst_confirm and lead >= self.hyst_margin:
            self._active_zone = cand
            self._pending_zone = None
            self._pending_count = 0
        return self._active_zone

    def predict_step(self, raw_rssi, dt_sec=None, rssi_max=None):
        """Chạy 1 bước phân loại 6 Zone và chốt cứng tọa độ tại đúng tâm Zone."""
        t0 = time.perf_counter()

        raw_vec, max_vec = self._parse_frame(raw_rssi, rssi_max=rssi_max)
        has_any = bool(
            np.any(np.isfinite(raw_vec))
            or (max_vec is not None and np.any(np.isfinite(max_vec)))
        )
        feat, max_vec_out = self.extractor.update(raw_vec, max_vec=max_vec)

        any_floor = any(c >= self.extractor.missing_after for c in self.extractor._miss_cnt)
        if has_any or any_floor:
            probs = self.classifier.predict_proba(feat.reshape(1, -1))[0]
            full_p = np.full(self.num_zones, 1e-4, dtype=float)
            for idx_c, cls_id in enumerate(self.classifier.classes_):
                if 0 <= int(cls_id) < self.num_zones:
                    full_p[int(cls_id)] = max(1e-4, float(probs[idx_c]))
            raw_zone = int(np.argmax(full_p))
            em = np.power(full_p, self.prob_power)
        else:
            raw_zone = self._active_zone if self._active_zone is not None else int(np.argmax(self.belief))
            em = np.ones(self.num_zones, dtype=float)

        if not self._initialized:
            prior = np.full(self.num_zones, 1.0 / float(self.num_zones), dtype=float)
            self._initialized = True
        else:
            steps = 1
            if dt_sec is not None and np.isfinite(dt_sec) and float(dt_sec) > 0.0:
                steps = max(1, min(8, int(round(float(dt_sec) / self.dt_nominal))))
            prior = self.belief
            for _ in range(steps):
                prior = self._AT @ prior

        post = prior * em
        tot = float(np.sum(post))
        self.belief = (
            (post / tot)
            if (tot > 0.0 and np.isfinite(tot))
            else np.full(self.num_zones, 1.0 / float(self.num_zones), dtype=float)
        )

        zone_id = self._update_zone_with_hysteresis(self.belief)
        zone_prob = float(self.belief[zone_id])

        # Chốt cứng tọa độ về đúng tâm Zone (không hồi quy tọa độ chi tiết)
        zx, zy = float(self.states[zone_id, 0]), float(self.states[zone_id, 1])
        raw_xy = (float(self.states[raw_zone, 0]), float(self.states[raw_zone, 1]))

        return {
            "pos": (round(zx, 4), round(zy, 4)),
            "raw_pos": (round(raw_xy[0], 4), round(raw_xy[1], 4)),
            "zone_id": zone_id,
            "raw_zone_id": raw_zone,
            "zone_name": config.ZONE6_RECTS[zone_id]["name"],
            "zone_prob": round(zone_prob, 4),
            "belief": self.belief.copy(),
            "filtered_rssi": {
                aid: (round(float(max_vec_out[k]), 2) if np.isfinite(max_vec_out[k]) else None)
                for k, aid in enumerate(self.anchor_ids)
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def predict_sequence(self, rssi_sequence, reset_state=True, dt_seq=None, max_sequence=None):
        if reset_state:
            self.reset()
        outs = []
        for i, item in enumerate(rssi_sequence):
            dt_v = dt_seq[i] if (dt_seq is not None and i < len(dt_seq)) else None
            mv = max_sequence[i] if (max_sequence is not None and i < len(max_sequence)) else None
            outs.append(self.predict_step(item, dt_sec=dt_v, rssi_max=mv))
        return outs

    @classmethod
    def from_csv(
        cls,
        csv_path=DEFAULT_6Z_CSV,
        walk_csv_path=DEFAULT_WALK_6Z_CSV,
        window=None,
        n_estimators=150,
        random_state=42,
        **kwargs,
    ):
        """
        Huấn luyện nhanh RandomForest (150 cây, ~0.12 s) trên bộ 6 đặc trưng `EnvP75-6`
        từ `data/rf_6zones.csv` (tự động gộp `data/walk_6zones.csv` nếu có).
        """
        df = pd.read_csv(csv_path)
        cad = infer_csv_cadence_defaults(df)
        win = int(cad["window"] if window is None else window)
        use_chip_max = bool(cad["has_chip_max"])
        kwargs.setdefault("dt_nominal", cad["dt_nominal"])
        kwargs.setdefault("hyst_confirm", cad["hyst_confirm"])

        aids = list(config.ANCHOR_IDS)
        cols = [f"rssi_{a}" for a in aids]
        max_cols = [f"rssi_max_{a}" for a in aids]
        ref_cols = max_cols if use_chip_max else cols

        init_rssi = []
        for col in ref_cols:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            init_rssi.append(float(vals.median()) if len(vals) > 0 else -60.0)
        init_rssi = tuple(init_rssi)

        X_parts, y_parts = [], []
        for z in range(int(config.NUM_ZONES_6)):
            sub = df[df["zone_id"] == z]
            if len(sub) == 0:
                continue
            arr = sub[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            max_arr = (
                sub[max_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                if use_chip_max
                else None
            )
            X_parts.append(
                extract_sequence_features(
                    arr,
                    window=win,
                    init_rssi=init_rssi,
                    max_seq=max_arr,
                    use_chip_max=use_chip_max,
                )
            )
            y_parts.append(np.full(len(arr), z, dtype=int))

        used_walk = False
        n_walk_rows = 0
        if walk_csv_path and os.path.exists(walk_csv_path):
            df_w = pd.read_csv(walk_csv_path)
            if len(df_w) >= 15 and "zone_id" in df_w.columns:
                w_arr = df_w[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                w_max = (
                    df_w[max_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                    if (use_chip_max and all(c in df_w.columns for c in max_cols))
                    else None
                )
                w_y = df_w["zone_id"].to_numpy(dtype=int)
                valid_w = (w_y >= 0) & (w_y < int(config.NUM_ZONES_6))
                if np.any(valid_w):
                    X_w = extract_sequence_features(
                        w_arr,
                        window=win,
                        init_rssi=init_rssi,
                        max_seq=w_max,
                        use_chip_max=use_chip_max,
                    )
                    for _ in range(2):
                        X_parts.append(X_w[valid_w])
                        y_parts.append(w_y[valid_w])
                    used_walk = True
                    n_walk_rows = int(np.sum(valid_w))

        X_train = np.vstack(X_parts)
        y_train = np.concatenate(y_parts)

        clf = RandomForestClassifier(
            n_estimators=int(n_estimators),
            max_depth=10,
            min_samples_leaf=3,
            random_state=int(random_state),
            n_jobs=1,
        )
        clf.fit(X_train, y_train)

        fit_info = {
            "n_static_rows": int(len(df)),
            "n_walk_rows": n_walk_rows,
            "used_walk_data": used_walk,
            "used_chip_max": use_chip_max,
            "n_features": WindowFeatureExtractor.NUM_FEATURES,
            "n_estimators": int(n_estimators),
            "window": int(win),
            "dt_nominal": float(kwargs["dt_nominal"]),
        }
        return cls(
            classifier=clf,
            window=win,
            init_rssi=init_rssi,
            use_chip_max=use_chip_max,
            fit_info=fit_info,
            **kwargs,
        )

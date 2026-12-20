"""
BỘ ĐỊNH VỊ PHÂN LOẠI 6 ZONE CHÍNH — ML ENSEMBLE (RF + ET + SVM) + `EnvDiff-14` + MA TRẬN 6×6
(Chế độ chốt tâm Zone: vị trí hiển thị cố định tại tâm Zone đang đứng, tập trung tối đa vào độ chuẩn Zone)

Thiết kế 14 đặc trưng không dư thừa (`EnvDiff-14`) trên kênh `rssi_max` on-chip từ Tag 400ms
(tự động fallback sang `rssi` khi dùng file CSV 3 cột cũ):
  • 3× Median(W) của đường bao sóng [A1, A2, A3] (`e`)        -> mức nền ổn định, miễn nhiễm deep-fade.
  • 3× Upper-Quartile p75(W) của [A1, A2, A3] (`ep`)          -> hình dáng đỉnh sóng, tách mạnh Z1 vs Z2.
  • 3× Hiệu cặp mức nền (e1-e2, e1-e3, e2-e3)                 -> kháng lệch mức sóng chung khi xoay người.
  • 3× Hiệu cặp đỉnh sóng (ep1-ep2, ep1-ep3, ep2-ep3)         -> tăng độ sắc nét ranh giới phòng chính.
  • 1× Năng lượng trung bình phòng `(e1 + e2 + e3) / 3`       -> tách gọn Phòng tắm Z5 sau tường gạch.
  • 1× Biên độ thống trị `max(ep) - second_max(ep)`           -> tách vùng gần Anchor (Z0, Z4) khỏi vùng giữa.

Gia cố độ bền thực tế:
  • Missing-Floor (`-92.0 dBm`) sau `>= 2` khung mất gói liên tiếp (không bị kẹt giá trị cũ khi vào WC).
  • `Soft-Voting Ensemble (RandomForest + ExtraTrees + Calibrated SVM RBF)` kết hợp ranh giới phi tuyến
    của rừng cây với ranh giới cong mượt của SVM.
  • Ma trận chuyển trạng thái `6×6` đối xứng (`stay_prob = 0.72`, cấm nhảy xuyên tường sang Z5)
    + Hysteresis vững (`confirm = 2`, `margin = 0.12`).
"""

from collections import deque
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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
    Trích xuất 14 đặc trưng `EnvDiff-14` thời gian thực cho [A1, A2, A3] (NaN-safe + Missing-Floor).
    Khi `use_chip_max=True`, dùng trực tiếp `rssi_max` từ chip Tag 400ms làm tín hiệu chính.
    """

    NUM_FEATURES = 14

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
        self._last_med = self.init_rssi.copy()
        self._last_p75 = self.init_rssi.copy()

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
                arr = np.asarray(self._bufs[k], dtype=float)
                self._last_med[k] = float(np.median(arr))
                self._last_p75[k] = float(np.percentile(arr, 75))

        e = self._last_med
        ep = self._last_p75
        ep_sorted = np.sort(ep)
        room_mean = float(np.mean(e))
        dom_margin = float(ep_sorted[-1] - ep_sorted[-2]) if len(ep_sorted) >= 2 else 0.0

        feat = np.array(
            [
                e[0], e[1], e[2],
                ep[0], ep[1], ep[2],
                e[0] - e[1], e[0] - e[2], e[1] - e[2],
                ep[0] - ep[1], ep[0] - ep[2], ep[1] - ep[2],
                room_mean,
                dom_margin,
            ],
            dtype=float,
        )
        return feat, e.copy()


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
    """Bộ phân loại 6 Zone bằng Ensemble (RF+ET+SVM) + `EnvDiff-14` + Ma trận chuyển 6×6."""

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
        src = "ChipMax" if self.use_chip_max else "RSSI"
        return f"6-Zone ML: Ensemble{extra} (14F-{src}-W{self.window}, Fixed Center)"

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
        feat, med_vec = self.extractor.update(raw_vec, max_vec=max_vec)

        # Nếu cả 3 Anchor đều NULL nhưng bộ trích xuất đã kích hoạt Missing-Floor thì vẫn suy luận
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
                aid: (round(float(med_vec[k]), 2) if np.isfinite(med_vec[k]) else None)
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
        Huấn luyện Soft-Voting Ensemble (RF + ET + Calibrated SVM) trên bộ 14 đặc trưng `EnvDiff-14`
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
                    # Tăng gấp đôi trọng số mẫu đi bộ thật bằng cách lặp 2 lần (an toàn với Pipeline SVM)
                    for _ in range(2):
                        X_parts.append(X_w[valid_w])
                        y_parts.append(w_y[valid_w])
                    used_walk = True
                    n_walk_rows = int(np.sum(valid_w))

        X_train = np.vstack(X_parts)
        y_train = np.concatenate(y_parts)

        rf = RandomForestClassifier(
            n_estimators=int(n_estimators),
            max_depth=10,
            min_samples_leaf=3,
            random_state=int(random_state),
            n_jobs=1,
        )
        et = ExtraTreesClassifier(
            n_estimators=int(n_estimators),
            max_depth=10,
            min_samples_leaf=3,
            random_state=int(random_state),
            n_jobs=1,
        )
        svm = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(
                SVC(C=2.0, gamma="scale", random_state=int(random_state)),
                cv=3,
                ensemble=False,
            ),
        )
        clf = VotingClassifier(
            estimators=[("rf", rf), ("et", et), ("svm", svm)],
            voting="soft",
            weights=[2, 1, 2],
        )
        clf.fit(X_train, y_train)

        fit_info = {
            "n_static_rows": int(len(df)),
            "n_walk_rows": n_walk_rows,
            "used_walk_data": used_walk,
            "used_chip_max": use_chip_max,
            "n_features": WindowFeatureExtractor.NUM_FEATURES,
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

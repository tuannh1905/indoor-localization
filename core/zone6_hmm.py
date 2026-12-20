"""
BỘ PHÂN LOẠI ĐỐI CHIẾU 6 ZONE CHỐT TÂM ZONE — FINGERPRINT + MA TRẬN CHUYỂN 6×6
(4 Phòng chính Z0..Z3 + 1 Hành lang Z4 + 1 Phòng tắm Z5 — đã lược bỏ mô hình vật lý LDPL)

Cấu trúc 3 bước gọn sạch:
  1. Tự động ưu tiên `rssi_max` on-chip từ Tag 400ms (tương thích ngược với `rssi` cũ)
     kết hợp lọc trung vị đối xứng (`SymmetricMedianFilter`).
  2. Mô hình phát xạ `Fingerprint` kháng lệch tư thế (`45% Relative + 55% Absolute` trên miền dBm).
  3. Ma trận chuyển trạng thái `6×6` đối xứng (`stay_prob = 0.72`, cấm nhảy xuyên tường sang Z5)
     + Hysteresis -> chốt cứng tọa độ tại đúng tâm Zone!
"""

from collections import deque
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_6Z_CSV = os.path.join(ROOT_DIR, "data", "rf_6zones.csv")
ZONE6_MODES = ("fingerprint",)


# ==============================================================================
# BƯỚC 1: LỌC ĐẦU VÀO ĐỐI XỨNG (SYMMETRIC MEDIAN FILTER)
# ==============================================================================

class SymmetricMedianFilter:
    """
    Bộ lọc trung vị đối xứng theo từng Anchor:
      - Phản ứng đối xứng cả chiều tăng lẫn chiều giảm.
      - Xử lý `NaN` nghiêm ngặt (không tái chế mẫu cũ khi frame hiện tại bị mất gói).
    """

    def __init__(self, num_anchors, median_window=5):
        self.num_anchors = int(num_anchors)
        self.median_window = max(1, int(median_window))
        self.reset()

    def reset(self):
        self._bufs = [deque(maxlen=self.median_window) for _ in range(self.num_anchors)]

    def update(self, raw_vec):
        out = np.full(self.num_anchors, np.nan, dtype=float)
        for k in range(self.num_anchors):
            v = float(raw_vec[k]) if k < len(raw_vec) else np.nan
            if not np.isfinite(v):
                out[k] = np.nan
                continue
            self._bufs[k].append(v)
            out[k] = float(np.median(self._bufs[k]))
        return out


# Alias tương thích ngược
SpikeGatedMedianFilter = SymmetricMedianFilter


# ==============================================================================
# BƯỚC 2: MA TRẬN CHUYỂN 6×6 ĐỐI XỨNG & NHẬN DIỆN NHỊP CSV
# ==============================================================================

def build_6zone_transition_matrix(stay_prob=0.72, recovery_eps=0.01, adjacency=None, symmetric=True):
    """
    Ma trận chuyển trạng thái 6×6 đối xứng (Metropolis–Hastings) theo `ZONE6_ADJACENCY`:
      - Không nối trực tiếp Phòng chính (Z0..Z3) với Phòng tắm (Z5).
      - Song ngẫu nhiên (tổng hàng == tổng cột == 1) -> phân phối dừng đồng đều `1/6`.
    """
    adj = config.ZONE6_ADJACENCY if adjacency is None else adjacency
    n = int(config.NUM_ZONES_6)
    stay = float(np.clip(stay_prob, 0.10, 0.98))
    eps = float(np.clip(recovery_eps, 0.0, 0.15))

    Q = np.zeros((n, n), dtype=float)
    for i in range(n):
        nbrs = [int(j) for j in adj.get(i, ()) if 0 <= int(j) < n and int(j) != i]
        Q[i, i] = stay
        if nbrs:
            share = (1.0 - stay) / float(len(nbrs))
            for j in nbrs:
                Q[i, j] = share
        else:
            Q[i, i] = 1.0
        Q[i] /= float(np.sum(Q[i]))

    if symmetric:
        A_core = np.minimum(Q, Q.T)
        np.fill_diagonal(A_core, 0.0)
        off_sum = np.sum(A_core, axis=1)
        np.fill_diagonal(A_core, np.maximum(0.0, 1.0 - off_sum))
        A_core /= np.sum(A_core, axis=1, keepdims=True)
    else:
        A_core = Q

    A = ((1.0 - eps) * A_core + (eps / float(n))) if eps > 0.0 else A_core
    A /= np.sum(A, axis=1, keepdims=True)
    return A


def infer_csv_cadence_defaults(df):
    """
    Tự động nhận diện file CSV được thu từ firmware mới (400ms on-chip `rssi_max`) hay cũ (200ms):
      - Firmware 400ms: `window = 5` (2.0 s), `dt_nominal = 0.40 s`, `hyst_confirm = 2`.
      - Firmware cũ 200ms: `window = 7` (1.4 s), `dt_nominal = 0.20 s`, `hyst_confirm = 3`.
    """
    aids = list(config.ANCHOR_IDS)
    has_chip_max = all(
        f"rssi_max_{a}" in df.columns
        and pd.to_numeric(df[f"rssi_max_{a}"], errors="coerce").notna().any()
        for a in aids
    )

    dt_med = None
    if "timestamp" in df.columns and "zone_id" in df.columns:
        dts = []
        for _, grp in df.groupby("zone_id"):
            ts = pd.to_numeric(grp["timestamp"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(ts) >= 3:
                diffs = np.diff(ts)
                diffs = diffs[(diffs > 0.05) & (diffs < 2.0)]
                if len(diffs) > 0:
                    dts.append(diffs)
        if dts:
            dt_med = float(np.median(np.concatenate(dts)))

    is_400ms = has_chip_max or (dt_med is not None and dt_med >= 0.30)
    if is_400ms:
        return {
            "window": 5,
            "dt_nominal": round(dt_med, 3) if (dt_med is not None and 0.30 <= dt_med <= 0.60) else 0.40,
            "hyst_confirm": 2,
            "has_chip_max": has_chip_max,
        }
    return {
        "window": 7,
        "dt_nominal": round(dt_med, 3) if (dt_med is not None and 0.12 <= dt_med < 0.30) else 0.20,
        "hyst_confirm": 3,
        "has_chip_max": False,
    }


def fit_6zone_profiles_from_csv(csv_path=DEFAULT_6Z_CSV):
    """
    Tính bảng Fingerprint trung vị 6×3 từ `data/rf_6zones.csv`
    (ưu tiên cột `rssi_max_A*` từ chip 400ms nếu có, ngược lại dùng `rssi_A*`).
    """
    df = pd.read_csv(csv_path)
    cad = infer_csv_cadence_defaults(df)
    use_chip_max = bool(cad["has_chip_max"])
    prefix = "rssi_max_" if use_chip_max else "rssi_"

    aids = list(config.ANCHOR_IDS)
    n_z = int(config.NUM_ZONES_6)
    n_a = len(aids)

    global_med = np.full(n_a, -60.0, dtype=float)
    for k, aid in enumerate(aids):
        vals = pd.to_numeric(df[f"{prefix}{aid}"], errors="coerce").dropna().to_numpy(dtype=float)
        if len(vals) > 0:
            global_med[k] = float(np.median(vals))

    fp_prof = np.tile(global_med, (n_z, 1))
    for z in range(n_z):
        sub = df[df["zone_id"] == z]
        for k, aid in enumerate(aids):
            vals = pd.to_numeric(sub[f"{prefix}{aid}"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) > 0:
                fp_prof[z, k] = float(np.median(vals))

    fit_info = {
        "used_chip_max": use_chip_max,
        "source_prefix": prefix,
        "window": int(cad["window"]),
        "dt_nominal": float(cad["dt_nominal"]),
    }
    return {"fingerprint": fp_prof}, fit_info


# ==============================================================================
# BỘ ĐỊNH VỊ ĐỐI CHIẾU: ZONE6HMMLOCALIZER (FINGERPRINT + 6×6 HMM)
# ==============================================================================

class Zone6HMMLocalizer:
    """Bộ phân loại 6 Zone đối chiếu bằng Fingerprint (`rssi_max`) + Ma trận chuyển 6×6."""

    def __init__(
        self,
        profiles_by_mode,
        mode="fingerprint",
        fit_info=None,
        median_window=5,
        use_chip_max=False,
        rel_weight=0.45,
        sigma_db=6.0,
        clip_db=12.0,
        stay_prob=0.72,
        recovery_eps=0.01,
        hyst_margin=0.12,
        hyst_confirm=2,
        dt_nominal=None,
    ):
        self.anchor_ids = list(config.ANCHOR_IDS)
        self.num_anchors = len(self.anchor_ids)
        self.num_zones = int(config.NUM_ZONES_6)
        self.states = np.asarray(
            [config.ZONE6_CENTERS[z] for z in range(self.num_zones)],
            dtype=float,
        )
        self.adjacency = dict(config.ZONE6_ADJACENCY)

        self.profiles_by_mode = {
            k: np.asarray(v, dtype=float).copy() for k, v in profiles_by_mode.items()
        }
        self.fit_info = dict(fit_info or {})
        self.mode = mode if mode in self.profiles_by_mode else next(iter(self.profiles_by_mode))

        self.median_window = max(1, int(median_window))
        self.use_chip_max = bool(use_chip_max)
        self.rel_weight = float(np.clip(rel_weight, 0.0, 1.0))
        self.preprocessor = SymmetricMedianFilter(
            num_anchors=self.num_anchors,
            median_window=self.median_window,
        )

        self.sigma_db = max(1.5, float(sigma_db))
        self.clip_db = max(3.0, float(clip_db))
        self.stay_prob = float(stay_prob)
        self.recovery_eps = float(recovery_eps)
        self.hyst_margin = max(0.0, float(hyst_margin))
        self.hyst_confirm = max(1, int(hyst_confirm))
        dt_def = config.SAMPLE_WINDOW_MS / 1000.0 if dt_nominal is None else float(dt_nominal)
        self.dt_nominal = max(0.05, dt_def)

        self.A = build_6zone_transition_matrix(
            stay_prob=self.stay_prob,
            recovery_eps=self.recovery_eps,
            adjacency=self.adjacency,
            symmetric=True,
        )
        self._AT = self.A.T.copy()
        self.reset()

    @property
    def active_profiles(self):
        return self.profiles_by_mode[self.mode]

    def set_mode(self, mode):
        if mode not in self.profiles_by_mode:
            raise ValueError(f"Mode phải thuộc {list(self.profiles_by_mode.keys())}, nhận {mode!r}")
        self.mode = mode
        self.reset()
        return self.mode

    def display_name(self):
        tag = "+ChipMax" if self.use_chip_max else ""
        return f"6-Zone: Fingerprint{tag} (W{self.median_window}, Fixed Center)"

    def reset(self):
        self.preprocessor.reset()
        self.belief = np.full(self.num_zones, 1.0 / float(self.num_zones), dtype=float)
        self._initialized = False
        self._active_zone = None
        self._pending_zone = None
        self._pending_count = 0

    def _parse_vec(self, obj):
        vec = np.full(self.num_anchors, np.nan, dtype=float)
        if obj is None:
            return vec
        if isinstance(obj, dict):
            for k, aid in enumerate(self.anchor_ids):
                v = obj.get(aid)
                try:
                    fv = float(v) if v is not None else np.nan
                except (TypeError, ValueError):
                    fv = np.nan
                if np.isfinite(fv):
                    vec[k] = fv
        else:
            arr = list(obj)
            for k in range(self.num_anchors):
                if k < len(arr):
                    try:
                        fv = float(arr[k]) if arr[k] is not None else np.nan
                    except (TypeError, ValueError):
                        fv = np.nan
                    if np.isfinite(fv):
                        vec[k] = fv
        return vec

    def _parse_rssi(self, raw_rssi, rssi_max=None):
        if isinstance(raw_rssi, dict) and ("rssi" in raw_rssi or "rssi_max" in raw_rssi or "vector" in raw_rssi):
            if self.use_chip_max and raw_rssi.get("rssi_max") is not None:
                return self._parse_vec(raw_rssi.get("rssi_max"))
            inner = raw_rssi.get("rssi")
            if inner is None:
                inner = raw_rssi.get("vector")
            return self._parse_vec(inner)
        if self.use_chip_max and rssi_max is not None:
            return self._parse_vec(rssi_max)
        return self._parse_vec(raw_rssi)

    def _update_zone_with_hysteresis(self, belief):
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
        """Chạy 1 bước phân loại 6 Zone Fingerprint và chốt cứng tọa độ tại tâm Zone."""
        t0 = time.perf_counter()

        raw_vec = self._parse_rssi(raw_rssi, rssi_max=rssi_max)
        obs = self.preprocessor.update(raw_vec)
        valid = np.isfinite(obs)

        prof = self.active_profiles
        if np.any(valid):
            diff_abs = np.minimum(np.abs(prof[:, valid] - obs[None, valid]), self.clip_db)
            d2_abs = np.sum(diff_abs * diff_abs, axis=1)

            n_valid = int(np.sum(valid))
            if self.rel_weight > 0.0 and n_valid >= 2:
                obs_c = obs[valid] - float(np.mean(obs[valid]))
                prof_c = prof[:, valid] - np.mean(prof[:, valid], axis=1, keepdims=True)
                diff_rel = np.minimum(np.abs(prof_c - obs_c[None, :]), self.clip_db)
                scale = float(n_valid) / float(n_valid - 1)
                d2_rel = np.sum(diff_rel * diff_rel, axis=1) * scale
                d2 = (1.0 - self.rel_weight) * d2_abs + self.rel_weight * d2_rel
            else:
                d2 = d2_abs

            raw_zone = int(np.argmin(d2))
            log_em = -0.5 * (d2 - float(d2[raw_zone])) / (self.sigma_db ** 2)
            em = np.exp(log_em) + 1e-9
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
                aid: (round(float(obs[k]), 2) if np.isfinite(obs[k]) else None)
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
    def from_csv(cls, csv_path=DEFAULT_6Z_CSV, mode="fingerprint", **kwargs):
        df = pd.read_csv(csv_path)
        cad = infer_csv_cadence_defaults(df)
        kwargs.setdefault("median_window", cad["window"])
        kwargs.setdefault("dt_nominal", cad["dt_nominal"])
        kwargs.setdefault("hyst_confirm", cad["hyst_confirm"])
        kwargs.setdefault("use_chip_max", cad["has_chip_max"])
        profiles, fit_info = fit_6zone_profiles_from_csv(csv_path)
        return cls(profiles_by_mode=profiles, mode=mode, fit_info=fit_info, **kwargs)

"""
Unit test & benchmark cho hệ thống phân loại 6 Zone chốt cứng tâm Zone:
  - `core/zone6_ml.py`: RandomForest (150 cây) + `EnvP75-6` (6 đặc trưng trên `rssi_max` on-chip) + Missing-Floor + 6×6 HMM.
  - `core/zone6_hmm.py`: Fingerprint đối chiếu (`rssi_max`) + 6×6 HMM.
"""

import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.zone6_hmm import (
    DEFAULT_6Z_CSV,
    SymmetricMedianFilter,
    Zone6HMMLocalizer,
)
from core.zone6_ml import WindowFeatureExtractor, Zone6MLLocalizer


def test_symmetric_median_and_missing_floor():
    flt = SymmetricMedianFilter(num_anchors=3, median_window=5)
    for _ in range(3):
        flt.update([-50.0, -55.0, -52.0])
    for _ in range(2):
        o = flt.update([-80.0, -55.0, -52.0])
        assert abs(o[0] - (-50.0)) < 1e-6
    o_nan = flt.update([np.nan, -55.0, -52.0])
    assert np.isnan(o_nan[0]) and np.isfinite(o_nan[1])

    # Kiểm chứng Missing-Floor của EnvP75-6: mất 1 khung giữ nguyên, mất >= 2 khung kéo dần về -92 dBm
    ext = WindowFeatureExtractor(num_anchors=3, window=3, use_chip_max=True, missing_floor=-92.0, missing_after=2)
    f0, m0 = ext.update([-55.0, -60.0, -52.0], max_vec=[-52.0, -58.0, -50.0])
    assert len(f0) == 6
    assert abs(m0[2] - (-50.0)) < 1e-6
    # Mất 1 khung ở A3 -> chưa áp missing_floor
    _, m1 = ext.update([-55.0, -60.0, np.nan], max_vec=[-52.0, -58.0, np.nan])
    assert abs(m1[2] - (-50.0)) < 1e-6
    # Mất tiếp 3 khung nữa ở A3 -> đẩy -92 dBm đầy bộ đệm W=3 và kéo p75 A3 xuống -92 dBm
    ext.update([-55.0, -60.0, np.nan], max_vec=[-52.0, -58.0, np.nan])
    ext.update([-55.0, -60.0, np.nan], max_vec=[-52.0, -58.0, np.nan])
    _, m4 = ext.update([-55.0, -60.0, np.nan], max_vec=[-52.0, -58.0, np.nan])
    assert m4[2] <= -90.0, f"Kỳ vọng Missing-Floor kéo A3 xuống <= -90 dBm, nhận {m4[2]}"
    print("[PASS] test_symmetric_median_and_missing_floor (6F EnvP75 + Missing-Floor OK)")


def test_fixed_zone_center_and_transition_matrix():
    loc = Zone6MLLocalizer.from_csv(DEFAULT_6Z_CSV, walk_csv_path=None)
    A = loc.A
    assert A.shape == (6, 6)
    assert np.allclose(A, A.T, atol=1e-12), "Ma trận A phải đối xứng"
    assert np.allclose(A.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(A.sum(axis=0), 1.0, atol=1e-12)
    for z_main in (0, 1, 2, 3):
        assert A[z_main, 5] < 0.01

    df = pd.read_csv(DEFAULT_6Z_CSV)
    aids = config.ANCHOR_IDS
    has_max = all(f"rssi_max_{a}" in df.columns for a in aids)
    seq_r, seq_m = [], []
    for z in (0, 4, 5, 4, 0):
        sub = df[df["zone_id"] == z].iloc[:12]
        seq_r.append(sub[[f"rssi_{a}" for a in aids]].to_numpy(dtype=float))
        if has_max:
            seq_m.append(sub[[f"rssi_max_{a}" for a in aids]].to_numpy(dtype=float))
    r_all = np.vstack([seq_r[0], np.full((2, 3), np.nan)] + seq_r[1:])
    m_all = np.vstack([seq_m[0], np.full((2, 3), np.nan)] + seq_m[1:]) if has_max else None

    outs = loc.predict_sequence(r_all, reset_state=True, max_sequence=m_all)
    for o in outs:
        zid = o["zone_id"]
        assert abs(float(np.sum(o["belief"])) - 1.0) < 1e-6
        assert o["pos"] == config.ZONE6_CENTERS[zid], f"Vị trí phải cố định ở tâm Z{zid}, nhận {o['pos']}"
    assert outs[-1]["zone_id"] == 0
    avg_lat = float(np.mean([o["latency_ms"] for o in outs]))
    print(f"[PASS] test_fixed_zone_center_and_transition_matrix (W={loc.window}, Lat={avg_lat:.2f}ms)")


def test_enriched_400ms_firmware_payload():
    """Kiểm thử format firmware 400ms: auto W=5, dt=0.40s, ChipMax + full JSON dict."""
    rng = np.random.default_rng(123)
    true_profiles = {
        0: (-61.0, -63.0, -48.0),
        1: (-60.0, -62.0, -60.0),
        2: (-60.0, -51.0, -60.0),
        3: (-53.0, -66.0, -62.0),
        4: (-46.0, -70.0, -69.0),
        5: (-61.0, -78.0, -77.0),
    }

    rows = []
    ts = 1700000000.0
    seq = 0
    for z in range(config.NUM_ZONES_6):
        cx, cy = config.ZONE6_CENTERS[z]
        base = np.asarray(true_profiles[z], dtype=float)
        for _ in range(60):
            seq += 1
            ts += 0.40
            med = base + rng.normal(0.0, 1.5, size=3)
            peak = med + rng.uniform(2.0, 4.0, size=3)
            rows.append(
                {
                    "rssi_A1": round(float(med[0]), 1),
                    "rssi_A2": round(float(med[1]), 1),
                    "rssi_A3": round(float(med[2]), 1),
                    "rssi_max_A1": round(float(peak[0]), 1),
                    "rssi_max_A2": round(float(peak[1]), 1),
                    "rssi_max_A3": round(float(peak[2]), 1),
                    "rssi_iqr_A1": 2.0,
                    "rssi_iqr_A2": 2.0,
                    "rssi_iqr_A3": 2.0,
                    "cnt_A1": 4,
                    "cnt_A2": 4,
                    "cnt_A3": 4,
                    "x": cx,
                    "y": cy,
                    "zone_id": z,
                    "seq": seq,
                    "timestamp": round(ts, 3),
                }
            )

    with tempfile.TemporaryDirectory() as td:
        syn_csv = os.path.join(td, "rf_6zones_400ms.csv")
        pd.DataFrame(rows).to_csv(syn_csv, index=False)

        ml_loc = Zone6MLLocalizer.from_csv(syn_csv, walk_csv_path=None)
        fp_loc = Zone6HMMLocalizer.from_csv(syn_csv, mode="fingerprint")

        assert ml_loc.window == 5, f"Kỳ vọng W=5 cho firmware 400ms, nhận {ml_loc.window}"
        assert ml_loc.use_chip_max is True
        assert abs(ml_loc.dt_nominal - 0.40) < 0.05
        assert fp_loc.median_window == 5
        assert fp_loc.use_chip_max is True

        for z in (0, 4, 5, 2):
            ml_loc.reset()
            fp_loc.reset()
            base = true_profiles[z]
            for step in range(6):
                pkt = {
                    "tag_id": "TAG_S3",
                    "seq": step + 1,
                    "rssi": {"A1": base[0], "A2": base[1], "A3": base[2]},
                    "rssi_max": {"A1": base[0] + 3.0, "A2": base[1] + 3.0, "A3": base[2] + 3.0},
                    "rssi_iqr": {"A1": 2.0, "A2": 2.0, "A3": 2.0},
                    "vector": list(base),
                    "counts": {"A1": 4, "A2": 4, "A3": 4},
                    "ts": 1000 + step * 400,
                }
                r_ml = ml_loc.predict_step(pkt, dt_sec=0.40)
                r_fp = fp_loc.predict_step(pkt, dt_sec=0.40)
            assert r_ml["zone_id"] == z and r_ml["pos"] == config.ZONE6_CENTERS[z]
            assert r_fp["zone_id"] == z and r_fp["pos"] == config.ZONE6_CENTERS[z]

    print("[PASS] test_enriched_400ms_firmware_payload (auto W=5, dt=0.40s, ChipMax + full JSON OK)")


def test_5fold_block_cv_accuracy():
    if not os.path.exists(DEFAULT_6Z_CSV):
        print("[SKIP] Chưa có data/rf_6zones.csv")
        return
    df = pd.read_csv(DEFAULT_6Z_CSV)
    aids = config.ANCHOR_IDS
    has_max = all(f"rssi_max_{a}" in df.columns for a in aids)

    cm_ml = np.zeros((config.NUM_ZONES_6, config.NUM_ZONES_6), dtype=int)
    cm_fp = np.zeros((config.NUM_ZONES_6, config.NUM_ZONES_6), dtype=int)

    with tempfile.TemporaryDirectory() as td:
        tmp_csv = os.path.join(td, "tr.csv")
        for fold in range(5):
            tr_parts, te_r, te_m = [], {}, {}
            for z in range(config.NUM_ZONES_6):
                sub = df[df["zone_id"] == z].reset_index(drop=True)
                step = max(5, len(sub) // 5)
                a, b = fold * step, (fold + 1) * step if fold < 4 else len(sub)
                tr_parts.append(pd.concat([sub.iloc[:a], sub.iloc[b:]], ignore_index=True))
                te_r[z] = sub.iloc[a:b][[f"rssi_{a}" for a in aids]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                te_m[z] = (
                    sub.iloc[a:b][[f"rssi_max_{a}" for a in aids]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
                    if has_max
                    else None
                )
            pd.concat(tr_parts, ignore_index=True).to_csv(tmp_csv, index=False)
            ml_loc = Zone6MLLocalizer.from_csv(tmp_csv, walk_csv_path=None)
            fp_loc = Zone6HMMLocalizer.from_csv(tmp_csv, mode="fingerprint")
            for z in range(config.NUM_ZONES_6):
                for o in ml_loc.predict_sequence(te_r[z], reset_state=True, max_sequence=te_m[z]):
                    cm_ml[z, o["zone_id"]] += 1
                for o in fp_loc.predict_sequence(te_r[z], reset_state=True, max_sequence=te_m[z]):
                    cm_fp[z, o["zone_id"]] += 1

    acc_ml = 100.0 * float(np.trace(cm_ml)) / max(1, int(np.sum(cm_ml)))
    acc_fp = 100.0 * float(np.trace(cm_fp)) / max(1, int(np.sum(cm_fp)))
    pz_ml = " ".join(f"Z{z}:{100.0 * cm_ml[z, z] / max(1, int(cm_ml[z].sum())):.0f}%" for z in range(6))
    pz_fp = " ".join(f"Z{z}:{100.0 * cm_fp[z, z] / max(1, int(cm_fp[z].sum())):.0f}%" for z in range(6))

    assert acc_ml >= 78.0, f"RF-150 6F 5-Fold Block CV quá thấp: {acc_ml:.1f}% < 78%"
    print(f"[PASS] RF-150 (6F)     5-Fold CV = {acc_ml:.1f}% | {pz_ml}")
    print(f"[INFO] Fingerprint     5-Fold CV = {acc_fp:.1f}% | {pz_fp}")


if __name__ == "__main__":
    test_symmetric_median_and_missing_floor()
    test_fixed_zone_center_and_transition_matrix()
    test_enriched_400ms_firmware_payload()
    test_5fold_block_cv_accuracy()
    print("\nALL FIXED-CENTER 6-ZONE TESTS PASSED!")

"""
Core reusable functions for BLE RSSI 6-Zone experiments:
  - Dataset loading & validation
  - Sliding-window feature extraction (3F / 6F, operators: p25/median/mean/p75/max)
  - Leak-free 5-Fold Contiguous Temporal Block Cross-Validation
  - Random Forest + Tempered Hybrid HMM (6x6) & boundary hysteresis
  - Traditional Generative Gaussian HMM (6x6) baseline
  - Per-zone & macro classification metrics
"""

from collections import deque
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config  # noqa: E402
from core.zone6_hmm import build_6zone_transition_matrix  # noqa: E402


ZONE_LABELS = [
    "Z0 (Trên-Trái)",
    "Z1 (Trên-Phải)",
    "Z2 (Dưới-Trái)",
    "Z3 (Dưới-Phải)",
    "Z4 (Hành lang)",
    "Z5 (Phòng tắm / WC)",
]
ZONE_SHORT = ["Z0", "Z1", "Z2", "Z3", "Z4", "Z5"]
ANCHOR_MAX_COLS = ["rssi_max_A1", "rssi_max_A2", "rssi_max_A3"]


def resolve_data_path(data_arg=None):
    """Locate rf_6zones.csv from an explicit file, a directory, drive_data/, or data/."""
    if data_arg:
        if os.path.isfile(data_arg):
            return os.path.abspath(data_arg)
        if os.path.isdir(data_arg):
            exact = os.path.join(data_arg, "rf_6zones.csv")
            if os.path.isfile(exact):
                return os.path.abspath(exact)
            matches = sorted(glob.glob(os.path.join(data_arg, "**", "*rf_6zones*.csv"), recursive=True))
            if matches:
                return os.path.abspath(matches[0])
            any_csv = sorted(glob.glob(os.path.join(data_arg, "**", "*.csv"), recursive=True))
            if any_csv:
                return os.path.abspath(any_csv[0])
        raise FileNotFoundError(f"Không tìm thấy dữ liệu CSV tại: {data_arg}")

    for candidate in (
        os.path.join(ROOT_DIR, "drive_data", "rf_6zones.csv"),
        os.path.join(ROOT_DIR, "data", "rf_6zones.csv"),
    ):
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    raise FileNotFoundError("Không tìm thấy rf_6zones.csv. Truyền --data <đường_dẫn_csv>.")


def load_rssi_csv(data_arg=None):
    """Load synchronized 6-zone BLE RSSI dataset."""
    path = resolve_data_path(data_arg)
    df = pd.read_csv(path)
    return df, path


def get_hmm_transition_matrix(stay_prob=0.72, recovery_eps=0.01):
    """Build symmetric 6x6 topology-constrained transition matrix A and its transpose."""
    A = build_6zone_transition_matrix(
        stay_prob=stay_prob,
        recovery_eps=recovery_eps,
        adjacency=config.ZONE6_ADJACENCY,
        symmetric=True,
    )
    return A, A.T


def extract_window_features(
    m_arr,
    window=5,
    agg="max",
    include_diffs=True,
    missing_floor=-92.0,
    missing_after=2,
):
    """
    Compute sliding-window anchor statistics and optional pairwise differences.
      - include_diffs=True  -> [m1, m2, m3, m1-m2, m1-m3, m2-m3] (6 features)
      - include_diffs=False -> [m1, m2, m3] (3 features)
    """
    n = len(m_arr)
    bufs = [deque(maxlen=max(1, int(window))) for _ in range(3)]
    miss_cnt = [0, 0, 0]
    cur = np.array([-58.0, -61.0, -59.0], dtype=float)
    dim = 6 if include_diffs else 3
    feats = np.empty((n, dim), dtype=float)

    for t in range(n):
        for k in range(3):
            v = m_arr[t, k]
            if np.isfinite(v):
                miss_cnt[k] = 0
                bufs[k].append(float(v))
            else:
                miss_cnt[k] += 1
                if miss_cnt[k] >= missing_after:
                    bufs[k].append(float(missing_floor))
            if len(bufs[k]) > 0:
                vals = list(bufs[k])
                if agg == "max":
                    cur[k] = float(np.max(vals))
                elif agg == "p75":
                    cur[k] = float(np.percentile(vals, 75))
                elif agg == "mean":
                    cur[k] = float(np.mean(vals))
                elif agg == "median":
                    cur[k] = float(np.median(vals))
                elif agg == "p25":
                    cur[k] = float(np.percentile(vals, 25))
                else:
                    raise ValueError(f"Unsupported aggregation operator: {agg}")
        if include_diffs:
            feats[t] = [
                cur[0], cur[1], cur[2],
                cur[0] - cur[1], cur[0] - cur[2], cur[1] - cur[2],
            ]
        else:
            feats[t] = [cur[0], cur[1], cur[2]]
    return feats


def apply_hybrid_hmm(
    rf_probs,
    AT,
    gamma=0.65,
    hyst_margin=0.12,
    hyst_confirm=2,
    fast_lead=0.35,
):
    """Run forward filtering with tempered RF emissions and boundary hysteresis."""
    belief = np.full(6, 1.0 / 6.0, dtype=float)
    active = None
    pending = None
    pending_cnt = 0
    preds = []

    for t in range(len(rf_probs)):
        emission = np.power(np.maximum(1e-4, rf_probs[t]), gamma)
        prior = belief if t == 0 else (AT @ belief)
        post = prior * emission
        total = float(np.sum(post))
        belief = (post / total) if (total > 0.0 and np.isfinite(total)) else np.full(6, 1.0 / 6.0)

        cand = int(np.argmax(belief))
        if active is None:
            active = cand
        elif cand != active:
            lead = float(belief[cand] - belief[active])
            if lead >= fast_lead:
                active = cand
                pending = None
                pending_cnt = 0
            else:
                if cand == pending:
                    pending_cnt += 1
                else:
                    pending = cand
                    pending_cnt = 1
                if pending_cnt >= hyst_confirm and lead >= hyst_margin:
                    active = cand
                    pending = None
                    pending_cnt = 0
        else:
            pending = None
            pending_cnt = 0
        preds.append(active)
    return preds


def run_rf_5fold_block_cv(
    df,
    window=5,
    agg="max",
    include_diffs=True,
    n_estimators=150,
    max_depth=10,
    min_samples_leaf=3,
    random_state=42,
):
    """
    Leak-free 5-Fold Contiguous Temporal Block Cross-Validation.
    Returns list of 5 dicts: fold_probs[fold][zone_id] -> (n_test, 6) RF probability array.
    """
    fold_probs = []
    for f in range(5):
        X_tr, y_tr = [], []
        test_feats = {}
        for z in range(6):
            m = df[df["zone_id"] == z][ANCHOR_MAX_COLS].to_numpy(dtype=float)
            step = len(m) // 5
            a = f * step
            b = (f + 1) * step if f < 4 else len(m)
            if a > 0:
                X_tr.append(extract_window_features(m[:a], window=window, agg=agg, include_diffs=include_diffs))
                y_tr.append(np.full(a, z, dtype=int))
            if b < len(m):
                X_tr.append(extract_window_features(m[b:], window=window, agg=agg, include_diffs=include_diffs))
                y_tr.append(np.full(len(m) - b, z, dtype=int))
            test_feats[z] = extract_window_features(m[a:b], window=window, agg=agg, include_diffs=include_diffs)

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=1,
        )
        clf.fit(np.vstack(X_tr), np.concatenate(y_tr))
        fold_probs.append({z: clf.predict_proba(test_feats[z]) for z in range(6)})
    return fold_probs


def evaluate_rf_hmm_cm(fold_probs, AT=None, gamma=0.65, use_hmm=True):
    """Compute aggregated 6x6 confusion matrix across all 5 folds."""
    cm = np.zeros((6, 6), dtype=int)
    for f in range(5):
        for z in range(6):
            probs = fold_probs[f][z]
            preds = apply_hybrid_hmm(probs, AT, gamma=gamma) if use_hmm else list(np.argmax(probs, axis=1))
            for p in preds:
                cm[z, p] += 1
    return cm


def run_gaussian_hmm_5fold_cm(df, AT, window=5, include_diffs=True, use_hyst=True, min_var=1.5):
    """Run leak-free 5-Fold Block CV for Traditional Generative Diagonal Gaussian HMM."""
    cm = np.zeros((6, 6), dtype=int)
    for f in range(5):
        X_tr, y_tr = [], []
        test_feats = {}
        for z in range(6):
            m = df[df["zone_id"] == z][ANCHOR_MAX_COLS].to_numpy(dtype=float)
            step = len(m) // 5
            a = f * step
            b = (f + 1) * step if f < 4 else len(m)
            if a > 0:
                X_tr.append(extract_window_features(m[:a], window=window, agg="max", include_diffs=include_diffs))
                y_tr.append(np.full(a, z, dtype=int))
            if b < len(m):
                X_tr.append(extract_window_features(m[b:], window=window, agg="max", include_diffs=include_diffs))
                y_tr.append(np.full(len(m) - b, z, dtype=int))
            test_feats[z] = extract_window_features(m[a:b], window=window, agg="max", include_diffs=include_diffs)

        X_all = np.vstack(X_tr)
        y_all = np.concatenate(y_tr)
        means, inv_vars, log_dets = [], [], []
        d = X_all.shape[1]
        for z in range(6):
            Xz = X_all[y_all == z]
            means.append(np.mean(Xz, axis=0))
            var = np.maximum(min_var, np.var(Xz, axis=0))
            inv_vars.append(1.0 / var)
            log_dets.append(float(np.sum(np.log(var))))

        for z in range(6):
            X_te = test_feats[z]
            ll = np.empty((len(X_te), 6), dtype=float)
            for c in range(6):
                diff = X_te - means[c]
                quad = np.sum((diff ** 2) * inv_vars[c], axis=1)
                ll[:, c] = -0.5 * (quad + log_dets[c] + d * np.log(2.0 * np.pi))

            belief = np.full(6, 1.0 / 6.0, dtype=float)
            active = None
            pending = None
            pending_cnt = 0
            for t in range(len(ll)):
                le = ll[t] - np.max(ll[t])
                em = np.maximum(1e-12, np.exp(le))
                prior = belief if t == 0 else (AT @ belief)
                post = prior * em
                total = float(np.sum(post))
                belief = (post / total) if (total > 0.0 and np.isfinite(total)) else np.full(6, 1.0 / 6.0)

                cand = int(np.argmax(belief))
                if not use_hyst:
                    active = cand
                elif active is None:
                    active = cand
                elif cand != active:
                    lead = float(belief[cand] - belief[active])
                    if lead >= 0.35:
                        active = cand
                        pending = None
                        pending_cnt = 0
                    else:
                        if cand == pending:
                            pending_cnt += 1
                        else:
                            pending = cand
                            pending_cnt = 1
                        if pending_cnt >= 2 and lead >= 0.12:
                            active = cand
                            pending = None
                            pending_cnt = 0
                else:
                    pending = None
                    pending_cnt = 0
                cm[z, active] += 1
    return cm


def compute_classification_metrics(cm):
    """Compute overall accuracy, per-zone recall/precision/F1, and macro averages (%)."""
    acc = 100.0 * float(np.trace(cm)) / float(cm.sum())
    per_zone = []
    for z in range(6):
        tp = float(cm[z, z])
        rec = 100.0 * tp / max(1.0, float(cm[z].sum()))
        prec = 100.0 * tp / max(1.0, float(cm[:, z].sum()))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_zone.append({"zone_id": z, "recall": rec, "precision": prec, "f1": f1})
    return {
        "accuracy": acc,
        "macro_recall": float(np.mean([r["recall"] for r in per_zone])),
        "macro_precision": float(np.mean([r["precision"] for r in per_zone])),
        "macro_f1": float(np.mean([r["f1"] for r in per_zone])),
        "per_zone": per_zone,
        "direct_wall_errors": int(cm[0:3, 5].sum() + cm[5, 0:4].sum()),
    }

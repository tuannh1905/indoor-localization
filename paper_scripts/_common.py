"""
Shared utilities for reproducing all figures and tables in the IEEE paper.
Zero GUI / MQTT dependencies — runs cleanly on Google Colab & local Python.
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


DEFAULT_CSV = os.path.join(ROOT_DIR, "data", "rf_6zones.csv")
DEFAULT_FIG_DIR = os.path.join(ROOT_DIR, "paper_figures")
DEFAULT_OUT_DIR = os.path.join(ROOT_DIR, "paper_outputs")

ZONE_TAG = ["Z0", "Z1", "Z2", "Z3", "Z4", "Z5"]
ZONE_NAMES_VN = [
    "Z0 (Trên-Trái)",
    "Z1 (Trên-Phải)",
    "Z2 (Dưới-Trái)",
    "Z3 (Dưới-Phải)",
    "Z4 (Hành lang)",
    "Z5 (Phòng tắm / WC)",
]
ZONE_SHORT_PLOT = [
    "Z0\n(Tr-Trái)",
    "Z1\n(Tr-Phải)",
    "Z2\n(D-Trái)",
    "Z3\n(D-Phải)",
    "Z4\n(H.Lang)",
    "Z5\n(WC)",
]
ZONE_COLORS = ["#3B82F6", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4"]


def resolve_csv_path(data_arg=None):
    """Locate rf_6zones.csv from explicit path, directory, Colab drive folder, or repo default."""
    if data_arg:
        if os.path.isfile(data_arg):
            return os.path.abspath(data_arg)
        if os.path.isdir(data_arg):
            cand = os.path.join(data_arg, "rf_6zones.csv")
            if os.path.isfile(cand):
                return os.path.abspath(cand)
            found = sorted(glob.glob(os.path.join(data_arg, "**", "*rf_6zones*.csv"), recursive=True))
            if found:
                return os.path.abspath(found[0])
            any_csv = sorted(glob.glob(os.path.join(data_arg, "**", "*.csv"), recursive=True))
            if any_csv:
                return os.path.abspath(any_csv[0])
        raise FileNotFoundError(f"Không tìm thấy file CSV tại: {data_arg}")

    for cand in (
        os.path.join(ROOT_DIR, "drive_data", "rf_6zones.csv"),
        DEFAULT_CSV,
    ):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError("Không tìm thấy rf_6zones.csv. Hãy truyền --data <đường_dẫn_csv>.")


def load_dataset(data_arg=None):
    path = resolve_csv_path(data_arg)
    df = pd.read_csv(path)
    return df, path


def get_transition_matrix_T(stay_prob=0.72, recovery_eps=0.01):
    A = build_6zone_transition_matrix(
        stay_prob=stay_prob, recovery_eps=recovery_eps, symmetric=True
    )
    return A.T


def extract_features(m_arr, W=5, mode="max", use_diffs=True, missing_floor=-92.0):
    """Extract 6 features [m1, m2, m3, m1-m2, m1-m3, m2-m3] (or 3 if use_diffs=False)."""
    n = len(m_arr)
    bufs = [deque(maxlen=W) for _ in range(3)]
    miss = [0, 0, 0]
    cur = np.array([-58.0, -61.0, -59.0], dtype=float)
    dim = 6 if use_diffs else 3
    out = np.empty((n, dim), dtype=float)

    for t in range(n):
        for k in range(3):
            v = m_arr[t, k]
            if np.isfinite(v):
                miss[k] = 0
                bufs[k].append(float(v))
            else:
                miss[k] += 1
                if miss[k] >= 2:
                    bufs[k].append(missing_floor)
            if len(bufs[k]) > 0:
                arr = list(bufs[k])
                if mode == "max":
                    cur[k] = float(np.max(arr))
                elif mode == "p75":
                    cur[k] = float(np.percentile(arr, 75))
                elif mode == "mean":
                    cur[k] = float(np.mean(arr))
                elif mode == "median":
                    cur[k] = float(np.median(arr))
                elif mode == "p25":
                    cur[k] = float(np.percentile(arr, 25))
                else:
                    raise ValueError(f"Unknown aggregation mode: {mode}")
        if use_diffs:
            out[t] = [
                cur[0], cur[1], cur[2],
                cur[0] - cur[1], cur[0] - cur[2], cur[1] - cur[2],
            ]
        else:
            out[t] = [cur[0], cur[1], cur[2]]
    return out


def eval_hmm_hyst(probs, AT, gamma=0.65, hyst_margin=0.12, hyst_confirm=2, fast_lead=0.35):
    """Run Hybrid RF-HMM forward filter + boundary hysteresis over a probability sequence."""
    belief = np.full(6, 1.0 / 6.0, dtype=float)
    active = None
    pending = None
    pcnt = 0
    preds = []

    for t in range(len(probs)):
        em = np.power(np.maximum(1e-4, probs[t]), gamma)
        prior = belief if t == 0 else (AT @ belief)
        post = prior * em
        s = float(np.sum(post))
        belief = (post / s) if (s > 0.0 and np.isfinite(s)) else np.full(6, 1.0 / 6.0)

        cand = int(np.argmax(belief))
        if active is None:
            active = cand
        elif cand != active:
            lead = float(belief[cand] - belief[active])
            if lead >= fast_lead:
                active = cand
                pending = None
                pcnt = 0
            else:
                if cand == pending:
                    pcnt += 1
                else:
                    pending = cand
                    pcnt = 1
                if pcnt >= hyst_confirm and lead >= hyst_margin:
                    active = cand
                    pending = None
                    pcnt = 0
        else:
            pending = None
            pcnt = 0
        preds.append(active)
    return preds


def compute_rf_fold_probs(df, W=5, mode="max", use_diffs=True, n_estimators=150, random_state=42):
    """Leak-free 5-Fold Contiguous Temporal Block CV returning per-fold RF probabilities."""
    fold_probs = []
    cols = ["rssi_max_A1", "rssi_max_A2", "rssi_max_A3"]

    for f in range(5):
        X_tr, y_tr = [], []
        te_feats = {}
        for z in range(6):
            m = df[df["zone_id"] == z][cols].to_numpy(dtype=float)
            step = len(m) // 5
            a = f * step
            b = (f + 1) * step if f < 4 else len(m)
            if a > 0:
                X_tr.append(extract_features(m[:a], W=W, mode=mode, use_diffs=use_diffs))
                y_tr.append(np.full(a, z, dtype=int))
            if b < len(m):
                X_tr.append(extract_features(m[b:], W=W, mode=mode, use_diffs=use_diffs))
                y_tr.append(np.full(len(m) - b, z, dtype=int))
            te_feats[z] = extract_features(m[a:b], W=W, mode=mode, use_diffs=use_diffs)

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=10,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=1,
        )
        clf.fit(np.vstack(X_tr), np.concatenate(y_tr))
        fold_probs.append({z: clf.predict_proba(te_feats[z]) for z in range(6)})
    return fold_probs


def eval_confusion_from_fold_probs(fold_probs, AT=None, gamma=0.65, use_hmm=True):
    """Aggregate 6x6 confusion matrix across all 5 folds."""
    cm = np.zeros((6, 6), dtype=int)
    for f in range(5):
        for z in range(6):
            probs = fold_probs[f][z]
            if use_hmm:
                preds = eval_hmm_hyst(probs, AT, gamma=gamma)
            else:
                preds = list(np.argmax(probs, axis=1))
            for p in preds:
                cm[z, p] += 1
    return cm


def metrics_from_cm(cm):
    """Compute overall accuracy, per-zone recall/precision/F1, and macro averages (in %)."""
    acc = 100.0 * float(np.trace(cm)) / float(cm.sum())
    per_zone = []
    for z in range(6):
        tp = float(cm[z, z])
        rec = 100.0 * tp / max(1.0, float(cm[z].sum()))
        prec = 100.0 * tp / max(1.0, float(cm[:, z].sum()))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_zone.append({"zone_id": z, "recall": rec, "precision": prec, "f1": f1})
    macro_rec = float(np.mean([r["recall"] for r in per_zone]))
    macro_prec = float(np.mean([r["precision"] for r in per_zone]))
    macro_f1 = float(np.mean([r["f1"] for r in per_zone]))
    return {
        "accuracy": acc,
        "macro_recall": macro_rec,
        "macro_precision": macro_prec,
        "macro_f1": macro_f1,
        "per_zone": per_zone,
    }


class GaussianEmission:
    """Traditional Generative Diagonal/Full Gaussian Emission Model for baseline HMM."""

    def __init__(self, cov_type="diag", min_var=1.5):
        self.cov_type = cov_type
        self.min_var = min_var

    def fit(self, X, y):
        self.means = []
        self.inv_vars = []
        self.log_dets = []
        for z in range(6):
            Xz = X[y == z]
            self.means.append(np.mean(Xz, axis=0))
            var = np.maximum(self.min_var, np.var(Xz, axis=0))
            self.inv_vars.append(1.0 / var)
            self.log_dets.append(float(np.sum(np.log(var))))
        return self

    def log_likelihoods(self, X):
        n, d = X.shape
        ll = np.empty((n, 6), dtype=float)
        for z in range(6):
            diff = X - self.means[z]
            quad = np.sum((diff ** 2) * self.inv_vars[z], axis=1)
            ll[:, z] = -0.5 * (quad + self.log_dets[z] + d * np.log(2.0 * np.pi))
        return ll


def eval_gaussian_hmm_5fold(df, AT, W=5, use_diffs=True, use_hyst=True):
    """Run leak-free 5-Fold Block CV for Traditional Generative Gaussian HMM."""
    cm = np.zeros((6, 6), dtype=int)
    cols = ["rssi_max_A1", "rssi_max_A2", "rssi_max_A3"]

    for f in range(5):
        X_tr, y_tr = [], []
        te_feats = {}
        for z in range(6):
            m = df[df["zone_id"] == z][cols].to_numpy(dtype=float)
            step = len(m) // 5
            a = f * step
            b = (f + 1) * step if f < 4 else len(m)
            if a > 0:
                X_tr.append(extract_features(m[:a], W=W, mode="max", use_diffs=use_diffs))
                y_tr.append(np.full(a, z, dtype=int))
            if b < len(m):
                X_tr.append(extract_features(m[b:], W=W, mode="max", use_diffs=use_diffs))
                y_tr.append(np.full(len(m) - b, z, dtype=int))
            te_feats[z] = extract_features(m[a:b], W=W, mode="max", use_diffs=use_diffs)

        gm = GaussianEmission(cov_type="diag").fit(np.vstack(X_tr), np.concatenate(y_tr))
        for z in range(6):
            ll = gm.log_likelihoods(te_feats[z])
            belief = np.full(6, 1.0 / 6.0, dtype=float)
            active = None
            pending = None
            pcnt = 0
            for t in range(len(ll)):
                le = ll[t] - np.max(ll[t])
                em = np.maximum(1e-12, np.exp(le))
                prior = belief if t == 0 else (AT @ belief)
                post = prior * em
                s = float(np.sum(post))
                belief = (post / s) if (s > 0.0 and np.isfinite(s)) else np.full(6, 1.0 / 6.0)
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
                        pcnt = 0
                    else:
                        if cand == pending:
                            pcnt += 1
                        else:
                            pending = cand
                            pcnt = 1
                        if pcnt >= 2 and lead >= 0.12:
                            active = cand
                            pending = None
                            pcnt = 0
                else:
                    pending = None
                    pcnt = 0
                cm[z, active] += 1
    return cm


def set_paper_plot_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

"""
Experiment 7 — Ablation Study so sánh các mô hình phân loại ở tầng Học máy (BẢNG IV):
  Decision Tree, Logistic Regression, k-NN (k=5), MLP (64-32), Random Forest (150 cây)
Đánh giá trên cùng 6 đặc trưng (W=5), cùng 5-Fold Contiguous Block CV và cùng Hybrid HMM (gamma=0.65).
Báo cáo: Accuracy (%), Macro-F1 (%) và thời gian suy luận trung bình (ms/khung).

CLI:
  python experiments/exp7_model_ablation.py --data data/rf_6zones.csv --out-dir outputs
"""

import argparse
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.metrics_and_models import (
    ANCHOR_MAX_COLS,
    apply_hybrid_hmm,
    compute_classification_metrics,
    extract_window_features,
    get_hmm_transition_matrix,
    load_rssi_csv,
)


def get_classifier_specs():
    return [
        ("Decision Tree", lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=3, random_state=42)),
        ("Logistic Regression", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))),
        ("k-NN (k=5)", lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))),
        ("MLP (64-32)", lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=42))),
        ("Random Forest (150 cây)", lambda: RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=1)),
    ]


def run_model_ablation(df, window=5, gamma=0.65, warmup=30):
    """Evaluate all classifiers on identical 5-Fold Block CV + Hybrid HMM and time single-frame predict_proba."""
    _, AT = get_hmm_transition_matrix()

    folds = []
    for f in range(5):
        X_tr, y_tr, test_feats = [], [], {}
        for z in range(6):
            m = df[df["zone_id"] == z][ANCHOR_MAX_COLS].to_numpy(dtype=float)
            step = len(m) // 5
            a = f * step
            b = (f + 1) * step if f < 4 else len(m)
            if a > 0:
                X_tr.append(extract_window_features(m[:a], window=window, agg="max", include_diffs=True))
                y_tr.append(np.full(a, z, dtype=int))
            if b < len(m):
                X_tr.append(extract_window_features(m[b:], window=window, agg="max", include_diffs=True))
                y_tr.append(np.full(len(m) - b, z, dtype=int))
            test_feats[z] = extract_window_features(m[a:b], window=window, agg="max", include_diffs=True)
        folds.append((np.vstack(X_tr), np.concatenate(y_tr), test_feats))

    X_all, y_all = [], []
    for z in range(6):
        m = df[df["zone_id"] == z][ANCHOR_MAX_COLS].to_numpy(dtype=float)
        X_all.append(extract_window_features(m, window=window, agg="max", include_diffs=True))
        y_all.append(np.full(len(m), z, dtype=int))
    X_all = np.vstack(X_all)
    y_all = np.concatenate(y_all)

    rows = []
    for name, factory in get_classifier_specs():
        cm = np.zeros((6, 6), dtype=int)
        for X_tr, y_tr, test_feats in folds:
            clf = factory().fit(X_tr, y_tr)
            for z in range(6):
                probs = clf.predict_proba(test_feats[z])
                for p in apply_hybrid_hmm(probs, AT, gamma=gamma):
                    cm[z, p] += 1
        m = compute_classification_metrics(cm)

        # Single-frame inference latency averaged over N=900 samples
        clf_full = factory().fit(X_all, y_all)
        for i in range(warmup):
            clf_full.predict_proba(X_all[i : i + 1])
        ts = []
        for i in range(len(X_all)):
            x1 = X_all[i : i + 1]
            t0 = time.perf_counter()
            clf_full.predict_proba(x1)
            ts.append((time.perf_counter() - t0) * 1000.0)

        rows.append({
            "Mô hình phân loại": name,
            "Acc. (%)": round(m["accuracy"], 2),
            "Macro-F1 (%)": round(m["macro_f1"], 2),
            "Suy luận (ms)": round(float(np.mean(ts)), 3),
        })
    return pd.DataFrame(rows)


def plot_model_comparison(df_res, out_png):
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=200)
    x = np.arange(len(df_res))
    w = 0.35
    b1 = ax.bar(x - w / 2, df_res["Acc. (%)"], width=w, color="#2563EB", label="Accuracy (%)")
    b2 = ax.bar(x + w / 2, df_res["Macro-F1 (%)"], width=w, color="#0D9488", label="Macro-F1 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(df_res["Mô hình phân loại"], fontsize=8.3, rotation=10)
    ax.set_ylim(68, 86)
    ax.set_ylabel("Hiệu năng (%)")
    ax.set_title("So sánh các mô hình Học máy ở tầng phân loại (6 ĐT, W=5 + Hybrid HMM)")
    ax.grid(axis="y", ls="--", alpha=0.35)
    ax.legend(loc="lower right")
    for bar in b1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Experiment 7: Classifier Model Ablation")
    parser.add_argument("--data", default=None, help="Path to rf_6zones.csv or directory")
    parser.add_argument("--gamma", type=float, default=0.65, help="HMM gamma (default: 0.65)")
    parser.add_argument("--out-dir", default="outputs", help="Directory to save CSV & PNG outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df, csv_path = load_rssi_csv(args.data)
    res_df = run_model_ablation(df, window=5, gamma=args.gamma)

    csv_out = os.path.join(args.out_dir, "table_model_ablation.csv")
    png_out = os.path.join(args.out_dir, "exp7_model_ablation.png")
    res_df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    plot_model_comparison(res_df, png_out)

    print(f"=== EXPERIMENT 7: SO SÁNH CÁC MÔ HÌNH PHÂN LOẠI ({csv_path}, N={len(df)}) ===")
    print(res_df.to_string(index=False))
    print(f"Saved table -> {csv_out}")
    print(f"Saved chart -> {png_out}")


if __name__ == "__main__":
    main()

"""
M4: BENCHMARK HỒI QUY TỌA ĐỘ & ABLATION STUDY 4 CẤU HÌNH (5 CHỈ SỐ VÀNG)
Chạy trên dữ liệu thực tế `data/fingerprint_dataset.csv` (+ `data/walk_test.csv` nếu có)
hoặc chế độ `--synthetic-demo`.
Xuất model sản xuất `models/direct_regressor.joblib` + `models/hybrid_localizer.joblib`
cùng các biểu đồ CDF, Spatial Error Heatmap, Trajectory & Ablation vào `reports/`.
"""

import argparse
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from core.hmm_filter import HMMGridFilter
from core.localizer import DirectCoordinateLocalizer, HybridLocalizationPipeline
from core.map_graph import get_default_map_graph, segment_intersects_obstacles
from core.ml_model import RSSIFingerprintModel

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
FP_CSV = os.path.join(ROOT_DIR, "data", "fingerprint_dataset.csv")
WALK_CSV = os.path.join(ROOT_DIR, "data", "walk_test.csv")
DIRECT_MODEL_PATH = os.path.join(ROOT_DIR, "models", "direct_regressor.joblib")
HYBRID_MODEL_PATH = os.path.join(ROOT_DIR, "models", "hybrid_localizer.joblib")
REPORTS_DIR = os.path.join(ROOT_DIR, "reports")


def simulate_rssi_vector(tx, ty, rng, noise_std=2.8):
    """Sinh 1 vector RSSI thực tế theo Log-Distance + Shadowing + Rayleigh + 3% outlier."""
    vec = []
    for aid in config.ANCHOR_IDS:
        ax, ay = config.ANCHORS[aid]["pos"]
        d = max(0.25, math.hypot(tx - ax, ty - ay))
        mean_rssi = config.RSSI_AT_1M - 10.0 * config.PATH_LOSS_EXPONENT * math.log10(d)
        shadowing = float(rng.normal(0.0, noise_std))
        fading = -float(abs(rng.rayleigh(scale=1.1)))
        outlier = float(rng.choice([0.0, -11.0, 7.0], p=[0.96, 0.02, 0.02]))
        vec.append(mean_rssi + shadowing + fading + outlier)
    return vec


def generate_synthetic_benchmark_data(seed=42):
    rng = np.random.default_rng(seed)
    X_train, y_train, z_train, groups_train = [], [], [], []

    candidate_extra = [
        (0.95, 1.05), (2.15, 1.05),
        (0.95, 2.25), (2.15, 2.25),
        (1.60, 0.55), (1.60, 2.75),
        (3.40, 2.36), (4.90, 2.36),
    ]
    survey_points = list(config.ZONE_CENTERS.values()) + [
        pt for pt in candidate_extra if config.is_walkable(pt[0], pt[1])
    ]
    for g_id, (px, py) in enumerate(survey_points):
        zid = config.get_zone_id(px, py)
        for _ in range(80):
            X_train.append(simulate_rssi_vector(px, py, rng, noise_std=2.6))
            y_train.append([px, py])
            z_train.append(zid)
            groups_train.append(g_id)

    waypoints = config.WALK_WAYPOINTS
    segments = []
    total_len = 0.0
    for i in range(len(waypoints)):
        p1 = waypoints[i]
        p2 = waypoints[(i + 1) % len(waypoints)]
        seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if seg_len > 1e-6:
            segments.append((p1, p2, seg_len))
            total_len += seg_len

    X_test, y_test, z_test = [], [], []
    n_steps = 240
    speed_mps = 0.85
    for step in range(n_steps):
        dist = (step * 0.2 * speed_mps) % total_len
        acc = 0.0
        tx, ty = waypoints[0]
        for p1, p2, seg_len in segments:
            if acc + seg_len >= dist:
                alpha = (dist - acc) / seg_len
                tx = p1[0] + alpha * (p2[0] - p1[0])
                ty = p1[1] + alpha * (p2[1] - p1[1])
                break
            acc += seg_len
        tx, ty = config.project_to_walkable(tx, ty)
        X_test.append(simulate_rssi_vector(tx, ty, rng, noise_std=2.8))
        y_test.append([tx, ty])
        z_test.append(config.get_zone_id(tx, ty))

    X_tr = np.asarray(X_train, dtype=float)
    y_tr = np.asarray(y_train, dtype=float)
    z_tr = np.asarray(z_train, dtype=int)
    g_tr = np.asarray(groups_train, dtype=int)
    X_te = np.asarray(X_test, dtype=float)
    y_te = np.asarray(y_test, dtype=float)
    z_te = np.asarray(z_test, dtype=int)
    return X_tr, y_tr, z_tr, g_tr, X_te, y_te, z_te, X_tr, y_tr, z_tr, g_tr


def load_real_dataset(csv_path):
    """
    Nạp dữ liệu thực tế và tách Train/Test theo trình tự thời gian 80/20 trong MỖI điểm thu,
    vừa bảo đảm đủ cả 12 Zones ở cả Train lẫn Test, vừa tránh rò rỉ dữ liệu chuỗi liền kề.
    """
    df = pd.read_csv(csv_path)
    rssi_cols = [f"rssi_{aid}" for aid in config.ANCHOR_IDS]
    missing = [c for c in rssi_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột RSSI trong CSV: {missing}")

    if "x" not in df.columns or "y" not in df.columns:
        if "zone_id" not in df.columns:
            raise ValueError("CSV cần có cột (x, y) hoặc zone_id.")
        df["x"] = df["zone_id"].map(lambda z: config.ZONE_CENTERS[int(z)][0])
        df["y"] = df["zone_id"].map(lambda z: config.ZONE_CENTERS[int(z)][1])

    if "timestamp" in df.columns:
        sort_cols = ["zone_id", "timestamp"] if "zone_id" in df.columns else ["x", "y", "timestamp"]
        df = df.sort_values(sort_cols).reset_index(drop=True)

    X_all = df[rssi_cols].to_numpy(dtype=float)
    y_all = df[["x", "y"]].to_numpy(dtype=float)
    if "zone_id" in df.columns:
        z_all = df["zone_id"].to_numpy(dtype=int)
    else:
        z_all = np.asarray([config.get_zone_id(px, py) for px, py in y_all], dtype=int)

    coord_keys = [f"{rx:.3f}_{ry:.3f}" for rx, ry in y_all]
    unique_keys = {k: i for i, k in enumerate(dict.fromkeys(coord_keys))}
    groups_all = np.asarray([unique_keys[k] for k in coord_keys], dtype=int)

    train_idx, test_idx = [], []
    for gid in np.unique(groups_all):
        idxs = np.where(groups_all == gid)[0]
        split_at = max(1, int(0.8 * len(idxs)))
        train_idx.extend(idxs[:split_at])
        test_idx.extend(idxs[split_at:])

    return (
        X_all[train_idx],
        y_all[train_idx],
        z_all[train_idx],
        groups_all[train_idx],
        X_all[test_idx],
        y_all[test_idx],
        z_all[test_idx],
        X_all,
        y_all,
        z_all,
        groups_all,
    )


def load_walk_test_dataset(csv_path):
    df = pd.read_csv(csv_path)
    rssi_cols = [f"rssi_{aid}" for aid in config.ANCHOR_IDS]
    X = df[rssi_cols].to_numpy(dtype=float)
    y = df[["x", "y"]].to_numpy(dtype=float)
    z = np.asarray([config.get_zone_id(px, py) for px, py in y], dtype=int)
    return X, y, z


def compute_eval_metrics(y_true, y_pred, graph, dt=0.2, check_wall_cross=True, latencies=None):
    errs = np.linalg.norm(y_pred - y_true, axis=1)
    mean_e = float(np.mean(errs))
    med_e = float(np.median(errs))
    p90_e = float(np.percentile(errs, 90))
    max_e = float(np.max(errs))
    rmse = float(np.sqrt(np.mean(errs * errs)))

    reg_ok = sum(
        1
        for gt_p, pr_p in zip(y_true, y_pred)
        if config.get_region_name(gt_p[0], gt_p[1]) == config.get_region_name(pr_p[0], pr_p[1])
    )
    region_acc = 100.0 * reg_ok / max(1, len(y_true))

    wall_cross_pct = 0.0
    if check_wall_cross and len(y_pred) > 1:
        illegal = 0
        transitions = len(y_pred) - 1
        for t in range(transitions):
            p1, p2 = y_pred[t], y_pred[t + 1]
            cross = segment_intersects_obstacles(p1, p2, margin=0.02)
            speed = graph.geodesic_distance(p1, p2) / dt
            if cross or speed > 2.5:
                illegal += 1
        wall_cross_pct = 100.0 * illegal / transitions

    return {
        "mean": mean_e,
        "median": med_e,
        "p90": p90_e,
        "max": max_e,
        "rmse": rmse,
        "region_acc": region_acc,
        "wall_cross": wall_cross_pct,
        "latency_ms": float(np.mean(latencies)) if latencies is not None else 0.0,
        "errors": errs,
        "preds": y_pred,
    }


def _draw_floorplan_on_ax(ax):
    wc = config.WC_ZONE
    ax.add_patch(Rectangle((wc["x"], wc["y"]), wc["w"], wc["h"], facecolor="#edf2f7", edgecolor="none", zorder=1))
    for obs in config.OBSTACLES:
        color = "#4a5568" if obs["kind"] == "wall" else "#cbd5e0"
        hatch = "///" if obs.get("hatch") else None
        ax.add_patch(
            Rectangle(
                (obs["x"], obs["y"]),
                obs["w"],
                obs["h"],
                facecolor=color,
                edgecolor="#2d3748",
                linewidth=0.8,
                hatch=hatch,
                alpha=0.85,
                zorder=2,
            )
        )
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            config.ROOM_WIDTH,
            config.ROOM_LENGTH,
            facecolor="none",
            edgecolor="#1a202c",
            linewidth=1.6,
            zorder=3,
        )
    )


def plot_cdf(errors_dict, out_path):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for label, errs in errors_dict.items():
        sorted_e = np.sort(errs)
        cdf = np.arange(1, len(sorted_e) + 1) / len(sorted_e)
        ax.plot(sorted_e, cdf * 100.0, linewidth=2.0, label=f"{label} (Med={np.median(errs):.2f}m, P90={np.percentile(errs, 90):.2f}m)")
    ax.axvline(1.0, color="#38a169", linestyle="--", alpha=0.6, label="Mốc 1.0 m")
    ax.axvline(2.0, color="#d69e2e", linestyle="--", alpha=0.6, label="Mốc 2.0 m")
    ax.set_xlabel("Sai số Euclidean (mét)")
    ax.set_ylabel("Xác suất tích lũy CDF (%)")
    ax.set_title("Đường cong CDF Sai số Định vị")
    ax.set_xlim(0.0, max(2.6, max(np.max(v) for v in errors_dict.values()) * 1.05))
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_spatial_heatmap(y_true, errors, out_path):
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    _draw_floorplan_on_ax(ax)
    sc = ax.scatter(y_true[:, 0], y_true[:, 1], c=errors, cmap="YlOrRd", s=65, edgecolors="black", linewidths=0.5, zorder=4)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Sai số (mét)")

    for aid in config.ANCHOR_IDS:
        ax_p, ay_p = config.ANCHORS[aid]["pos"]
        ax.scatter([ax_p], [ay_p], marker="^", s=180, color="#3182ce", edgecolors="white", linewidths=1.5, zorder=5)
        ax.annotate(aid, (ax_p, ay_p), textcoords="offset points", xytext=(6, 6), fontweight="bold", color="#2b6cb0")

    ax.set_xlim(-0.2, config.ROOM_WIDTH + 0.2)
    ax.set_ylim(-0.2, config.ROOM_LENGTH + 0.2)
    ax.invert_yaxis()
    ax.set_xlabel("Trục X (m)")
    ax.set_ylabel("Trục Y (m)")
    ax.set_title(f"Bản đồ Sai số Không gian 2D (Phòng {config.ROOM_WIDTH:.2f}m × {config.ROOM_LENGTH:.2f}m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_trajectory(y_true, y_pred, best_label, out_path):
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    _draw_floorplan_on_ax(ax)
    ax.plot(y_true[:, 0], y_true[:, 1], color="#38a169", linewidth=2.2, label="Vị trí thật (Ground Truth)", zorder=4)
    ax.plot(y_pred[:, 0], y_pred[:, 1], color="#3182ce", linewidth=1.8, alpha=0.85, label=f"Dự đoán ({best_label})", zorder=4)
    ax.scatter([y_true[0, 0]], [y_true[0, 1]], color="#2f855a", s=70, label="Điểm bắt đầu", zorder=5)

    for aid in config.ANCHOR_IDS:
        ax_p, ay_p = config.ANCHORS[aid]["pos"]
        ax.scatter([ax_p], [ay_p], marker="^", s=160, color="#e53e3e", zorder=6)
        ax.annotate(aid, (ax_p, ay_p), textcoords="offset points", xytext=(6, 6), fontweight="bold", color="#c53030")

    ax.set_xlim(-0.2, config.ROOM_WIDTH + 0.2)
    ax.set_ylim(-0.2, config.ROOM_LENGTH + 0.2)
    ax.invert_yaxis()
    ax.set_xlabel("Trục X (m)")
    ax.set_ylabel("Trục Y (m)")
    ax.set_title("So sánh Quỹ đạo Thực tế vs Dự đoán")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ablation_comparison(ablation_rows, out_path):
    labels = [r["name"] for r in ablation_rows]
    means = [r["metrics"]["mean"] for r in ablation_rows]
    p90s = [r["metrics"]["p90"] for r in ablation_rows]
    regs = [r["metrics"]["region_acc"] for r in ablation_rows]
    wcross = [r["metrics"]["wall_cross"] for r in ablation_rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    x = np.arange(len(labels))
    w = 0.36

    axes[0].bar(x - w / 2, means, width=w, color="#2563eb", label="Mean (m)")
    axes[0].bar(x + w / 2, p90s, width=w, color="#93c5fd", label="P90 (m)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("Sai số (m)")
    axes[0].set_title("Sai số Mean & P90 (Thấp hơn = Tốt)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, regs, color="#16a34a", width=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("Đúng vùng (%)")
    axes[1].set_title("Độ chính xác 3 Khu vực (Cao hơn = Tốt)")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(x, wcross, color="#dc2626", width=0.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15, ha="right", fontsize=8)
    axes[2].set_ylabel("Tỷ lệ (%)")
    axes[2].set_title("Nhảy xuyên tường / vọt tốc (Thấp hơn = Tốt)")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Ablation Study 4 Cấu hình Định vị trên Dữ liệu Phòng Thực tế", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_ablation_study(
    best_model_type,
    best_prep,
    best_window,
    X_train,
    y_train,
    z_train,
    groups_train,
    X_eval,
    y_eval,
    groups_eval=None,
    is_continuous_seq=False,
):
    graph = get_default_map_graph()
    rows = []

    def eval_predictor(name, pred_fn):
        if is_continuous_seq or groups_eval is None:
            preds, lats = pred_fn(X_eval, reset=True)
            lat_list = [float(lats)] * len(preds) if isinstance(lats, (int, float)) else lats
            m = compute_eval_metrics(y_eval, preds, graph, check_wall_cross=True, latencies=lat_list)
            return {"name": name, "metrics": m}

        # Với dữ liệu tách theo Zone: xử lý riêng từng cụm Zone liên tiếp rồi đánh giá chuyển bước nội bộ cụm
        all_preds = np.empty_like(y_eval)
        all_lats = []
        illegal = 0
        total_trans = 0
        for gid in np.unique(groups_eval):
            idx = np.flatnonzero(groups_eval == gid)
            sub_preds, sub_lats = pred_fn(X_eval[idx], reset=True)
            all_preds[idx] = sub_preds
            if isinstance(sub_lats, (int, float)):
                all_lats.extend([float(sub_lats)] * len(sub_preds))
            else:
                all_lats.extend(sub_lats)
            for k in range(len(sub_preds) - 1):
                p1, p2 = sub_preds[k], sub_preds[k + 1]
                cross = segment_intersects_obstacles(p1, p2, margin=0.02)
                speed = graph.geodesic_distance(p1, p2) / 0.2
                if cross or speed > 2.5:
                    illegal += 1
                total_trans += 1

        m = compute_eval_metrics(y_eval, all_preds, graph, check_wall_cross=False, latencies=all_lats)
        m["wall_cross"] = 100.0 * illegal / max(1, total_trans)
        return {"name": name, "metrics": m}

    # B1: Raw + Best Regressor
    loc_b1 = DirectCoordinateLocalizer(model_type=best_model_type, preprocessor="raw", window_size=1)
    loc_b1.fit(X_train, y_train, group_ids=groups_train)
    rows.append(eval_predictor(f"B1: Raw+{best_model_type.upper()}", lambda seq, reset=True: loc_b1.predict_sequence(seq, reset_state=reset)))

    # B2: DualKalman + Best Regressor (không bản đồ HMM)
    loc_b2 = DirectCoordinateLocalizer(model_type=best_model_type, preprocessor="dual_kalman", window_size=best_window)
    loc_b2.fit(X_train, y_train, group_ids=groups_train)
    rows.append(eval_predictor(f"B2: DualKalman+{best_model_type.upper()}", lambda seq, reset=True: loc_b2.predict_sequence(seq, reset_state=reset)))

    # B3: 12-Zone GNB + Naive 3x4 HMM
    clf_b3 = RSSIFingerprintModel(model_type="gnb", temperature=3.0).fit(X_train, z_train)
    hmm_b3 = HMMGridFilter()

    def pred_b3(seq, reset=True):
        if reset:
            hmm_b3.reset()
        out = []
        lats = []
        for frame in seq:
            t0 = time.perf_counter()
            em = clf_b3.predict_proba(frame)
            hmm_b3.update(em)
            top3 = hmm_b3.get_top_k_zones(3)
            cx = sum(w * config.ZONE_CENTERS[z][0] for z, w in top3)
            cy = sum(w * config.ZONE_CENTERS[z][1] for z, w in top3)
            out.append(config.project_to_walkable(cx, cy))
            lats.append((time.perf_counter() - t0) * 1000.0)
        return np.asarray(out, dtype=float), lats

    rows.append(eval_predictor("B3: 12-Zone+NaiveHMM", pred_b3))

    # P1: Uncertainty-Aware Winning Regressor + Geodesic HMM
    val_rmse = min(rows[0]["metrics"]["rmse"], rows[1]["metrics"]["rmse"])
    sigma_reg = float(np.clip(max(val_rmse, 0.55), 0.55, 1.10))
    loc_p1 = DirectCoordinateLocalizer(model_type=best_model_type, preprocessor=best_prep, window_size=best_window)
    loc_p1.fit(X_train, y_train, group_ids=groups_train)
    pipe_p1 = HybridLocalizationPipeline(loc_p1, hmm_kwargs={"sigma_reg": round(sigma_reg, 3)})

    def pred_p1(seq, reset=True):
        hmm_coords, _, avg_lat = pipe_p1.predict_sequence(seq, reset_state=reset)
        return hmm_coords, [avg_lat] * len(hmm_coords)

    rows.append(eval_predictor("P1: Proposed Hybrid", pred_p1))

    print("\n=========================================================================================================")
    print("   ABLATION STUDY (4 CẤU HÌNH ĐỐI CHỨNG)")
    print("=========================================================================================================")
    print(f"{'Cấu hình':<26} | {'Mean':>7} | {'Med':>7} | {'P90':>7} | {'Region':>7} | {'WallCross':>9} | {'Latency':>9}")
    print("-" * 105)
    for r in rows:
        m = r["metrics"]
        print(
            f"{r['name']:<26} | {m['mean']:>6.3f}m | {m['median']:>6.3f}m | {m['p90']:>6.3f}m | "
            f"{m['region_acc']:>6.1f}% | {m['wall_cross']:>8.1f}% | {m['latency_ms']:>7.3f}ms"
        )
    print("=" * 105)
    return rows, sigma_reg


def main():
    parser = argparse.ArgumentParser(description="Benchmark & Đánh giá mô hình định vị + Geodesic HMM")
    parser.add_argument("--synthetic-demo", action="store_true", help="Chạy benchmark trên dữ liệu giả lập")
    parser.add_argument("--walk-test", type=str, default=None, help="CSV Walk Test liên tục để đánh giá Ablation")
    parser.add_argument("--no-save", action="store_true", help="Không lưu file model ra models/")
    args = parser.parse_args()

    os.makedirs(REPORTS_DIR, exist_ok=True)

    if args.synthetic_demo:
        print("[Evaluate] Đang chạy chế độ SYNTHETIC DEMO...")
        X_train, y_train, z_train, groups_train, X_test, y_test, z_test, X_all, y_all, z_all, groups_all = (
            generate_synthetic_benchmark_data()
        )
        test_groups = None
        is_seq = True
    elif os.path.exists(FP_CSV):
        print(f"[Evaluate] Đang đọc dữ liệu thực tế từ: {FP_CSV}")
        X_train, y_train, z_train, groups_train, X_test, y_test, z_test, X_all, y_all, z_all, groups_all = (
            load_real_dataset(FP_CSV)
        )
        test_groups = np.asarray([config.get_zone_id(px, py) for px, py in y_test], dtype=int)
        is_seq = False
    else:
        print(f"[Thông báo] Chưa có file {FP_CSV}. Dùng '--synthetic-demo' để thử nghiệm.")
        return

    walk_path = args.walk_test if args.walk_test else (WALK_CSV if (not args.synthetic_demo and os.path.exists(WALK_CSV)) else None)
    if walk_path and os.path.exists(walk_path):
        print(f"[Walk Test] Nạp tập kiểm tra đi bộ thực tế: {walk_path}")
        X_eval, y_eval, _ = load_walk_test_dataset(walk_path)
        eval_groups = None
        eval_is_seq = True
    else:
        X_eval, y_eval = X_test, y_test
        eval_groups = test_groups
        eval_is_seq = is_seq

    print(f"[Dữ liệu] Train: {len(X_train)} mẫu | Test: {len(X_test)} mẫu | Eval cuối: {len(X_eval)} mẫu | Anchors: {config.ANCHOR_IDS}")

    models = ["knn", "rf", "mlp", "svr"]
    preprocessors = ["raw", "median3", "kalman1d", "dual_kalman"]
    windows = [1, 3]

    results = []
    best_per_model = {}

    print("\n===========================================================================================")
    print(f"{'Model':<6} | {'Preproc':<11} | {'Win':>3} | {'Mean (m)':>8} | {'Median':>8} | {'P90 (m)':>8} | {'Max (m)':>8} | {'Latency':>9}")
    print("-" * 91)

    for m_type in models:
        for prep in preprocessors:
            for win in windows:
                loc = DirectCoordinateLocalizer(model_type=m_type, preprocessor=prep, window_size=win)
                loc.fit(X_train, y_train, group_ids=groups_train)
                preds, avg_lat_ms = loc.predict_sequence(X_test, reset_state=True)
                errors = np.linalg.norm(preds - y_test, axis=1)

                mean_e = float(np.mean(errors))
                med_e = float(np.median(errors))
                p90_e = float(np.percentile(errors, 90))
                max_e = float(np.max(errors))

                print(
                    f"{m_type.upper():<6} | {prep:<11} | {win:>3d} | "
                    f"{mean_e:>8.3f} | {med_e:>8.3f} | {p90_e:>8.3f} | {max_e:>8.3f} | {avg_lat_ms:>7.3f}ms"
                )
                entry = {
                    "label": f"{m_type.upper()}-{prep}-W{win}",
                    "model_type": m_type,
                    "preprocessor": prep,
                    "window": win,
                    "mean": mean_e,
                    "median": med_e,
                    "p90": p90_e,
                    "max": max_e,
                    "latency_ms": avg_lat_ms,
                    "errors": errors,
                    "preds": preds,
                    "localizer": loc,
                }
                results.append(entry)
                if m_type not in best_per_model or mean_e < best_per_model[m_type]["mean"]:
                    best_per_model[m_type] = entry

    print("=" * 91)
    best_overall = min(results, key=lambda r: r["mean"])
    # Ưu tiên model RF hoặc KNN (có ước lượng uncertainty nội tại) cho Pipeline lai
    best_hmm_base = min([r for r in results if r["model_type"] in ("rf", "knn")], key=lambda r: r["mean"])
    print(
        f"[REGRESSOR TỐT NHẤT] {best_overall['label']} | Mean={best_overall['mean']:.3f}m | P90={best_overall['p90']:.3f}m"
    )

    ablation_rows, sigma_reg = run_ablation_study(
        best_model_type=best_hmm_base["model_type"],
        best_prep=best_hmm_base["preprocessor"],
        best_window=best_hmm_base["window"],
        X_train=X_train,
        y_train=y_train,
        z_train=z_train,
        groups_train=groups_train,
        X_eval=X_eval,
        y_eval=y_eval,
        groups_eval=eval_groups,
        is_continuous_seq=eval_is_seq,
    )

    if not args.no_save:
        # Refit trên 100% dữ liệu thực (1.200 mẫu) để đạt độ phủ tối đa ngoài thực tế
        prod_direct = DirectCoordinateLocalizer(
            model_type=best_hmm_base["model_type"],
            preprocessor=best_hmm_base["preprocessor"],
            window_size=best_hmm_base["window"],
        )
        prod_direct.fit(X_all, y_all, group_ids=groups_all)
        prod_direct.save(DIRECT_MODEL_PATH)

        prod_hybrid = HybridLocalizationPipeline(
            prod_direct,
            hmm_kwargs={"sigma_reg": round(sigma_reg, 3)},
        )
        prod_hybrid.save(HYBRID_MODEL_PATH)
        print(f"[Model] Đã lưu Direct Regressor -> {DIRECT_MODEL_PATH}")
        print(f"[Model] Đã lưu Hybrid (Regressor + Geodesic HMM, sigma_reg={sigma_reg:.3f}m) -> {HYBRID_MODEL_PATH}")

    cdf_dict = {r["name"]: r["metrics"]["errors"] for r in ablation_rows}
    cdf_path = os.path.join(REPORTS_DIR, "cdf_error.png")
    heatmap_path = os.path.join(REPORTS_DIR, "spatial_error_heatmap.png")
    traj_path = os.path.join(REPORTS_DIR, "trajectory_comparison.png")
    ablation_path = os.path.join(REPORTS_DIR, "ablation_comparison.png")

    plot_cdf(cdf_dict, cdf_path)
    plot_spatial_heatmap(y_eval, ablation_rows[-1]["metrics"]["errors"], heatmap_path)
    plot_trajectory(y_eval, ablation_rows[-1]["metrics"]["preds"], ablation_rows[-1]["name"], traj_path)
    plot_ablation_comparison(ablation_rows, ablation_path)

    print(f"[Biểu đồ] Đã xuất: {cdf_path}")
    print(f"[Biểu đồ] Đã xuất: {heatmap_path}")
    print(f"[Biểu đồ] Đã xuất: {traj_path}")
    print(f"[Biểu đồ] Đã xuất: {ablation_path}")


if __name__ == "__main__":
    main()

"""
KIỂM THỬ M1 (WalkableMapGraph) & M2 (MapConstrainedHMM)
Chạy unit test liên thông cửa WC + stress test quỹ đạo đi bộ có gai nhảy xuyên tường,
so sánh Raw+Clamp vs Geodesic HMM Online vs Geodesic HMM Viterbi và xuất ảnh kiểm chứng.
"""

import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from core.map_graph import WalkableMapGraph, segment_intersects_obstacles
from core.regression_hmm import MapConstrainedHMM

REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")


def draw_room_background(ax):
    wc = config.WC_ZONE
    ax.add_patch(Rectangle((wc["x"], wc["y"]), wc["w"], wc["h"], facecolor="#eff6ff", edgecolor="none", zorder=1))
    for obs in config.OBSTACLES:
        color = "#334155" if obs["kind"] == "wall" else ("#fecaca" if obs["kind"] == "shaft" else "#cbd5e1")
        hatch = "///" if obs.get("hatch") else None
        ax.add_patch(
            Rectangle(
                (obs["x"], obs["y"]),
                obs["w"],
                obs["h"],
                facecolor=color,
                edgecolor="#1e293b",
                linewidth=0.8,
                hatch=hatch,
                alpha=0.9,
                zorder=2,
            )
        )
    ax.add_patch(
        Rectangle((0.0, 0.0), config.ROOM_WIDTH, config.ROOM_LENGTH, facecolor="none", edgecolor="#0f172a", linewidth=1.6, zorder=3)
    )
    ax.set_xlim(-0.15, config.ROOM_WIDTH + 0.15)
    ax.set_ylim(-0.15, config.ROOM_LENGTH + 0.15)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)


def test_m1_map_graph():
    print("=== KIỂM THỬ M1: WalkableMapGraph (grid_step=0.20m) ===")
    graph = WalkableMapGraph(grid_step=0.20, margin=0.08, edge_margin=0.05)

    door_nodes = [
        tuple(p)
        for p in graph.states
        if 3.93 <= p[0] <= 4.64 and 1.85 <= p[1] <= 2.15
    ]
    print(f"Tổng số nút hợp lệ N = {graph.num_states} | Liên thông = {graph.is_connected} | Nút cửa WC = {len(door_nodes)}")

    assert graph.num_states == 323, f"Kỳ vọng 323 nút, nhận được {graph.num_states}"
    assert graph.is_connected, "Đồ thị không liên thông giữa Phòng chính và WC!"
    assert len(door_nodes) >= 6, f"Khe cửa WC quá ít nút: {len(door_nodes)}"

    # Kiểm tra đường đi từ Phòng chính -> WC bắt buộc vòng qua hành lang & cửa WC
    p_start = (2.50, 1.00)
    p_end = (4.45, 1.05)
    euclid = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
    d_geo, path_pts = graph.shortest_path(p_start, p_end)
    assert len(path_pts) > 2, "Không tìm thấy đường đi Phòng chính -> WC"
    assert d_geo > 3.5, f"Đường đi quá ngắn ({d_geo:.2f}m), nghi vấn xuyên tường!"
    for k in range(len(path_pts) - 1):
        assert not segment_intersects_obstacles(path_pts[k], path_pts[k + 1], margin=0.04), (
            f"Cạnh {path_pts[k]} -> {path_pts[k + 1]} cắt vật cản!"
        )
    print(f"Đường đi (2.50,1.00)->(4.45,1.05): Chim bay = {euclid:.2f}m | Trắc địa = {d_geo:.2f}m ({len(path_pts)} bước)")

    # Xuất ảnh preview M1
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    draw_room_background(ax)

    for u in range(graph.num_states):
        pu = graph.states[u]
        for v, _ in graph.adj[u]:
            if v > u:
                pv = graph.states[v]
                ax.plot([pu[0], pv[0]], [pu[1], pv[1]], color="#93c5fd", linewidth=0.6, zorder=2)

    ax.scatter(graph.states[:, 0], graph.states[:, 1], s=10, color="#2563eb", zorder=4, label=f"Nút hợp lệ (N={graph.num_states})")
    px = [pt[0] for pt in path_pts]
    py = [pt[1] for pt in path_pts]
    ax.plot(px, py, color="#dc2626", linewidth=2.4, zorder=5, label=f"Đường trắc địa qua cửa WC ({d_geo:.2f}m)")
    ax.plot([p_start[0], p_end[0]], [p_start[1], p_end[1]], "--", color="#64748b", linewidth=1.2, zorder=4, label=f"Đường chim bay ({euclid:.2f}m)")
    ax.scatter([p_start[0], p_end[0]], [p_start[1], p_end[1]], s=60, color="#b91c1c", zorder=6)

    ax.set_title("M1: Đồ thị Không gian Đi lại được & Đường Trắc địa qua Cửa WC")
    ax.set_xlabel("Trục X (m)")
    ax.set_ylabel("Trục Y (m)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    out_m1 = os.path.join(REPORTS_DIR, "map_graph_preview.png")
    fig.savefig(out_m1, dpi=150)
    plt.close(fig)
    print(f"Đã lưu ảnh M1: {out_m1}\n")
    return graph


def build_walk_ground_truth(n_steps=240, dt=0.2, speed_mps=0.85):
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

    gt = []
    for step in range(n_steps):
        dist = (step * dt * speed_mps) % total_len
        acc = 0.0
        tx, ty = waypoints[0]
        for p1, p2, seg_len in segments:
            if acc + seg_len >= dist:
                alpha = (dist - acc) / seg_len
                tx = p1[0] + alpha * (p2[0] - p1[0])
                ty = p1[1] + alpha * (p2[1] - p1[1])
                break
            acc += seg_len
        gt.append(config.project_to_walkable(tx, ty))
    return np.asarray(gt, dtype=float)


def compute_metrics(name, gt, preds, graph, dt=0.2, latencies_ms=None):
    errs = np.linalg.norm(preds - gt, axis=1)
    mean_err = float(np.mean(errs))
    med_err = float(np.median(errs))
    p90_err = float(np.percentile(errs, 90))

    region_ok = sum(
        1 for g, p in zip(gt, preds) if config.get_region_name(g[0], g[1]) == config.get_region_name(p[0], p[1])
    )
    region_acc = 100.0 * region_ok / len(gt)

    illegal = 0
    transitions = max(1, len(preds) - 1)
    for t in range(transitions):
        p1, p2 = preds[t], preds[t + 1]
        cross_obs = segment_intersects_obstacles(p1, p2, margin=0.02)
        d_geo = graph.geodesic_distance(p1, p2)
        speed = d_geo / dt
        if cross_obs or speed > 2.5:
            illegal += 1
    wall_cross_pct = 100.0 * illegal / transitions
    lat_str = f"{np.mean(latencies_ms):.3f} ms" if latencies_ms is not None else "offline"

    print(
        f"{name:<24} | Mean: {mean_err:.3f}m | Med: {med_err:.3f}m | P90: {p90_err:.3f}m | "
        f"Region: {region_acc:5.1f}% | WallCross: {wall_cross_pct:5.1f}% | Lat: {lat_str}"
    )
    return {
        "mean": mean_err,
        "median": med_err,
        "p90": p90_err,
        "region_acc": region_acc,
        "wall_cross": wall_cross_pct,
    }


def test_m2_stress(graph):
    print("=== KIỂM THỬ M2: MapConstrainedHMM Stress-Test (Gai xuyên tường 15% + Mất Anchor 10%) ===")
    rng = np.random.default_rng(42)
    gt = build_walk_ground_truth(n_steps=240, dt=0.2, speed_mps=0.85)

    raw_preds = np.empty_like(gt)
    uncertainties = np.zeros(len(gt), dtype=float)
    missings = np.zeros(len(gt), dtype=int)

    for t, (gx, gy) in enumerate(gt):
        if rng.random() < 0.15:
            # Gai nhảy xuyên tường WC/Tủ giả lập (bên đối diện của tường ngăn)
            if gx < 3.23:
                ox, oy = 4.40 + rng.normal(0, 0.20), 1.25 + rng.normal(0, 0.30)
            else:
                ox, oy = 2.00 + rng.normal(0, 0.35), 1.15 + rng.normal(0, 0.35)
            rx, ry = config.project_to_walkable(ox, oy)
            u_t = float(rng.uniform(1.1, 1.7))
        else:
            ox = gx + rng.normal(0.0, 0.50)
            oy = gy + rng.normal(0.0, 0.50)
            rx, ry = config.project_to_walkable(ox, oy)
            u_t = float(rng.uniform(0.20, 0.45))

        raw_preds[t] = [rx, ry]
        uncertainties[t] = u_t
        if rng.random() < 0.10:
            missings[t] = 1

    hmm = MapConstrainedHMM(map_graph=graph)
    online_preds = np.empty_like(gt)
    latencies = []
    for t in range(len(gt)):
        res = hmm.step(raw_preds[t], uncertainty_m=uncertainties[t], num_missing=int(missings[t]))
        online_preds[t] = res["pos"]
        latencies.append(res["latency_ms"])

    _, viterbi_preds = hmm.viterbi_decode(raw_preds, uncertainties=uncertainties, num_missings=missings)

    print("-" * 104)
    m_raw = compute_metrics("Raw + Clamp", gt, raw_preds, graph)
    m_hmm = compute_metrics("Geodesic HMM (Online)", gt, online_preds, graph, latencies_ms=latencies)
    m_vit = compute_metrics("Geodesic HMM (Viterbi)", gt, viterbi_preds, graph)
    print("-" * 104)

    assert m_hmm["mean"] < m_raw["mean"], "HMM Online phải giảm Mean Error so với Raw + Clamp!"
    assert m_hmm["wall_cross"] < m_raw["wall_cross"], "HMM Online phải giảm tỷ lệ nhảy xuyên tường!"
    assert np.mean(latencies) < 1.0, f"Độ trễ vượt ngưỡng 1.0 ms: {np.mean(latencies):.3f} ms"

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))
    panels = [
        (axes[0], raw_preds, f"Raw + Clamp\nMean={m_raw['mean']:.2f}m | WallCross={m_raw['wall_cross']:.1f}%", "#ea580c"),
        (axes[1], online_preds, f"Geodesic HMM (Online)\nMean={m_hmm['mean']:.2f}m | WallCross={m_hmm['wall_cross']:.1f}%", "#2563eb"),
    ]
    for ax, pred_arr, title, col in panels:
        draw_room_background(ax)
        ax.plot(gt[:, 0], gt[:, 1], color="#16a34a", linewidth=2.0, label="Ground Truth", zorder=4)
        ax.plot(pred_arr[:, 0], pred_arr[:, 1], color=col, linewidth=1.4, alpha=0.85, label="Ước lượng", zorder=5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Trục X (m)")
        ax.set_ylabel("Trục Y (m)")
        ax.legend(loc="lower left", fontsize=8)

    fig.suptitle("M2 Stress-Test: Triệt tiêu gai nhảy xuyên tường trên mặt bằng 5.32m × 3.28m", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_m2 = os.path.join(REPORTS_DIR, "hmm_stress_test.png")
    fig.savefig(out_m2, dpi=150)
    plt.close(fig)
    print(f"Đã lưu ảnh M2: {out_m2}")
    return m_raw, m_hmm, m_vit, float(np.mean(latencies))


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    graph = test_m1_map_graph()
    test_m2_stress(graph)
    print("\n[OK] Toàn bộ kiểm thử M1 & M2 đều ĐẠT!")


if __name__ == "__main__":
    main()

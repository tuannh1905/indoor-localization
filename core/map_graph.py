"""
M1: ĐỒ THỊ KHÔNG GIAN ĐI LẠI ĐƯỢC & KHOẢNG CÁCH TRẮC ĐỊA (WALKABLE MAP GRAPH)
Rời rạc hóa diện tích hợp lệ của phòng (5.32m × 3.28m), cắt mọi cạnh đi xuyên
tủ, tường WC, tủ lạnh, tủ bếp, hộp KT và tính trước bảng khoảng cách đi bộ thực tế.
"""

import heapq
import math
import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def segment_intersects_aabb(p1, p2, xmin, ymin, xmax, ymax):
    """Kiểm tra đoạn thẳng p1-p2 có giao với hình chữ nhật [xmin, xmax] × [ymin, ymax] hay không."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx = x2 - x1
    dy = y2 - y1

    t0 = 0.0
    t1 = 1.0

    for p, q in (
        (-dx, x1 - xmin),
        (dx, xmax - x1),
        (-dy, y1 - ymin),
        (dy, ymax - y1),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def segment_intersects_obstacles(p1, p2, margin=0.05, obstacles=None):
    """
    Trả về True nếu đoạn nối p1 -> p2 vượt ngoài biên phòng hoặc cắt qua bất kỳ
    vật cản không được đi vào (có mở rộng biên an toàn margin).
    """
    for px, py in (p1, p2):
        if (
            px < margin
            or px > config.ROOM_WIDTH - margin
            or py < margin
            or py > config.ROOM_LENGTH - margin
        ):
            return True

    obs_list = config.OBSTACLES if obstacles is None else obstacles
    for obs in obs_list:
        xmin = obs["x"] - margin
        ymin = obs["y"] - margin
        xmax = obs["x"] + obs["w"] + margin
        ymax = obs["y"] + obs["h"] + margin
        if segment_intersects_aabb(p1, p2, xmin, ymin, xmax, ymax):
            return True
    return False


class WalkableMapGraph:
    """
    Đồ thị trạng thái trên vùng đi lại được G = (V, E):
      - Nút V: Lưới tâm ô bước `grid_step` thỏa mãn `config.is_walkable(..., margin=margin)`.
      - Cạnh E: Nối 8 hướng lân cận chỉ khi đoạn nối không cắt vật cản.
      - Ma trận `geodesic_dist` (N, N): Khoảng cách đường đi bộ ngắn nhất hợp lệ giữa mọi cặp nút.
    """

    def __init__(self, grid_step=0.20, margin=0.08, edge_margin=0.05):
        self.grid_step = float(grid_step)
        self.margin = float(margin)
        self.edge_margin = float(edge_margin)

        pts = []
        x = self.grid_step * 0.5
        while x < config.ROOM_WIDTH - 1e-6:
            y = self.grid_step * 0.5
            while y < config.ROOM_LENGTH - 1e-6:
                if config.is_walkable(x, y, margin=self.margin):
                    pts.append((round(x, 4), round(y, 4)))
                y += self.grid_step
            x += self.grid_step

        self.states = np.asarray(pts, dtype=float)
        self.num_states = len(self.states)
        if self.num_states == 0:
            raise ValueError("Không sinh được nút hợp lệ nào trên mặt bằng!")

        self.state_regions = [config.get_region_name(px, py) for px, py in self.states]
        self.adj = self._build_adjacency()
        self.is_connected = self._check_connected()
        self.geodesic_dist = self._compute_all_pairs_shortest_paths()

    def _build_adjacency(self):
        adj = [[] for _ in range(self.num_states)]
        max_edge_len = self.grid_step * math.sqrt(2.0) + 1e-6

        for i in range(self.num_states):
            pi = self.states[i]
            for j in range(i + 1, self.num_states):
                pj = self.states[j]
                dist = math.hypot(pj[0] - pi[0], pj[1] - pi[1])
                if dist <= max_edge_len:
                    if not segment_intersects_obstacles(pi, pj, margin=self.edge_margin):
                        adj[i].append((j, dist))
                        adj[j].append((i, dist))
        return adj

    def _check_connected(self):
        if self.num_states == 0:
            return False
        visited = {0}
        queue = [0]
        while queue:
            u = queue.pop()
            for v, _ in self.adj[u]:
                if v not in visited:
                    visited.add(v)
                    queue.append(v)
        return len(visited) == self.num_states

    def _compute_all_pairs_shortest_paths(self):
        n = self.num_states
        dist_mat = np.full((n, n), np.inf, dtype=float)
        for src in range(n):
            d = dist_mat[src]
            d[src] = 0.0
            pq = [(0.0, src)]
            while pq:
                cur_d, u = heapq.heappop(pq)
                if cur_d > d[u]:
                    continue
                for v, w in self.adj[u]:
                    nd = cur_d + w
                    if nd < d[v]:
                        d[v] = nd
                        heapq.heappush(pq, (nd, v))
        return dist_mat

    def nearest_state(self, x, y):
        """Tìm chỉ số nút đi lại được gần tọa độ (x, y) nhất theo Euclidean."""
        dx = self.states[:, 0] - float(x)
        dy = self.states[:, 1] - float(y)
        return int(np.argmin(dx * dx + dy * dy))

    def geodesic_distance(self, p1, p2):
        """Khoảng cách trắc địa xấp xỉ giữa hai tọa độ liên tục (x, y)."""
        i = self.nearest_state(p1[0], p1[1])
        j = self.nearest_state(p2[0], p2[1])
        return float(self.geodesic_dist[i, j])

    def shortest_path(self, p1, p2):
        """Tìm đường đi ngắn nhất trên đồ thị từ nút gần p1 nhất tới nút gần p2 nhất."""
        src = self.nearest_state(p1[0], p1[1])
        dst = self.nearest_state(p2[0], p2[1])
        n = self.num_states
        d = [math.inf] * n
        parent = [-1] * n
        d[src] = 0.0
        pq = [(0.0, src)]

        while pq:
            cur_d, u = heapq.heappop(pq)
            if cur_d > d[u]:
                continue
            if u == dst:
                break
            for v, w in self.adj[u]:
                nd = cur_d + w
                if nd < d[v]:
                    d[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        if math.isinf(d[dst]):
            return math.inf, []

        idx_path = []
        cur = dst
        while cur != -1:
            idx_path.append(cur)
            cur = parent[cur]
        idx_path.reverse()
        coords = [(float(self.states[idx, 0]), float(self.states[idx, 1])) for idx in idx_path]
        return float(d[dst]), coords

    def get_local_neighbors(self, state_idx, radius_m=0.60):
        """Lấy chỉ số tất cả các nút nằm trong bán kính trắc địa <= radius_m quanh state_idx."""
        d_row = self.geodesic_dist[int(state_idx)]
        mask = d_row <= float(radius_m)
        return np.flatnonzero(mask)


_DEFAULT_GRAPH_CACHE = {}


def get_default_map_graph(grid_step=0.20, margin=0.08, edge_margin=0.05):
    """Singleton cache giúp tránh tính lại đồ thị nhiều lần trong cùng tiến trình."""
    key = (round(float(grid_step), 4), round(float(margin), 4), round(float(edge_margin), 4))
    g = _DEFAULT_GRAPH_CACHE.get(key)
    if g is None:
        g = WalkableMapGraph(grid_step=grid_step, margin=margin, edge_margin=edge_margin)
        _DEFAULT_GRAPH_CACHE[key] = g
    return g

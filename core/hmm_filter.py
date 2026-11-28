"""
TẦNG 4: MÔ HÌNH MARKOV ẨN (HIDDEN MARKOV MODEL - HMM)
Cập nhật đệ quy Belief State (Forward Filtering) với Ràng buộc Hình học Vật lý.
"""

import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class HMMGridFilter:
    """
    Bộ lọc HMM thời gian thực cho lưới Zone 2D:
    - Trạng thái ẩn (Hidden States): 12 Zones
    - Ma trận chuyển tiếp A: Ràng buộc theo vận tốc di chuyển vật lý
    - Thuật toán cập nhật: Recursive Forward Filtering (Belief State Update)
    """
    def __init__(self, 
                 cols=config.GRID_COLS, 
                 rows=config.GRID_ROWS, 
                 stay_prob=config.HMM_STAY_PROB, 
                 min_prob=config.HMM_MIN_TRANSITION):
        self.cols = cols
        self.rows = rows
        self.num_states = cols * rows
        self.stay_prob = stay_prob
        self.min_prob = min_prob
        
        # Xây dựng ma trận chuyển tiếp A
        self.A = self._build_transition_matrix()
        
        # Vector niềm tin ban đầu (Khởi đầu đều hoặc tại tâm phòng)
        self.belief = np.ones(self.num_states, dtype=float) / self.num_states

    def _get_neighbors(self, state_id):
        """
        Tìm các Zone lân cận (có thể bước tới trong 200ms)
        Lưới: r = state_id // cols, c = state_id % cols
        """
        r = state_id // self.cols
        c = state_id % self.cols
        neighbors = []
        
        # Các hướng: 4 hướng kề cạnh + 4 hướng chéo liền kề
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                neighbors.append(nr * self.cols + nc)
        return neighbors

    def _build_transition_matrix(self):
        """
        Xây dựng ma trận chuyển tiếp A[i, j] = P(S_t = j | S_{t-1} = i)
        """
        A = np.full((self.num_states, self.num_states), self.min_prob, dtype=float)
        
        for i in range(self.num_states):
            neighbors = self._get_neighbors(i)
            # Ở yên tại chỗ
            A[i, i] = self.stay_prob
            
            # Chia đều phần xác suất còn lại cho các ô liền kề
            rem_prob = (1.0 - self.stay_prob) - (len(neighbors) * self.min_prob)
            if rem_prob > 0 and len(neighbors) > 0:
                prob_per_neighbor = rem_prob / len(neighbors)
                for n in neighbors:
                    A[i, n] += prob_per_neighbor
            
            # Chuẩn hóa hàng
            A[i, :] /= np.sum(A[i, :])
            
        return A

    def update(self, emission_prob):
        """
        Cập nhật niềm tin đệ quy với vector phát xạ mới từ mô hình ML (Tầng 3):
        Belief_t = Normalize( Emission_t * (A^T * Belief_{t-1}) )
        """
        emission = np.asarray(emission_prob, dtype=float)
        
        # Dự đoán bước tiếp theo theo mô hình Markov
        prior = np.dot(self.A.T, self.belief)
        
        # Kết hợp bằng chứng quan sát (Emission)
        posterior = emission * prior
        
        # Chuẩn hóa
        total = np.sum(posterior)
        if total > 0:
            self.belief = posterior / total
        else:
            self.belief = prior / np.sum(prior)
            
        return self.belief

    def get_most_likely_zone(self):
        """Trả về ID của Zone có xác suất cao nhất"""
        return int(np.argmax(self.belief))

    def get_top_k_zones(self, k=3):
        """
        Lấy K zone có xác suất cao nhất kèm xác suất chuẩn hóa.
        Trả về danh sách [(zone_id, normalized_weight), ...]
        """
        k = min(k, self.num_states)
        sorted_indices = np.argsort(self.belief)[::-1][:k]
        top_probs = self.belief[sorted_indices]
        
        # Chuẩn hóa lại tổng trọng số của top K về 1.0
        sum_p = np.sum(top_probs)
        if sum_p > 0:
            weights = top_probs / sum_p
        else:
            weights = np.ones(k) / k
            
        return [(int(idx), float(w)) for idx, w in zip(sorted_indices, weights)]

    def reset(self):
        """Reset niềm tin về trạng thái phân phối đều"""
        self.belief = np.ones(self.num_states, dtype=float) / self.num_states

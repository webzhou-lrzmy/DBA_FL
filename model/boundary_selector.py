import torch
import torch.nn.functional as F
import math

class DynamicBoundarySelector:
    def __init__(self, epsilon_min: float, epsilon_max: float, T_epsilon: int):
        self.epsilon_min = epsilon_min
        self.epsilon_max = epsilon_max
        self.T_epsilon = T_epsilon

    def get_threshold(self, round_idx: int) -> float:
        """Cosine-decayed boundary width (Eq. 5)."""
        t = min(round_idx, self.T_epsilon)
        cos_factor = (1 + math.cos(math.pi * t / self.T_epsilon)) / 2
        return self.epsilon_min + (self.epsilon_max - self.epsilon_min) * cos_factor

    def compute_prediction_margin(self, logits: torch.Tensor) -> torch.Tensor:
        """Prediction margin m_i^t = p_{i,(1)}^t - p_{i,(2)}^t (Eq. 3)."""
        probs = F.softmax(logits, dim=1)
        sorted_probs, _ = torch.sort(probs, dim=1, descending=True)
        return sorted_probs[:, 0] - sorted_probs[:, 1]

    def select_boundary_samples(self, logits: torch.Tensor, round_idx: int) -> torch.Tensor:
        """Select boundary-sensitive samples (Eq. 4)."""
        margins = self.compute_prediction_margin(logits)
        threshold = self.get_threshold(round_idx)
        return margins <= threshold

    def compute_boundary_ratio(self, logits: torch.Tensor, round_idx: int) -> tuple[torch.Tensor, float]:
        """Compute boundary mask and ratio r_k^t (Eq. 6)."""
        boundary_mask = self.select_boundary_samples(logits, round_idx)
        boundary_ratio = boundary_mask.float().mean().item()
        return boundary_mask, boundary_ratio

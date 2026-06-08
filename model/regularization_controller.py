import torch
import math
from .utils import js_divergence

class AdaptiveRegularizationController:
    def __init__(self, lambda_min: float, lambda_max: float, T_warmup: int, 
                 rho_d: float, eta: float, gamma: float, b: float):
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.T_warmup = T_warmup
        self.rho_d = rho_d
        self.eta = eta
        self.gamma = gamma
        self.b = b
        self.discrepancy_estimates: dict[int, float] = {}

    def compute_warmup_factor(self, round_idx: int) -> float:
        """Warm-up factor alpha(t) (Eq. 7)."""
        t = min(round_idx, self.T_warmup)
        if self.T_warmup == 0: return 1.0
        return (1 - math.cos(math.pi * t / self.T_warmup)) / 2

    def compute_anchor_discrepancy(self, current_logits: torch.Tensor, ema_logits: torch.Tensor, boundary_mask: torch.Tensor) -> float:
        """Instantaneous global-anchor discrepancy (Eq. 8)."""
        if boundary_mask.sum() == 0: return 0.0
        current_probs = torch.softmax(current_logits[boundary_mask], dim=1)
        ema_probs = torch.softmax(ema_logits[boundary_mask], dim=1)
        return js_divergence(current_probs, ema_probs).mean().item()

    def update_smoothed_discrepancy(self, client_id: int, instantaneous_d: float) -> float:
        """Exponentially smoothed discrepancy estimate (Eq. 9)."""
        if client_id not in self.discrepancy_estimates:
            self.discrepancy_estimates[client_id] = 0.0
        self.discrepancy_estimates[client_id] = (
            self.rho_d * self.discrepancy_estimates[client_id] + (1 - self.rho_d) * instantaneous_d
        )
        return self.discrepancy_estimates[client_id]

    def decay_discrepancy(self, client_id: int) -> float:
        """Decay discrepancy when B_k^t is empty (Eq. 17)."""
        if client_id in self.discrepancy_estimates:
            self.discrepancy_estimates[client_id] *= self.rho_d
        return self.discrepancy_estimates.get(client_id, 0.0)

    def compute_regularization_strength(self, client_id: int, round_idx: int, boundary_ratio: float, 
                                        current_logits: torch.Tensor, ema_logits: torch.Tensor, boundary_mask: torch.Tensor) -> float:
        """Adaptive regularization strength lambda_k^t (Eq. 11)."""
        alpha = self.compute_warmup_factor(round_idx)
        
        if boundary_mask.sum() > 0:
            instantaneous_d = self.compute_anchor_discrepancy(current_logits, ema_logits, boundary_mask)
            smoothed_d = self.update_smoothed_discrepancy(client_id, instantaneous_d)
        else:
            smoothed_d = self.decay_discrepancy(client_id)
            
        # Instability score (Eq. 10)
        instability_score = self.gamma * (self.eta * boundary_ratio + (1 - self.eta) * smoothed_d - self.b)
        
        # Bounded sigmoid controller (Eq. 11)
        lambda_val = self.lambda_min + (self.lambda_max - self.lambda_min) * alpha * torch.sigmoid(torch.tensor(instability_score)).item()
        return lambda_val

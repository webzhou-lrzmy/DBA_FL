import torch
import torch.nn.functional as F
from .utils import kl_divergence_teacher_to_student

class DualAnchorConsistencyLoss:
    def __init__(self, temperature: float, beta: float):
        self.temperature = temperature
        self.beta = beta

    def compute_consistency_loss(self, local_logits: torch.Tensor, current_global_logits: torch.Tensor, 
                                 ema_global_logits: torch.Tensor, boundary_mask: torch.Tensor) -> torch.Tensor:
        """Dual-anchor output consistency (Eq. 13)."""
        if boundary_mask.sum() == 0:
            return torch.tensor(0.0, device=local_logits.device)
        
        # Temperature-scaled softmax (Eq. 12)
        local_probs = F.softmax(local_logits / self.temperature, dim=1)[boundary_mask]
        global_probs = F.softmax(current_global_logits / self.temperature, dim=1)[boundary_mask]
        ema_probs = F.softmax(ema_global_logits / self.temperature, dim=1)[boundary_mask]
        
        # KL Divergence (Teacher -> Student)
        kl_global = kl_divergence_teacher_to_student(global_probs, local_probs)
        kl_ema = kl_divergence_teacher_to_student(ema_probs, local_probs)
        
        # Weighted combination
        return (self.beta * kl_global + (1 - self.beta) * kl_ema).mean()

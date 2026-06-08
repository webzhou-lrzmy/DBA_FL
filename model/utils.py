import torch
import torch.nn.functional as F
import math

def js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Compute normalized Jensen-Shannon divergence (Eq. 8)."""
    m = 0.5 * (p + q)
    kl_pm = F.kl_div(m.log(), p, reduction='none').sum(dim=1)
    kl_qm = F.kl_div(m.log(), q, reduction='none').sum(dim=1)
    return 0.5 * (kl_pm + kl_qm) / math.log(2)  # Normalized to [0, 1]

def kl_divergence_teacher_to_student(teacher: torch.Tensor, student: torch.Tensor) -> torch.Tensor:
    """Compute KL divergence from teacher to student: KL(teacher || student) (Eq. 14)."""
    return F.kl_div(student.log(), teacher, reduction='none').sum(dim=1)

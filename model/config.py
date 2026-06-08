import torch
from dataclasses import dataclass

@dataclass
class DBAFLConfig:
    """Configuration class for DBA-FL. Centralizes all hyperparameters."""
    # Training configuration
    num_clients: int = 100
    client_fraction: float = 0.1
    num_rounds: int = 200
    batch_size: int = 64
    local_epochs: int = 5
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    
    # Dynamic boundary selection (Section 3.3)
    epsilon_min: float = 0.05
    epsilon_max: float = 0.5
    T_epsilon: int = 200
    
    # Adaptive regularization control (Section 3.4)
    lambda_min: float = 0.0
    lambda_max: float = 1.0
    T_warmup: int = 50
    rho_d: float = 0.9
    eta: float = 0.5
    gamma: float = 2.0
    b: float = 0.3
    
    # Dual-anchor consistency (Section 3.5)
    temperature: float = 2.0
    beta: float = 0.5
    
    # EMA update (Eq. 2)
    mu: float = 0.5
    
    # Dataset
    dataset_name: str = 'cifar10'
    dirichlet_alpha: float = 0.1
    
    # Device
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from torch.utils.data import DataLoader

from .boundary_selector import DynamicBoundarySelector
from .regularization_controller import AdaptiveRegularizationController
from .consistency_loss import DualAnchorConsistencyLoss

class DBAFLClient:
    def __init__(self, client_id: int, model: nn.Module, dataset, config):
        self.client_id = client_id
        self.model = model.to(config.device)
        self.dataset = dataset
        self.config = config
        
        self.boundary_selector = DynamicBoundarySelector(
            config.epsilon_min, config.epsilon_max, config.T_epsilon
        )
        self.reg_controller = AdaptiveRegularizationController(
            config.lambda_min, config.lambda_max, config.T_warmup, 
            config.rho_d, config.eta, config.gamma, config.b
        )
        self.consistency_loss_fn = DualAnchorConsistencyLoss(
            config.temperature, config.beta
        )

    def local_train(self, global_model_state: dict, ema_model_state: dict, round_idx: int) -> tuple[dict, float]:
        cfg = self.config
        
        # Load global model
        self.model.load_state_dict(global_model_state)
        self.model.train()
        
        # Reference models (no grad)
        global_model = copy.deepcopy(self.model).eval()
        ema_model = copy.deepcopy(self.model).load_state_dict(ema_model_state) or copy.deepcopy(self.model)
        ema_model.load_state_dict(ema_model_state)
        ema_model.eval()
        
        optimizer = torch.optim.SGD(self.model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
        dataloader = DataLoader(self.dataset, batch_size=cfg.batch_size, shuffle=True)
        
        # Step 1: Identify boundary samples on the entire local dataset (Algorithm 1 line 13-14)
        all_logits = []
        with torch.no_grad():
            for inputs, _ in dataloader:
                all_logits.append(global_model(inputs.to(cfg.device)))
        all_logits = torch.cat(all_logits, dim=0)
        boundary_mask, boundary_ratio = self.boundary_selector.compute_boundary_ratio(all_logits, round_idx)
        
        # Step 2: Compute adaptive lambda (Algorithm 1 line 15-22)
        # Need EMA logits for discrepancy
        all_ema_logits = []
        with torch.no_grad():
            for inputs, _ in dataloader:
                all_ema_logits.append(ema_model(inputs.to(cfg.device)))
        all_ema_logits = torch.cat(all_ema_logits, dim=0)
        
        lambda_k_t = self.reg_controller.compute_regularization_strength(
            self.client_id, round_idx, boundary_ratio, all_logits, all_ema_logits, boundary_mask
        )
        
        # Step 3: Local training loop (Algorithm 1 line 24-33)
        total_loss = 0.0
        num_batches = 0
        sample_idx = 0
        
        for epoch in range(cfg.local_epochs):
            for inputs, targets in dataloader:
                inputs, targets = inputs.to(cfg.device), targets.to(cfg.device)
                batch_size = inputs.size(0)
                
                # Local forward
                local_logits = self.model(inputs)
                task_loss = F.cross_entropy(local_logits, targets)
                
                # Batch boundary mask
                batch_boundary_mask = boundary_mask[sample_idx : sample_idx + batch_size].to(cfg.device)
                sample_idx += batch_size
                
                # Reference forward for current batch
                with torch.no_grad():
                    global_logits_batch = global_model(inputs)
                    ema_logits_batch = ema_model(inputs)
                
                # Consistency loss
                cons_loss = self.consistency_loss_fn.compute_consistency_loss(
                    local_logits, global_logits_batch, ema_logits_batch, batch_boundary_mask
                )
                
                # Total loss (Eq. 16)
                loss = task_loss + lambda_k_t * cons_loss
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            sample_idx = 0 # Reset for next epoch
            
        return self.model.state_dict(), total_loss / num_batches

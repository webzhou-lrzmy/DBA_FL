import torch
import copy
import numpy as np
from collections import OrderedDict
from torch.utils.data import DataLoader
from .client import DBAFLClient

class DBAFLServer:
    def __init__(self, model: torch.nn.Module, clients: list[DBAFLClient], config):
        self.global_model = model.to(config.device)
        self.ema_model = copy.deepcopy(model).to(config.device)
        self.clients = clients
        self.config = config
        
        # w_bar^0 = w^0
        self.ema_model.load_state_dict(self.global_model.state_dict())

    def select_clients(self) -> list[DBAFLClient]:
        num_selected = max(1, int(self.config.client_fraction * len(self.clients)))
        selected_indices = np.random.choice(len(self.clients), size=num_selected, replace=False)
        return [self.clients[i] for i in selected_indices]

    def aggregate_models(self, client_states: list[dict], client_weights: list[float]) -> dict:
        """FedAvg aggregation (Eq. 18)."""
        total_weight = sum(client_weights)
        normalized_weights = [w / total_weight for w in client_weights]
        
        aggregated_state = OrderedDict()
        for key in client_states[0].keys():
            aggregated_state[key] = sum(w * state[key].float() for w, state in zip(normalized_weights, client_states))
        return aggregated_state

    def update_ema_model(self) -> None:
        """Update EMA global model (Eq. 19)."""
        ema_state = self.ema_model.state_dict()
        global_state = self.global_model.state_dict()
        for key in ema_state.keys():
            ema_state[key] = self.config.mu * ema_state[key] + (1 - self.config.mu) * global_state[key]
        self.ema_model.load_state_dict(ema_state)

    def train_round(self, round_idx: int) -> dict:
        selected_clients = self.select_clients()
        global_state = self.global_model.state_dict()
        ema_state = self.ema_model.state_dict()
        
        client_states, client_weights, total_loss = [], [], 0.0
        for client in selected_clients:
            state, loss = client.local_train(global_state, ema_state, round_idx)
            client_states.append(state)
            client_weights.append(len(client.dataset))
            total_loss += loss
            
        aggregated_state = self.aggregate_models(client_states, client_weights)
        self.global_model.load_state_dict(aggregated_state)
        self.update_ema_model()
        
        return {'round': round_idx, 'loss': total_loss / len(selected_clients)}

    def evaluate(self, test_loader: DataLoader) -> dict:
        self.global_model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(self.config.device), targets.to(self.config.device)
                outputs = self.global_model(inputs)
                _, predicted = torch.max(outputs, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        return {'accuracy': 100.0 * correct / total}

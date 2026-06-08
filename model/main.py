import torch
import copy
from torch.utils.data import DataLoader
from .config import DBAFLConfig
from .models import SimpleCNN, resnet18
from .data_utils import create_non_iid_datasets
from .client import DBAFLClient
from .server import DBAFLServer

def main():
    config = DBAFLConfig()
    print(f"Initializing DBA-FL on {config.device} with dataset {config.dataset_name}")
    
    # Data
    client_datasets, test_dataset = create_non_iid_datasets(config)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    
    # Model
    if config.dataset_name == 'mnist':
        model = SimpleCNN()
    elif config.dataset_name == 'cifar10':
        model = resnet18(num_classes=10)
    else:
        model = resnet18(num_classes=100)
        
    # Clients & Server
    clients = [DBAFLClient(i, copy.deepcopy(model), ds, config) for i, ds in enumerate(client_datasets)]
    server = DBAFLServer(copy.deepcopy(model), clients, config)
    
    # Training
    for round_idx in range(config.num_rounds):
        metrics = server.train_round(round_idx)
        
        if (round_idx + 1) % 10 == 0:
            eval_metrics = server.evaluate(test_loader)
            print(f"Round {round_idx+1}/{config.num_rounds} | Loss: {metrics['loss']:.4f} | Test Acc: {eval_metrics['accuracy']:.2f}%")

if __name__ == '__main__':
    main()

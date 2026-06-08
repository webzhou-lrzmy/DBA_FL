import torch
import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms

def create_non_iid_datasets(config):
    num_clients = config.num_clients
    alpha = config.dirichlet_alpha
    name = config.dataset_name
    
    configs = {
        'mnist': (datasets.MNIST, 10, transforms.ToTensor()),
        'cifar10': (datasets.CIFAR10, 10, transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()])),
        'cifar100': (datasets.CIFAR100, 100, transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()]))
    }
    DatasetClass, num_classes, transform = configs[name]
    
    trainset = DatasetClass(root='./data', train=True, download=True, transform=transform)
    testset = DatasetClass(root='./data', train=False, download=True, transform=transforms.ToTensor())
    
    targets = torch.tensor(trainset.targets)
    label_distribution = np.random.dirichlet([alpha] * num_classes, size=num_clients)
    
    client_indices = [[] for _ in range(num_clients)]
    class_indices = [torch.where(targets == c)[0] for c in range(num_classes)]
    
    for client_idx in range(num_clients):
        for class_idx in range(num_classes):
            num_samples = int(label_distribution[client_idx, class_idx] * len(class_indices[class_idx]))
            selected = torch.randperm(len(class_indices[class_idx]))[:num_samples]
            client_indices[client_idx].extend(class_indices[class_idx][selected].tolist())
            
    return [Subset(trainset, indices) for indices in client_indices], testset

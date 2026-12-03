import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Matrix product, then ReLU and a scale.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ y) * 0.5

m = 1024
k = 768
n = 1536

def get_inputs():
    return [torch.randn(m, k), torch.randn(k, n)]

def get_init_inputs():
    return []

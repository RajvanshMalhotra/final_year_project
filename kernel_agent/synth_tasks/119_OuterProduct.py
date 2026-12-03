import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Outer product of two vectors.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.outer(x, y)

m = 4096
n = 3072

def get_inputs():
    return [torch.randn(m), torch.randn(n)]

def get_init_inputs():
    return []

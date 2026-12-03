import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Range over the dimension given at init.
    """
    def __init__(self, dim: int):
        super(Model, self).__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.amax(x, dim=self.dim) - torch.amin(x, dim=self.dim)

rows = 16384
cols = 256
reduce_dim = 0

def get_inputs():
    return [torch.randn(rows, cols)]

def get_init_inputs():
    return [reduce_dim]

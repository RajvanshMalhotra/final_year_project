import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Applies Log1pAbs elementwise.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log1p(torch.abs(x))

rows = 2048
cols = 4096

def get_inputs():
    return [torch.randn(rows, cols)]

def get_init_inputs():
    return []

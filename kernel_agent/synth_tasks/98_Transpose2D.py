import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Transpose2D of a matrix.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.t().contiguous()

rows = 2048
cols = 2048

def get_inputs():
    return [torch.randn(rows, cols)]

def get_init_inputs():
    return []

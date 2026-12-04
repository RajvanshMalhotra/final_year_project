import torch
import torch.nn as nn

class Model(nn.Module):
    """
    LastDimRange over the last dimension.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.amax(x, dim=-1) - torch.amin(x, dim=-1)

rows = 2048
cols = 4096

def get_inputs():
    return [torch.randn(rows, cols)]

def get_init_inputs():
    return []

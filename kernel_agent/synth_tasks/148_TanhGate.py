import torch
import torch.nn as nn

class Model(nn.Module):
    """
    tanh(x) gated by sigmoid(y).
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x) * torch.sigmoid(y)

rows = 512
cols = 1000

def get_inputs():
    return [torch.randn(rows, cols), torch.randn(rows, cols)]

def get_init_inputs():
    return []

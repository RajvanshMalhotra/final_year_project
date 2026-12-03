import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Applies Logit elementwise.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.logit(torch.sigmoid(x), eps=1e-6)

rows = 2048
cols = 4096

def get_inputs():
    return [torch.randn(rows, cols)]

def get_init_inputs():
    return []

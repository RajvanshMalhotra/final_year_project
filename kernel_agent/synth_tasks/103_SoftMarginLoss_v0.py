import torch
import torch.nn as nn

class Model(nn.Module):
    """
    SoftMarginLoss, averaged to a scalar.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.soft_margin_loss(x, torch.sign(y))

rows = 2048
cols = 4096

def get_inputs():
    return [torch.randn(rows, cols), torch.randn(rows, cols)]

def get_init_inputs():
    return []

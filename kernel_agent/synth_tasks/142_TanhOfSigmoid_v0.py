import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Applies TanhOfSigmoid elementwise.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(torch.sigmoid(x))

rows = 512
cols = 1000

def get_inputs():
    return [torch.randn(rows, cols)]

def get_init_inputs():
    return []

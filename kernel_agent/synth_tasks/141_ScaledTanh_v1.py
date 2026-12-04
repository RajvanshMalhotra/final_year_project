import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Applies ScaledTanh elementwise.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 1.7159 * torch.tanh(0.6667 * x)

b = 32
n = 512
d = 384

def get_inputs():
    return [torch.randn(b, n, d)]

def get_init_inputs():
    return []

import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Applies SoftClip elementwise.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 3.0 * torch.tanh(x / 3.0)

b = 32
n = 512
d = 384

def get_inputs():
    return [torch.randn(b, n, d)]

def get_init_inputs():
    return []

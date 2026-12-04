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

b = 32
n = 512
d = 384

def get_inputs():
    return [torch.randn(b, n, d)]

def get_init_inputs():
    return []

import torch
import torch.nn as nn

class Model(nn.Module):
    """
    RowCenter over the last dimension.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - torch.mean(x, dim=-1, keepdim=True)

b = 32
n = 512
d = 384

def get_inputs():
    return [torch.randn(b, n, d)]

def get_init_inputs():
    return []

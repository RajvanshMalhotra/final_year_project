import torch
import torch.nn as nn

class Model(nn.Module):
    """
    ScaleShift with learned per-feature parameters.
    """
    def __init__(self, features: int):
        super(Model, self).__init__()
        self.weight = nn.Parameter(torch.randn(features))
        self.bias = nn.Parameter(torch.randn(features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight + self.bias

batch_size = 2048
features = 4096

def get_inputs():
    return [torch.randn(batch_size, features)]

def get_init_inputs():
    return [features]

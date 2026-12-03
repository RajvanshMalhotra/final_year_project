import torch
import torch.nn as nn

class Model(nn.Module):
    """
    PReLUChannel with learned per-feature parameters.
    """
    def __init__(self, features: int):
        super(Model, self).__init__()
        self.weight = nn.Parameter(torch.rand(features) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(x >= 0, x, self.weight.view(1, -1) * x)

batch_size = 2048
features = 4096

def get_inputs():
    return [torch.randn(batch_size, features)]

def get_init_inputs():
    return [features]

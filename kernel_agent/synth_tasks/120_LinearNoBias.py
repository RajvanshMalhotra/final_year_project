import torch
import torch.nn as nn

class Model(nn.Module):
    """
    Linear layer without bias (weight is a parameter).
    """
    def __init__(self, in_features: int, out_features: int):
        super(Model, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.t()

batch_size = 1024
in_features = 1536
out_features = 768

def get_inputs():
    return [torch.randn(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]

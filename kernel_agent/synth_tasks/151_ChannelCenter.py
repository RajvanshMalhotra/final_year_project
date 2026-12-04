import torch
import torch.nn as nn

class Model(nn.Module):
    """
    ChannelCenter over the channel dimension.
    """
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - torch.mean(x, dim=1, keepdim=True)

batch = 16
channels = 96
height = 64
width = 63

def get_inputs():
    return [torch.randn(batch, channels, height, width)]

def get_init_inputs():
    return []

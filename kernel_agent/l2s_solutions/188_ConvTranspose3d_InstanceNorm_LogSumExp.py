import torch
import torch.nn as nn
import triton
import triton.language as tl


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.inorm = nn.InstanceNorm3d(out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.inorm(x)
        x = torch.logsumexp(x, dim=1, keepdim=True)
        return x

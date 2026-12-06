import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_relu_swish_subtract_0(x_ptr, n, C, S, subtract_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.maximum(v, 0.0)
    v = v * tl.sigmoid(v)
    v = v - subtract_value
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, num_groups):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_relu_swish_subtract_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.subtract_value, BLOCK=1024)
        x = self.group_norm(x)
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_scaling_0(x_ptr, n, C, S, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * scaling_factor
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_subtract_1(x_ptr, n, C, S, subtract_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v - subtract_value
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, subtract_value):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.inorm = nn.InstanceNorm3d(out_channels)
        self.subtract_value = subtract_value

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_scaling_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.scaling_factor, BLOCK=1024)
        x = self.inorm(x)
        x = torch.nn.functional.avg_pool3d(x, 2)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_subtract_1[(triton.cdiv(n, 1024),)](x, n, C, S, self.subtract_value, BLOCK=1024)
        return x

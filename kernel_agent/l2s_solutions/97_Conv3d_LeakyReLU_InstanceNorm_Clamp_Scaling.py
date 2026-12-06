import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_leakyrelu_0(x_ptr, n, C, S, negative_slope, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.where(v >= 0, v, v * negative_slope)
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_clamp_scaling_1(x_ptr, n, C, S, clamp_min, clamp_max, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
    v = v * scaling_factor
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, negative_slope, clamp_min, clamp_max, scaling_factor):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.negative_slope = negative_slope
        self.inorm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_leakyrelu_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.negative_slope, BLOCK=1024)
        x = self.inorm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_clamp_scaling_1[(triton.cdiv(n, 1024),)](x, n, C, S, self.clamp_min, self.clamp_max, self.scaling_factor, BLOCK=1024)
        return x

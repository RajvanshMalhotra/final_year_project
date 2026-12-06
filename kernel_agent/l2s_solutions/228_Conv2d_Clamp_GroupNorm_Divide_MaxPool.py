import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_clamp_0(x_ptr, n, C, S, clamp_min, clamp_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_divide_1(x_ptr, n, C, S, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v / divisor
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, clamp_min, clamp_max, num_groups, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.divisor = divisor

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_clamp_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.clamp_min, self.clamp_max, BLOCK=1024)
        x = self.group_norm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_divide_1[(triton.cdiv(n, 1024),)](x, n, C, S, self.divisor, BLOCK=1024)
        x = torch.nn.functional.max_pool2d(x, 2)
        return x

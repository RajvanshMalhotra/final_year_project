import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_tanh_divide_0(x_ptr, n, C, S, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    v = v / divisor
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_scaling_1(x_ptr, n, C, S, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * scaling_factor
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, scaling_factor):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_tanh_divide_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.divisor, BLOCK=1024)
        x = torch.sum(x, dim=1, keepdim=True)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_scaling_1[(triton.cdiv(n, 1024),)](x, n, C, S, self.scaling_factor, BLOCK=1024)
        return x

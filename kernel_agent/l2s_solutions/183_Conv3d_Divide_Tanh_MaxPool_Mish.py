import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_divide_tanh_0(x_ptr, n, C, S, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_mish_1(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * (2.0 * tl.sigmoid(2.0 * tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))) - 1.0)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_divide_tanh_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.divisor, BLOCK=1024)
        x = torch.nn.functional.max_pool3d(x, 2)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_mish_1[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        return x

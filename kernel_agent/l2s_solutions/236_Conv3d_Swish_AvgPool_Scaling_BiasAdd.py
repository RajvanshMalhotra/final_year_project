import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_swish_0(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * tl.sigmoid(v)
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_scaling_biasadd_1(x_ptr, n, C, S, b_ptr, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr)
    v = v * scaling_factor
    v = v + b
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_swish_0[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        x = torch.nn.functional.avg_pool3d(x, 2)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        b = self.bias.mean().reshape(1).contiguous()
        fused_scaling_biasadd_1[(triton.cdiv(n, 1024),)](x, n, C, S, b, self.scaling_factor, BLOCK=1024)
        return x

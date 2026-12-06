import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_relu_0(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.maximum(v, 0.0)
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_biasadd_1(x_ptr, n, C, S, b_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + (offs // S) % C, mask=mask, other=0.0)
    v = v + b
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.inorm = nn.InstanceNorm3d(out_channels)
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_relu_0[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        x = self.inorm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        b = self.bias.reshape(-1).contiguous()
        fused_biasadd_1[(triton.cdiv(n, 1024),)](x, n, C, S, b, BLOCK=1024)
        return x

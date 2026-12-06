import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_biasadd_0(x_ptr, n, C, S, b_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + (offs // S) % C, mask=mask, other=0.0)
    v = v + b
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_clamp_sigmoid_1(x_ptr, n, C, S, clamp_min, clamp_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
    v = tl.sigmoid(v)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        b = self.bias.reshape(-1).contiguous()
        fused_biasadd_0[(triton.cdiv(n, 1024),)](x, n, C, S, b, BLOCK=1024)
        x = torch.nn.functional.max_pool3d(x, 2)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_clamp_sigmoid_1[(triton.cdiv(n, 1024),)](x, n, C, S, self.clamp_min, self.clamp_max, BLOCK=1024)
        return x

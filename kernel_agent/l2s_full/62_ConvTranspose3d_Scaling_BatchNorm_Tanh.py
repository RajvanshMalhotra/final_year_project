import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_pre_0(x_ptr, n, C, S, scaling_factor, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    c = (offs // S) % C
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    v = v * scaling_factor
    tl.store(x_ptr + offs, v, mask=m)


@triton.jit
def fused_post_0(x_ptr, n, C, S, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    c = (offs // S) % C
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    tl.store(x_ptr + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scaling_factor = scaling_factor
        self.bn = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        x = x.contiguous()
        fused_pre_0[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), x.shape[1], x.numel() // (x.shape[0] * x.shape[1]), self.scaling_factor, BLOCK=1024)
        x = self.bn(x)
        x = x.contiguous()
        x = x.contiguous()
        fused_post_0[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), x.shape[1], x.numel() // (x.shape[0] * x.shape[1]), BLOCK=1024)
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_pre_0(x_ptr, n, C, S, negative_slope, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    c = (offs // S) % C
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    v = v * (2.0 * tl.sigmoid(2.0 * tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))) - 1.0)
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    v = tl.where(v >= 0, v, v * negative_slope)
    tl.store(x_ptr + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, negative_slope):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.negative_slope = negative_slope
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        x = x.contiguous()
        fused_pre_0[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), x.shape[1], x.numel() // (x.shape[0] * x.shape[1]), self.negative_slope, BLOCK=1024)
        x = self.bn(x)
        x = x.contiguous()
        return x

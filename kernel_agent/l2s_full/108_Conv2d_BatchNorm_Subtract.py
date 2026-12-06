import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_post_0(x_ptr, n, C, S, subtract_value, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    c = (offs // S) % C
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    v = v - subtract_value
    tl.store(x_ptr + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.subtract_value = subtract_value

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        x = self.bn(x)
        x = x.contiguous()
        x = x.contiguous()
        fused_post_0[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), x.shape[1], x.numel() // (x.shape[0] * x.shape[1]), self.subtract_value, BLOCK=1024)
        return x

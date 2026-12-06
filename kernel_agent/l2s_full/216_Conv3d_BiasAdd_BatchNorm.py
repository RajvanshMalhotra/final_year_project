import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_pre_0(x_ptr, n, C, S, pb_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    c = (offs // S) % C
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    v = v + tl.load(pb_ptr + c)
    tl.store(x_ptr + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)
        self.bn = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        x = x.contiguous()
        fused_pre_0[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), x.shape[1], x.numel() // (x.shape[0] * x.shape[1]), self.bias.reshape(-1), BLOCK=1024)
        x = self.bn(x)
        x = x.contiguous()
        return x

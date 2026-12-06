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
def fused_max_1(x_ptr, y_ptr, C, S, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = s < S
    base = b.to(tl.int64) * C * S
    acc = tl.full([BLOCK], float('-inf'), tl.float32)
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)
        acc = tl.maximum(acc, v)
    v = acc
    ch = 0
    tl.store(y_ptr + b.to(tl.int64) * S + s, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bn = nn.BatchNorm3d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        x = x.contiguous()
        fused_pre_0[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), x.shape[1], x.numel() // (x.shape[0] * x.shape[1]), self.scaling_factor, BLOCK=1024)
        x = self.bn(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        y = torch.empty((B, 1) + tuple(x.shape[2:]), device=x.device, dtype=x.dtype)
        fused_max_1[(B, triton.cdiv(S, 256))](x, y, C, S, BLOCK=256)
        x = y
        return x

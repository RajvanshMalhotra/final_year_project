import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_softmax_1(x_ptr, y_ptr, C, S, divisor, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = s < S
    base = b.to(tl.int64) * C * S
    mx = tl.full([BLOCK], float('-inf'), tl.float32)
    sm = tl.zeros([BLOCK], tl.float32)
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)
        nm = tl.maximum(mx, v)
        sm = sm * tl.exp(mx - nm) + tl.exp(v - nm)
        mx = nm
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)
        v = tl.exp(v - mx) / sm
        v = v / divisor
        tl.store(y_ptr + base + ch * S + s, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm3d(out_channels)
        self.divisor = divisor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        x = self.bn(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        y = torch.empty_like(x)
        fused_softmax_1[(B, triton.cdiv(S, 256))](x, y, C, S, self.divisor, BLOCK=256)
        x = y
        return x

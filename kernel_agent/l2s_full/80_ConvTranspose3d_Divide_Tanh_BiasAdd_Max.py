import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_max_0(x_ptr, y_ptr, C, S, pb_ptr, divisor, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = s < S
    base = b.to(tl.int64) * C * S
    acc = tl.full([BLOCK], float('-inf'), tl.float32)
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)
        v = v / divisor
        v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
        v = v + tl.load(pb_ptr + ch)
        acc = tl.maximum(acc, v)
    v = acc
    ch = 0
    tl.store(y_ptr + b.to(tl.int64) * S + s, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, divisor, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.divisor = divisor
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        y = torch.empty((B, 1) + tuple(x.shape[2:]), device=x.device, dtype=x.dtype)
        fused_max_0[(B, triton.cdiv(S, 256))](x, y, C, S, self.bias.reshape(-1), self.divisor, BLOCK=256)
        x = y
        return x

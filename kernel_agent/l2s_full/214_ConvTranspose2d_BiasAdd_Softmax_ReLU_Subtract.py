import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_softmax_0(x_ptr, y_ptr, C, S, pb_ptr, subtract_value, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = s < S
    base = b.to(tl.int64) * C * S
    mx = tl.full([BLOCK], float('-inf'), tl.float32)
    sm = tl.zeros([BLOCK], tl.float32)
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)
        v = v + tl.load(pb_ptr + ch)
        nm = tl.maximum(mx, v)
        sm = sm * tl.exp(mx - nm) + tl.exp(v - nm)
        mx = nm
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)
        v = v + tl.load(pb_ptr + ch)
        v = tl.exp(v - mx) / sm
        v = tl.maximum(v, 0.0)
        v = v - subtract_value
        tl.store(y_ptr + base + ch * S + s, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, subtract_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)
        self.subtract_value = subtract_value

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        y = torch.empty_like(x)
        fused_softmax_0[(B, triton.cdiv(S, 256))](x, y, C, S, self.bias.reshape(-1), self.subtract_value, BLOCK=256)
        x = y
        return x

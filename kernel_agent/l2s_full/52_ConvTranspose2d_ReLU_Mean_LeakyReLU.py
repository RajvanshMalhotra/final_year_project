import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_mean_0(x_ptr, y_ptr, C, S, negative_slope, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = s < S
    base = b.to(tl.int64) * C * S
    acc = tl.zeros([BLOCK], tl.float32)
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)
        v = tl.maximum(v, 0.0)
        acc += v
    v = acc / C
    ch = 0
    v = tl.where(v >= 0, v, v * negative_slope)
    tl.store(y_ptr + b.to(tl.int64) * S + s, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, negative_slope):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.negative_slope = negative_slope

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        y = torch.empty((B, 1) + tuple(x.shape[2:]), device=x.device, dtype=x.dtype)
        fused_mean_0[(B, triton.cdiv(S, 256))](x, y, C, S, self.negative_slope, BLOCK=256)
        x = y
        return x

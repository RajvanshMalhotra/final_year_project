import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_globalavgpool_0(x_ptr, y_ptr, R, S, NG, CPG, negative_slope, scaling_factor, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * R
    g = row % NG
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.where(v >= 0, v, v * negative_slope)
        acc += tl.where(m, v, 0.0)
    tot = tl.sum(acc, axis=0)
    mean = tot / R
    v = mean
    v = v * scaling_factor
    tl.store(y_ptr + row, v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, negative_slope, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.negative_slope = negative_slope
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        R, NG, CPG, rows = S, C, 1, B * C
        y = torch.empty(x.shape[:2] + (1,) * (x.dim() - 2), device=x.device, dtype=x.dtype)
        fused_globalavgpool_0[(rows,)](x, y, R, S, NG, CPG, self.negative_slope, self.scaling_factor, AFFINE=False, BLOCK=1024)
        x = y
        return x

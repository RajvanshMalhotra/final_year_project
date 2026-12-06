import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_instancenorm_0(x_ptr, y_ptr, R, S, NG, CPG, w_ptr, nb_ptr, eps, negative_slope, divisor, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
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
        v = v * tl.sigmoid(v)
        v = v / divisor
        acc += tl.where(m, v, 0.0)
    tot = tl.sum(acc, axis=0)
    mean = tot / R
    acc2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.where(v >= 0, v, v * negative_slope)
        v = v * tl.sigmoid(v)
        v = v / divisor
        d = tl.where(m, v - mean, 0.0)
        acc2 += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(acc2, axis=0) / R + eps)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.where(v >= 0, v, v * negative_slope)
        v = v * tl.sigmoid(v)
        v = v / divisor
        v = (v - mean) * rstd
        if AFFINE:
            v = v * tl.load(w_ptr + c, mask=m, other=1.0) + tl.load(nb_ptr + c, mask=m, other=0.0)
        tl.store(y_ptr + base + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, negative_slope, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.negative_slope = negative_slope
        self.divisor = divisor
        self.inorm = nn.InstanceNorm2d(out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        R, NG, CPG, rows = S, C, 1, B * C
        y = torch.empty_like(x)
        fused_instancenorm_0[(rows,)](x, y, R, S, NG, CPG, self.inorm.weight if self.inorm.weight is not None else x, self.inorm.bias if self.inorm.weight is not None else x, self.inorm.eps, self.negative_slope, self.divisor, AFFINE=self.inorm.weight is not None, BLOCK=1024)
        x = y
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_mean_0(x_ptr, y_ptr, R, S, NG, CPG, negative_slope, subtract_value, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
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
        v = v - subtract_value
        acc += tl.where(m, v, 0.0)
    tot = tl.sum(acc, axis=0)
    mean = tot / R
    v = mean
    tl.store(y_ptr + row, v)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, subtract_value):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.negative_slope = negative_slope
        self.subtract_value = subtract_value

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        B, F = x.shape
        R, S, NG, CPG, rows = F, 1, 1, F, B
        y = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        fused_mean_0[(rows,)](x, y, R, S, NG, CPG, self.negative_slope, self.subtract_value, AFFINE=False, BLOCK=1024)
        x = y
        return x

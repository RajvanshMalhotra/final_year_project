import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_softmax_0(x_ptr, y_ptr, R, S, NG, CPG, negative_slope, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * R
    g = row % NG
    mx = tl.full([BLOCK], float('-inf'), tl.float32)
    sm = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = v * tl.sigmoid(v)
        v = tl.where(v >= 0, v, v * negative_slope)
        v = tl.where(m, v, float('-inf'))
        nm = tl.maximum(mx, v)
        sm = tl.where(nm == float('-inf'), 0.0, sm * tl.exp(mx - nm) + tl.where(m, tl.exp(v - nm), 0.0))
        mx = nm
    M = tl.max(mx, axis=0)
    T = tl.sum(tl.where(mx == float('-inf'), 0.0, sm * tl.exp(mx - M)), axis=0)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = v * tl.sigmoid(v)
        v = tl.where(v >= 0, v, v * negative_slope)
        v = tl.exp(v - M) / T
        v = v * tl.sigmoid(v)
        tl.store(y_ptr + base + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.negative_slope = negative_slope

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        B, F = x.shape
        R, S, NG, CPG, rows = F, 1, 1, F, B
        y = torch.empty_like(x)
        fused_softmax_0[(rows,)](x, y, R, S, NG, CPG, self.negative_slope, AFFINE=False, BLOCK=1024)
        x = y
        return x

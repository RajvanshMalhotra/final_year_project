import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_layernorm_0(x_ptr, y_ptr, R, S, NG, CPG, w_ptr, nb_ptr, eps, clamp_min, clamp_max, subtract_value, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * R
    g = row % NG
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
        v = v - subtract_value
        acc += tl.where(m, v, 0.0)
    tot = tl.sum(acc, axis=0)
    mean = tot / R
    acc2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
        v = v - subtract_value
        d = tl.where(m, v - mean, 0.0)
        acc2 += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(acc2, axis=0) / R + eps)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
        v = v - subtract_value
        v = (v - mean) * rstd
        if AFFINE:
            v = v * tl.load(w_ptr + c, mask=m, other=1.0) + tl.load(nb_ptr + c, mask=m, other=0.0)
        tl.store(y_ptr + base + offs, v, mask=m)


@triton.jit
def fused_softmax_1(x_ptr, y_ptr, R, S, NG, CPG, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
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
        v = tl.exp(v - M) / T
        tl.store(y_ptr + base + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, clamp_min, clamp_max, subtract_value):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.subtract_value = subtract_value
        self.ln = nn.LayerNorm(out_features)

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        B, F = x.shape
        R, S, NG, CPG, rows = F, 1, 1, F, B
        y = torch.empty_like(x)
        fused_layernorm_0[(rows,)](x, y, R, S, NG, CPG, self.ln.weight if self.ln.weight is not None else x, self.ln.bias if self.ln.weight is not None else x, self.ln.eps, self.clamp_min, self.clamp_max, self.subtract_value, AFFINE=self.ln.weight is not None, BLOCK=1024)
        x = y
        B, F = x.shape
        R, S, NG, CPG, rows = F, 1, 1, F, B
        y = torch.empty_like(x)
        fused_softmax_1[(rows,)](x, y, R, S, NG, CPG, AFFINE=False, BLOCK=1024)
        x = y
        return x

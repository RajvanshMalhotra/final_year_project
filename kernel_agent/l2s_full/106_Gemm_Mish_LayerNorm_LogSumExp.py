import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_layernorm_0(x_ptr, y_ptr, R, S, NG, CPG, w_ptr, nb_ptr, eps, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * R
    g = row % NG
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = v * (2.0 * tl.sigmoid(2.0 * tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))) - 1.0)
        acc += tl.where(m, v, 0.0)
    tot = tl.sum(acc, axis=0)
    mean = tot / R
    acc2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = v * (2.0 * tl.sigmoid(2.0 * tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))) - 1.0)
        d = tl.where(m, v - mean, 0.0)
        acc2 += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(acc2, axis=0) / R + eps)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = v * (2.0 * tl.sigmoid(2.0 * tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))) - 1.0)
        v = (v - mean) * rstd
        if AFFINE:
            v = v * tl.load(w_ptr + c, mask=m, other=1.0) + tl.load(nb_ptr + c, mask=m, other=0.0)
        tl.store(y_ptr + base + offs, v, mask=m)


@triton.jit
def fused_logsumexp_1(x_ptr, y_ptr, R, S, NG, CPG, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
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
    v = M + tl.log(T)
    tl.store(y_ptr + row, v)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        B, F = x.shape
        R, S, NG, CPG, rows = F, 1, 1, F, B
        y = torch.empty_like(x)
        fused_layernorm_0[(rows,)](x, y, R, S, NG, CPG, self.ln.weight if self.ln.weight is not None else x, self.ln.bias if self.ln.weight is not None else x, self.ln.eps, AFFINE=self.ln.weight is not None, BLOCK=1024)
        x = y
        B, F = x.shape
        R, S, NG, CPG, rows = F, 1, 1, F, B
        y = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        fused_logsumexp_1[(rows,)](x, y, R, S, NG, CPG, AFFINE=False, BLOCK=1024)
        x = y
        return x

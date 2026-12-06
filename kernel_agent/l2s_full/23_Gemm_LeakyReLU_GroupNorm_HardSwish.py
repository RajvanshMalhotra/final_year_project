import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_groupnorm_0(x_ptr, y_ptr, R, S, NG, CPG, w_ptr, nb_ptr, eps, negative_slope, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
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
    acc2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.where(v >= 0, v, v * negative_slope)
        d = tl.where(m, v - mean, 0.0)
        acc2 += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(acc2, axis=0) / R + eps)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.where(v >= 0, v, v * negative_slope)
        v = (v - mean) * rstd
        if AFFINE:
            v = v * tl.load(w_ptr + c, mask=m, other=1.0) + tl.load(nb_ptr + c, mask=m, other=0.0)
        v = v * tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0) / 6.0
        tl.store(y_ptr + base + offs, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, negative_slope, num_groups):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.negative_slope = negative_slope
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        B, F = x.shape
        G = self.group_norm.num_groups
        R, S, NG, CPG, rows = F // G, 1, G, F // G, B * G
        y = torch.empty_like(x)
        fused_groupnorm_0[(rows,)](x, y, R, S, NG, CPG, self.group_norm.weight if self.group_norm.weight is not None else x, self.group_norm.bias if self.group_norm.weight is not None else x, self.group_norm.eps, self.negative_slope, AFFINE=self.group_norm.weight is not None, BLOCK=1024)
        x = y
        return x

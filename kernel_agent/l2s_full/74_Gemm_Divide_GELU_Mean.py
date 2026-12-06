import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_mean_0(x_ptr, y_ptr, R, S, NG, CPG, divisor, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * R
    g = row % NG
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = v / divisor
        v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
        acc += tl.where(m, v, 0.0)
    tot = tl.sum(acc, axis=0)
    mean = tot / R
    v = mean
    tl.store(y_ptr + row, v)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        B, F = x.shape
        R, S, NG, CPG, rows = F, 1, 1, F, B
        y = torch.empty((B, 1), device=x.device, dtype=x.dtype)
        fused_mean_0[(rows,)](x, y, R, S, NG, CPG, self.divisor, AFFINE=False, BLOCK=1024)
        x = y
        return x

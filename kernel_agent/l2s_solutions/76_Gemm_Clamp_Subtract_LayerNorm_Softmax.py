import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_clamp_subtract_0(x_ptr, n, C, S, clamp_min, clamp_max, subtract_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
    v = v - subtract_value
    tl.store(x_ptr + offs, v, mask=mask)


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
        n = x.numel(); C = x.shape[-1]; S = 1
        fused_clamp_subtract_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.clamp_min, self.clamp_max, self.subtract_value, BLOCK=1024)
        x = self.ln(x)
        x = torch.softmax(x, dim=1)
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_divide_clamp_0(x_ptr, n, C, S, divisor, clamp_min, clamp_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v / divisor
    v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor, clamp_min, clamp_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.divisor = divisor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[-1]; S = 1
        fused_divide_clamp_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.divisor, self.clamp_min, self.clamp_max, BLOCK=1024)
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_leakyrelu_hardtanh_0(x_ptr, n, C, S, negative_slope, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.where(v >= 0, v, v * negative_slope)
    v = tl.minimum(tl.maximum(v, -1.0), 1.0)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.negative_slope = negative_slope

    def forward(self, x):
        x = self.gemm(x)
        x = self.group_norm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[-1]; S = 1
        fused_leakyrelu_hardtanh_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.negative_slope, BLOCK=1024)
        return x

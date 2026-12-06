import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_swish_hardswish_0(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * tl.sigmoid(v)
    v = v * tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0) / 6.0
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_tanh_1(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[-1]; S = 1
        fused_swish_hardswish_0[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        x = self.group_norm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[-1]; S = 1
        fused_tanh_1[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        return x

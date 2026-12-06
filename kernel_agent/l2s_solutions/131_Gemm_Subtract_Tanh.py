import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_subtract_tanh_0(x_ptr, n, C, S, subtract_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v - subtract_value
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.subtract_value = subtract_value

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[-1]; S = 1
        fused_subtract_tanh_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.subtract_value, BLOCK=1024)
        return x

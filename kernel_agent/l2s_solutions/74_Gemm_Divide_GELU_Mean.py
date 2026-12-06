import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_divide_gelu_0(x_ptr, n, C, S, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v / divisor
    v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.divisor = divisor

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[-1]; S = 1
        fused_divide_gelu_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.divisor, BLOCK=1024)
        x = torch.mean(x, dim=1, keepdim=True)
        return x

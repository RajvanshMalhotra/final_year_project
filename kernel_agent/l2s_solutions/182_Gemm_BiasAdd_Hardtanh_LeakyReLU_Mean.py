import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_biasadd_hardtanh_leakyrelu_0(x_ptr, n, C, S, b_ptr, negative_slope, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs % C, mask=mask, other=0.0)
    v = v + b
    v = tl.minimum(tl.maximum(v, -1.0), 1.0)
    v = tl.where(v >= 0, v, v * negative_slope)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)
        self.negative_slope = negative_slope

    def forward(self, x):
        x = self.gemm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[-1]; S = 1
        b = self.bias.reshape(-1).contiguous()
        fused_biasadd_hardtanh_leakyrelu_0[(triton.cdiv(n, 1024),)](x, n, C, S, b, self.negative_slope, BLOCK=1024)
        x = torch.mean(x, dim=1, keepdim=True)
        return x

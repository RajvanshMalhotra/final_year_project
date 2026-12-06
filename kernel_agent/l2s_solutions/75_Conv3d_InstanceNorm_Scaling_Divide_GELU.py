import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_scaling_divide_gelu_0(x_ptr, n, C, S, scaling_factor, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * scaling_factor
    v = v / divisor
    v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, divisor):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.inorm = nn.InstanceNorm3d(out_channels)
        self.scaling_factor = scaling_factor
        self.divisor = divisor

    def forward(self, x):
        x = self.conv(x)
        x = self.inorm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_scaling_divide_gelu_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.scaling_factor, self.divisor, BLOCK=1024)
        return x

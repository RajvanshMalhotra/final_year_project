import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_hardswish_0(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0) / 6.0
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_gelu_scaling_1(x_ptr, n, C, S, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
    v = v * scaling_factor
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_hardswish_0[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        x = torch.logsumexp(x, dim=1, keepdim=True)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_gelu_scaling_1[(triton.cdiv(n, 1024),)](x, n, C, S, self.scaling_factor, BLOCK=1024)
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_mish_clamp_leakyrelu_0(x_ptr, n, C, S, clamp_min, clamp_max, negative_slope, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * (2.0 * tl.sigmoid(2.0 * tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))) - 1.0)
    v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
    v = tl.where(v >= 0, v, v * negative_slope)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, clamp_min, clamp_max, negative_slope):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.negative_slope = negative_slope

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_mish_clamp_leakyrelu_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.clamp_min, self.clamp_max, self.negative_slope, BLOCK=1024)
        return x

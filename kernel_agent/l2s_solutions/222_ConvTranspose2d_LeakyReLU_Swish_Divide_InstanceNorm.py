import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_leakyrelu_swish_divide_0(x_ptr, n, C, S, negative_slope, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.where(v >= 0, v, v * negative_slope)
    v = v * tl.sigmoid(v)
    v = v / divisor
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, negative_slope, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.negative_slope = negative_slope
        self.divisor = divisor
        self.inorm = nn.InstanceNorm2d(out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_leakyrelu_swish_divide_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.negative_slope, self.divisor, BLOCK=1024)
        x = self.inorm(x)
        return x

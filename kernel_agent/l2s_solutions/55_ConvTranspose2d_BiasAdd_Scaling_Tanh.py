import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_biasadd_scaling_tanh_0(x_ptr, n, C, S, b_ptr, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + (offs // S) % C, mask=mask, other=0.0)
    v = v + b
    v = v * scaling_factor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        b = self.bias.reshape(-1).contiguous()
        fused_biasadd_scaling_tanh_0[(triton.cdiv(n, 1024),)](x, n, C, S, b, self.scaling_factor, BLOCK=1024)
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_divide_tanh_biasadd_0(x_ptr, n, C, S, b_ptr, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + (offs // S) % C, mask=mask, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    v = v + b
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, divisor, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.divisor = divisor
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        b = self.bias.reshape(-1).contiguous()
        fused_divide_tanh_biasadd_0[(triton.cdiv(n, 1024),)](x, n, C, S, b, self.divisor, BLOCK=1024)
        x = torch.amax(x, dim=1, keepdim=True)
        return x

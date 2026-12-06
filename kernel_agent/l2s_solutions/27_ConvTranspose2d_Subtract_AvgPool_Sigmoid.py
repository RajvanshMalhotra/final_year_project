import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_subtract_0(x_ptr, n, C, S, subtract_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v - subtract_value
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_sigmoid_1(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.sigmoid(v)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, subtract_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.subtract_value = subtract_value

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_subtract_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.subtract_value, BLOCK=1024)
        x = torch.nn.functional.avg_pool2d(x, 2)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_sigmoid_1[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        return x

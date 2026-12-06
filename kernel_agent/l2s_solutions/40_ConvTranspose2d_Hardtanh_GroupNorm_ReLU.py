import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_hardtanh_0(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.minimum(tl.maximum(v, -1.0), 1.0)
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_relu_1(x_ptr, n, C, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.maximum(v, 0.0)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_hardtanh_0[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        x = self.group_norm(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_relu_1[(triton.cdiv(n, 1024),)](x, n, C, S, BLOCK=1024)
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_scaling_0(x_ptr, n, C, S, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = v * scaling_factor
    tl.store(x_ptr + offs, v, mask=mask)


@triton.jit
def fused_clamp_1(x_ptr, n, C, S, clamp_min, clamp_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor, clamp_min, clamp_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scaling_factor = scaling_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_scaling_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.scaling_factor, BLOCK=1024)
        x = torch.mean(x, dim=(2, 3, 4), keepdim=True)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_clamp_1[(triton.cdiv(n, 1024),)](x, n, C, S, self.clamp_min, self.clamp_max, BLOCK=1024)
        return x

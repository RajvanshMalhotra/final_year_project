import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_sigmoid_scaling_0(x_ptr, n, C, S, scaling_factor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    v = tl.sigmoid(v)
    v = v * scaling_factor
    tl.store(x_ptr + offs, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.scaling_factor = scaling_factor
        self.inorm = nn.InstanceNorm2d(out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)
        fused_sigmoid_scaling_0[(triton.cdiv(n, 1024),)](x, n, C, S, self.scaling_factor, BLOCK=1024)
        x = self.inorm(x)
        return x

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_logsumexp_0(x_ptr, y_ptr, C, S, scaling_factor, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = s < S
    base = b.to(tl.int64) * C * S
    mx = tl.full([BLOCK], float('-inf'), tl.float32)
    sm = tl.zeros([BLOCK], tl.float32)
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)
        v = v * tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0) / 6.0
        nm = tl.maximum(mx, v)
        sm = sm * tl.exp(mx - nm) + tl.exp(v - nm)
        mx = nm
    v = mx + tl.log(sm)
    ch = 0
    v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
    v = v * scaling_factor
    tl.store(y_ptr + b.to(tl.int64) * S + s, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        y = torch.empty((B, 1) + tuple(x.shape[2:]), device=x.device, dtype=x.dtype)
        fused_logsumexp_0[(B, triton.cdiv(S, 256))](x, y, C, S, self.scaling_factor, BLOCK=256)
        x = y
        return x

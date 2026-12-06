import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_instancenorm_0(x_ptr, y_ptr, R, S, NG, CPG, w_ptr, nb_ptr, eps, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * R
    g = row % NG
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
        acc += tl.where(m, v, 0.0)
    tot = tl.sum(acc, axis=0)
    mean = tot / R
    acc2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
        d = tl.where(m, v - mean, 0.0)
        acc2 += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(acc2, axis=0) / R + eps)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
        v = (v - mean) * rstd
        if AFFINE:
            v = v * tl.load(w_ptr + c, mask=m, other=1.0) + tl.load(nb_ptr + c, mask=m, other=0.0)
        tl.store(y_ptr + base + offs, v, mask=m)


@triton.jit
def fused_avgpool_1(x_ptr, y_ptr, n_out, C, H, W, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < n_out
    Ho = H // 2
    Wo = W // 2
    ow = idx % Wo
    oh = (idx // Wo) % Ho
    bc = idx // (Wo * Ho)
    c = bc % C
    base = bc.to(tl.int64) * H * W
    acc = tl.zeros([BLOCK], tl.float32)
    v = tl.load(x_ptr + base + (oh * 2 + 0) * W + ow * 2 + 0, mask=m, other=0.0)
    acc += v
    v = tl.load(x_ptr + base + (oh * 2 + 0) * W + ow * 2 + 1, mask=m, other=0.0)
    acc += v
    v = tl.load(x_ptr + base + (oh * 2 + 1) * W + ow * 2 + 0, mask=m, other=0.0)
    acc += v
    v = tl.load(x_ptr + base + (oh * 2 + 1) * W + ow * 2 + 1, mask=m, other=0.0)
    acc += v
    v = acc / 4.0
    tl.store(y_ptr + idx, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.inorm = nn.InstanceNorm2d(out_channels)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        R, NG, CPG, rows = S, C, 1, B * C
        y = torch.empty_like(x)
        fused_instancenorm_0[(rows,)](x, y, R, S, NG, CPG, self.inorm.weight if self.inorm.weight is not None else x, self.inorm.bias if self.inorm.weight is not None else x, self.inorm.eps, AFFINE=self.inorm.weight is not None, BLOCK=1024)
        x = y
        y = torch.empty((x.shape[0], x.shape[1], x.shape[2] // 2, x.shape[3] // 2), device=x.device, dtype=x.dtype)
        n_out = y.numel()
        fused_avgpool_1[(triton.cdiv(n_out, 256),)](x, y, n_out, x.shape[1], x.shape[2], x.shape[3], BLOCK=256)
        x = y
        return x

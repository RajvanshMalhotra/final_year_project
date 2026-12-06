import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_groupnorm_0(x_ptr, y_ptr, R, S, NG, CPG, w_ptr, nb_ptr, eps, clamp_min, clamp_max, AFFINE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * R
    g = row % NG
    acc = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
        acc += tl.where(m, v, 0.0)
    tot = tl.sum(acc, axis=0)
    mean = tot / R
    acc2 = tl.zeros([BLOCK], tl.float32)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
        d = tl.where(m, v - mean, 0.0)
        acc2 += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(acc2, axis=0) / R + eps)
    for start in range(0, R, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < R
        c = g * CPG + offs // S
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0)
        v = tl.minimum(tl.maximum(v, clamp_min), clamp_max)
        v = (v - mean) * rstd
        if AFFINE:
            v = v * tl.load(w_ptr + c, mask=m, other=1.0) + tl.load(nb_ptr + c, mask=m, other=0.0)
        tl.store(y_ptr + base + offs, v, mask=m)


@triton.jit
def fused_maxpool_1(x_ptr, y_ptr, n_out, C, H, W, divisor, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < n_out
    Ho = H // 2
    Wo = W // 2
    ow = idx % Wo
    oh = (idx // Wo) % Ho
    bc = idx // (Wo * Ho)
    c = bc % C
    base = bc.to(tl.int64) * H * W
    acc = tl.full([BLOCK], float('-inf'), tl.float32)
    v = tl.load(x_ptr + base + (oh * 2 + 0) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v / divisor
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + (oh * 2 + 0) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v / divisor
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + (oh * 2 + 1) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v / divisor
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + (oh * 2 + 1) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v / divisor
    acc = tl.maximum(acc, v)
    v = acc
    tl.store(y_ptr + idx, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, clamp_min, clamp_max, num_groups, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.divisor = divisor

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        B, C = x.shape[0], x.shape[1]
        S = x.numel() // (B * C)
        G = self.group_norm.num_groups
        R, NG, CPG, rows = (C // G) * S, G, C // G, B * G
        y = torch.empty_like(x)
        fused_groupnorm_0[(rows,)](x, y, R, S, NG, CPG, self.group_norm.weight if self.group_norm.weight is not None else x, self.group_norm.bias if self.group_norm.weight is not None else x, self.group_norm.eps, self.clamp_min, self.clamp_max, AFFINE=self.group_norm.weight is not None, BLOCK=1024)
        x = y
        y = torch.empty((x.shape[0], x.shape[1], x.shape[2] // 2, x.shape[3] // 2), device=x.device, dtype=x.dtype)
        n_out = y.numel()
        fused_maxpool_1[(triton.cdiv(n_out, 256),)](x, y, n_out, x.shape[1], x.shape[2], x.shape[3], self.divisor, BLOCK=256)
        x = y
        return x

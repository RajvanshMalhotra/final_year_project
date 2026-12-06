import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_maxpool_0(x_ptr, y_ptr, n_out, C, D, H, W, divisor, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < n_out
    Do = D // 2
    Ho = H // 2
    Wo = W // 2
    ow = idx % Wo
    oh = (idx // Wo) % Ho
    od = (idx // (Wo * Ho)) % Do
    bc = idx // (Wo * Ho * Do)
    c = bc % C
    base = bc.to(tl.int64) * D * H * W
    acc = tl.full([BLOCK], float('-inf'), tl.float32)
    v = tl.load(x_ptr + base + ((od * 2 + 0) * H + oh * 2 + 0) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + ((od * 2 + 0) * H + oh * 2 + 0) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + ((od * 2 + 0) * H + oh * 2 + 1) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + ((od * 2 + 0) * H + oh * 2 + 1) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + ((od * 2 + 1) * H + oh * 2 + 0) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + ((od * 2 + 1) * H + oh * 2 + 0) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + ((od * 2 + 1) * H + oh * 2 + 1) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    acc = tl.maximum(acc, v)
    v = tl.load(x_ptr + base + ((od * 2 + 1) * H + oh * 2 + 1) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v / divisor
    v = 2.0 * tl.sigmoid(2.0 * v) - 1.0
    acc = tl.maximum(acc, v)
    v = acc
    v = v * (2.0 * tl.sigmoid(2.0 * tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))) - 1.0)
    tl.store(y_ptr + idx, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        y = torch.empty((x.shape[0], x.shape[1], x.shape[2] // 2, x.shape[3] // 2, x.shape[4] // 2), device=x.device, dtype=x.dtype)
        n_out = y.numel()
        fused_maxpool_0[(triton.cdiv(n_out, 256),)](x, y, n_out, x.shape[1], x.shape[2], x.shape[3], x.shape[4], self.divisor, BLOCK=256)
        x = y
        return x

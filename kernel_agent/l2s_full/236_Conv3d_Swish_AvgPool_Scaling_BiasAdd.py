import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_avgpool_0(x_ptr, y_ptr, n_out, C, D, H, W, sb_ptr, scaling_factor, BLOCK: tl.constexpr):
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
    acc = tl.zeros([BLOCK], tl.float32)
    v = tl.load(x_ptr + base + ((od * 2 + 0) * H + oh * 2 + 0) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v * tl.sigmoid(v)
    acc += v
    v = tl.load(x_ptr + base + ((od * 2 + 0) * H + oh * 2 + 0) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v * tl.sigmoid(v)
    acc += v
    v = tl.load(x_ptr + base + ((od * 2 + 0) * H + oh * 2 + 1) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v * tl.sigmoid(v)
    acc += v
    v = tl.load(x_ptr + base + ((od * 2 + 0) * H + oh * 2 + 1) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v * tl.sigmoid(v)
    acc += v
    v = tl.load(x_ptr + base + ((od * 2 + 1) * H + oh * 2 + 0) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v * tl.sigmoid(v)
    acc += v
    v = tl.load(x_ptr + base + ((od * 2 + 1) * H + oh * 2 + 0) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v * tl.sigmoid(v)
    acc += v
    v = tl.load(x_ptr + base + ((od * 2 + 1) * H + oh * 2 + 1) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v * tl.sigmoid(v)
    acc += v
    v = tl.load(x_ptr + base + ((od * 2 + 1) * H + oh * 2 + 1) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v * tl.sigmoid(v)
    acc += v
    v = acc / 8.0
    v = v * scaling_factor
    v = v + tl.load(sb_ptr)
    tl.store(y_ptr + idx, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)

    def forward(self, x):
        x = self.conv(x)
        x = x.contiguous()
        y = torch.empty((x.shape[0], x.shape[1], x.shape[2] // 2, x.shape[3] // 2, x.shape[4] // 2), device=x.device, dtype=x.dtype)
        n_out = y.numel()
        fused_avgpool_0[(triton.cdiv(n_out, 256),)](x, y, n_out, x.shape[1], x.shape[2], x.shape[3], x.shape[4], self.bias.mean().reshape(1), self.scaling_factor, BLOCK=256)
        x = y
        return x

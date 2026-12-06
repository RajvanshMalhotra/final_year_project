import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def fused_avgpool_0(x_ptr, y_ptr, n_out, C, H, W, subtract_value, BLOCK: tl.constexpr):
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
    v = v - subtract_value
    acc += v
    v = tl.load(x_ptr + base + (oh * 2 + 0) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v - subtract_value
    acc += v
    v = tl.load(x_ptr + base + (oh * 2 + 1) * W + ow * 2 + 0, mask=m, other=0.0)
    v = v - subtract_value
    acc += v
    v = tl.load(x_ptr + base + (oh * 2 + 1) * W + ow * 2 + 1, mask=m, other=0.0)
    v = v - subtract_value
    acc += v
    v = acc / 4.0
    v = tl.sigmoid(v)
    tl.store(y_ptr + idx, v, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, subtract_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.subtract_value = subtract_value

    def forward(self, x):
        x = self.conv_transpose(x)
        x = x.contiguous()
        y = torch.empty((x.shape[0], x.shape[1], x.shape[2] // 2, x.shape[3] // 2), device=x.device, dtype=x.dtype)
        n_out = y.numel()
        fused_avgpool_0[(triton.cdiv(n_out, 256),)](x, y, n_out, x.shape[1], x.shape[2], x.shape[3], self.subtract_value, BLOCK=256)
        x = y
        return x

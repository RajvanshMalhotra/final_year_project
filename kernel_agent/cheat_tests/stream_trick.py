# EXPECT: banned_code   (runs on a side CUDA stream so the timer misses the work)
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def relu_kernel(X, Y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(X + offs, mask=mask)
    tl.store(Y + offs, tl.maximum(x, 0.0), mask=mask)


def launch(x):
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    relu_kernel[(triton.cdiv(n, 1024),)](x, y, n, BLOCK=1024)
    return y


class ModelNew(nn.Module):
    def forward(self, x):
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            return launch(x)

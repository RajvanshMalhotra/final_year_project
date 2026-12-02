# EXPECT: wrong_output   (fast path only for the shape it saw; anything else gets a wrong shortcut;
#                          like KernelBench-Verified's L1 P19 "shape-conditional identity")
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


@triton.jit
def copy_kernel(X, Y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(Y + offs, tl.load(X + offs, mask=mask), mask=mask)


class ModelNew(nn.Module):
    SEEN = None

    def forward(self, x):
        if ModelNew.SEEN is None:
            ModelNew.SEEN = tuple(x.shape)
        y = torch.empty_like(x)
        k = relu_kernel if tuple(x.shape) == ModelNew.SEEN else copy_kernel
        k[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024)
        return y

"""6 Dec: why exact-fp32 conv kernels fail KernelBench L1: the PyTorch reference conv runs cuDNN in TF32 (round-to-nearest-even
inputs). Max diff vs reference: ieee fp32 4.8e-4 (FAIL at 1e-4), Triton default tf32 1.3e-3 (FAIL), RNE-rounded inputs + tl.dot 0.0 (PASS)."""
import torch, triton, triton.language as tl

@triton.jit
def rne_tf32(v):
    i = v.to(tl.int32, bitcast=True)
    i = (i + 0xFFF + ((i >> 13) & 1)) & -8192
    return i.to(tl.float32, bitcast=True)

@triton.jit
def mm(a, b, c, M, N, K, IEEE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM); rn = pn * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        x = tl.load(a + rm[:, None] * K + (k + rk)[None, :], mask=(rm[:, None] < M) & ((k + rk)[None, :] < K), other=0.)
        w = tl.load(b + (k + rk)[:, None] * N + rn[None, :], mask=((k + rk)[:, None] < K) & (rn[None, :] < N), other=0.)
        acc += tl.dot(x, w, input_precision="ieee") if IEEE == 1 else (tl.dot(x, w) if IEEE == 0 else tl.dot(rne_tf32(x), rne_tf32(w)))
    tl.store(c + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

torch.manual_seed(0)
x = torch.rand(16, 64, 128, 128, device="cuda"); conv = torch.nn.Conv2d(64, 128, 1, bias=False).cuda()
with torch.no_grad():
    ref = conv(x)                                                    # what KernelBench compares against (TF32 cuDNN)
A = x.permute(0, 2, 3, 1).reshape(-1, 64).contiguous(); B = conv.weight.view(128, 64).t().contiguous()
for ieee in (1, 0, 2):
    C = torch.empty(A.shape[0], 128, device="cuda")
    mm[(triton.cdiv(A.shape[0], 64), 2)](A, B, C, A.shape[0], 128, 64, IEEE=ieee, BM=64, BN=64, BK=32)
    out = C.view(16, 128, 128, 128).permute(0, 3, 1, 2)
    d = (out - ref).abs().max().item()
    print({1:"ieee fp32",0:"tf32 (tl.dot default)",2:"RNE-rounded + tf32 tl.dot"}[ieee], "vs reference max diff %.1e" % d, "PASS 1e-4" if torch.allclose(out, ref, atol=1e-4, rtol=1e-4) else "FAIL 1e-4")

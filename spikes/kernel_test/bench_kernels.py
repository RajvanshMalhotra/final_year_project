"""Quick test: is an LLM-written GPU kernel faster than the built-in ones?

The "LLM" here is Claude, writing each Triton kernel in one go (no search loop, no retries).
Every kernel must first give the same answer as plain PyTorch, then we time it.

Two ops, forward pass only, fp16:
  1. RMSNorm   (memory-bound: speed limited by reading/writing memory)  -> we report GB/s
  2. Attention (compute-bound: speed limited by math)                    -> we report TFLOP/s

Contestants:
  eager          plain PyTorch, op by op
  compile        torch.compile of the plain PyTorch code
  liger          Liger Kernel's RMSNorm (hand-written Triton by LinkedIn engineers)
  sdpa           torch scaled_dot_product_attention (picks FlashAttention / mem-efficient itself)
  llm_triton     the kernel Claude wrote below

Run on an NVIDIA GPU:  pip install triton liger-kernel ; python bench_kernels.py
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.testing import do_bench

DEV = "cuda"
DT = torch.float16


# ---------------------------------------------------------------- LLM-written kernels
@triton.jit
def _rmsnorm_kernel(X, W, Y, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(Y + row * N + cols, (x * rstd * w).to(tl.float16), mask=mask)


def llm_rmsnorm(x, w, eps=1e-6):
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y = torch.empty_like(x2)
    n = x2.shape[1]
    block = triton.next_power_of_2(n)
    _rmsnorm_kernel[(x2.shape[0],)](x2, w, y, n, eps, BLOCK=block, num_warps=8 if block >= 2048 else 4)
    return y.view_as(x)


@triton.jit
def _attn_kernel(Q, K, V, O, N, qk_scale, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # One program = one block of BLOCK_M queries for one (batch, head). Online softmax (FlashAttention idea).
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    base = bh * N * D
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=offs_m[:, None] < N, other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for start in range(0, N, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        k = tl.load(K + base + offs_n[None, :] * D + offs_d[:, None], mask=offs_n[None, :] < N, other=0.0)
        qk = tl.dot(q, k) * qk_scale
        qk = tl.where(offs_n[None, :] < N, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + base + offs_n[:, None] * D + offs_d[None, :], mask=offs_n[:, None] < N, other=0.0)
        acc += tl.dot(p.to(tl.float16), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(tl.float16), mask=offs_m[:, None] < N)


def llm_attention(q, k, v):
    b, h, n, d = q.shape
    q2, k2, v2 = (t.reshape(b * h, n, d).contiguous() for t in (q, k, v))
    o = torch.empty_like(q2)
    bm, bn = 64, 64
    scale = (1.0 / math.sqrt(d)) * 1.4426950408889634  # fold log2(e) in so we can use exp2
    _attn_kernel[(triton.cdiv(n, bm), b * h)](q2, k2, v2, o, n, scale, D=d, BLOCK_M=bm, BLOCK_N=bn, num_warps=4)
    return o.view(b, h, n, d)


# ---------------------------------------------------------------- built-in contestants
def eager_rmsnorm(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def eager_attention(q, k, v):
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return torch.softmax(s.float(), dim=-1).to(q.dtype) @ v


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v)


# ---------------------------------------------------------------- harness
def check(name, fn, ref, args, atol):
    try:
        out = fn(*args)
        err = (out.float() - ref.float()).abs().max().item()
        return {"ok": err <= atol, "max_err": err}
    except Exception as e:  # a contestant that can't run on this GPU just gets skipped
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:120]}"}


def run():
    torch.manual_seed(0)
    gpu = torch.cuda.get_device_name()
    cap = torch.cuda.get_device_capability()
    print(f"GPU: {gpu}  (compute capability {cap[0]}.{cap[1]})  torch {torch.__version__}  triton {triton.__version__}")
    results = {"gpu": gpu, "capability": list(cap), "torch": torch.__version__, "rmsnorm": [], "attention": []}

    # ---- RMSNorm: tokens x hidden sizes like a 3B model (hidden 3072)
    rms = {"eager": eager_rmsnorm, "compile": torch.compile(eager_rmsnorm), "llm_triton": llm_rmsnorm}
    try:
        from liger_kernel.transformers import LigerRMSNorm
        liger_mods = {}

        def liger(x, w, eps=1e-6):
            m = liger_mods.get(x.shape[-1])
            if m is None:
                m = LigerRMSNorm(x.shape[-1], eps=eps).to(DEV, DT)
                liger_mods[x.shape[-1]] = m
            m.weight.data.copy_(w)
            return m(x)
        rms["liger"] = liger
    except ImportError:
        print("liger-kernel not installed; skipping it")

    for tokens, hidden in [(4096, 2048), (8192, 3072), (16384, 4096)]:
        x = torch.randn(tokens, hidden, device=DEV, dtype=DT)
        w = torch.randn(hidden, device=DEV, dtype=DT)
        ref = eager_rmsnorm(x, w)
        nbytes = 2 * x.numel() * x.element_size() + w.numel() * w.element_size()
        row = {"shape": [tokens, hidden]}
        for name, fn in rms.items():
            c = check(name, fn, ref, (x, w), atol=2e-2)
            if c["ok"]:
                ms = do_bench(lambda: fn(x, w))
                c.update(ms=round(ms, 4), gb_s=round(nbytes / ms / 1e6, 1))
            row[name] = c
        results["rmsnorm"].append(row)

    # ---- Attention: batch x heads x seq x head_dim
    att = {"eager": eager_attention, "compile": torch.compile(eager_attention), "sdpa": sdpa, "llm_triton": llm_attention}
    backends = {}
    for bk, label in [(torch.nn.attention.SDPBackend.FLASH_ATTENTION, "sdpa_flash"),
                      (torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION, "sdpa_mem_efficient")]:
        def forced(q, k, v, bk=bk):
            with torch.nn.attention.sdpa_kernel(bk):
                return F.scaled_dot_product_attention(q, k, v)
        backends[label] = forced
    att.update(backends)

    for b, h, n, d in [(4, 16, 1024, 64), (2, 16, 2048, 64), (1, 16, 4096, 64), (1, 16, 4096, 128)]:
        q, k, v = (torch.randn(b, h, n, d, device=DEV, dtype=DT) for _ in range(3))
        ref = eager_attention(q, k, v)
        flops = 4 * b * h * n * n * d
        row = {"shape": [b, h, n, d]}
        for name, fn in att.items():
            c = check(name, fn, ref, (q, k, v), atol=2e-2)
            if c["ok"]:
                ms = do_bench(lambda: fn(q, k, v))
                c.update(ms=round(ms, 4), tflops=round(flops / ms / 1e9, 2))
            row[name] = c
        results["attention"].append(row)

    # ---- print simple tables
    for op, unit in [("rmsnorm", "gb_s"), ("attention", "tflops")]:
        print(f"\n{op.upper()}  (higher {unit} = faster; 'FAIL' = wrong answer or can't run here)")
        names = [k for k in results[op][0] if k != "shape"]
        print(f"{'shape':<22}" + "".join(f"{n:>20}" for n in names))
        for row in results[op]:
            cells = []
            for n in names:
                c = row[n]
                cells.append(f"{c[unit]:>14} ({c['ms']:.3f}ms)"[-20:] if c.get("ok") else "FAIL".rjust(20))
            print(f"{str(row['shape']):<22}" + "".join(f"{s:>20}" for s in cells))
    print("\nerrors / skips:")
    for op in ("rmsnorm", "attention"):
        for row in results[op]:
            for n, c in row.items():
                if n != "shape" and not c.get("ok"):
                    print(f"  {op} {row['shape']} {n}: {c.get('error') or 'max_err ' + str(c.get('max_err'))}")

    with open("kernel_results.json", "w") as f:
        json.dump(results, f, indent=1)
    print("\nsaved kernel_results.json")


if __name__ == "__main__":
    run()

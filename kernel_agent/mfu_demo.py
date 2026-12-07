"""SCOOBY MFU mode, end to end (live demo, 7 Dec): a real training run -> profile -> the slow operation becomes a task ->
our kernel model writes Triton kernels -> our checker verifies them -> the fastest verified kernel is hot-swapped into
the running training -> step time before / after. Every stage prints one `EVENT {json}` line, which the demo controller
streams to the web page and records for replay.

The training model is a GPT whose MLP computes gelu(x W1 + b1) W2. PyTorch runs the bias add and the GELU as separate
memory-bound kernels after the GEMM; that pair is what the profiler surfaces and what the kernel agent fuses.
Backward of the swapped op uses PyTorch math (exact GELU derivative): only the forward runs our kernel.

  python -m kernel_agent.mfu_demo --model <kernel model dir> [--steps 30] [--k 4] [--refine 2]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).parent
TASK_DIR = HERE / "demo_tasks"


def event(kind, **kw):
    print("EVENT " + json.dumps({"event": kind, "t": round(time.time(), 3), **kw}), flush=True)


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.b1 = nn.Parameter(torch.zeros(4 * d))
        self.fc2 = nn.Linear(4 * d, d)
        self.act = None                                    # None = PyTorch (bias add + GELU); else the swapped op

    def forward(self, x):
        h = self.fc1(x)
        shp = h.shape
        h2 = h.reshape(-1, shp[-1])
        h2 = F.gelu(h2 + self.b1) if self.act is None else self.act(h2, self.b1)
        return self.fc2(h2.reshape(shp))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = MLP(d)

    def forward(self, x, mask):
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab=8192, d=1024, layers=8, heads=16, ctx=512):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)

    def forward(self, idx):
        T = idx.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), 1)
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x, mask)
        return self.head(self.ln(x))


def train_steps(model, opt, data, n, label):
    times, losses = [], []
    for i in range(n):
        x, y = data()
        torch.cuda.synchronize(); t0 = time.time()
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize(); dt = time.time() - t0
        times.append(dt); losses.append(loss.item())
        event("train_step", phase=label, step=i, step_ms=round(dt * 1e3, 2), loss=round(losses[-1], 4))
    return times, losses


def profile(model, opt, data):
    from torch.profiler import ProfilerActivity, profile as prof
    with prof(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(3):
            x, y = data()
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize()
    # names are matched as written by PyTorch / cuBLAS; "elementwise add" holds the MLP bias adds AND the residual
    # adds (the profiler cannot tell them apart), so it is reported as its own bucket, not as part of the target
    groups = {"matmul (cuBLAS)": 0.0, "GELU": 0.0, "elementwise add (bias + residual)": 0.0, "attention": 0.0,
              "layernorm": 0.0, "other": 0.0}
    for e in p.key_averages():
        t = e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
        n = e.key.lower()
        if t <= 0 or n.startswith("aten::") or n.startswith("profilerstep"):
            continue
        if any(k in n for k in ("gemm", "sgemm", "cutlass", "sm90", "sm80", "matmul")):
            groups["matmul (cuBLAS)"] += t
        elif "gelu" in n:
            groups["GELU"] += t
        elif "add" in n and "elementwise" in n:
            groups["elementwise add (bias + residual)"] += t
        elif "attention" in n or "softmax" in n or "flash" in n:
            groups["attention"] += t
        elif "layer_norm" in n or "layernorm" in n:
            groups["layernorm"] += t
        else:
            groups["other"] += t
    tot = sum(groups.values()) or 1
    return {k: round(100 * v / tot, 1) for k, v in groups.items()}


def write_task(rows, feats):
    TASK_DIR.mkdir(exist_ok=True)
    src = f'''import torch
import torch.nn as nn


class Model(nn.Module):
    """The MLP epilogue of the training model: bias add followed by exact GELU (profiled as SCOOBY's slow op)."""
    def __init__(self, features):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(features) * 0.02)

    def forward(self, x):
        return torch.nn.functional.gelu(x + self.bias)


batch_tokens = {rows}
features = {feats}


def get_inputs():
    return [torch.randn(batch_tokens, features)]


def get_init_inputs():
    return [features]
'''
    (TASK_DIR / "1_BiasGELU.py").write_text(src)
    return "L9_1"


def swap_op(kernel_file):
    """Load the verified kernel; forward = our Triton kernel, backward = exact GELU derivative in PyTorch."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("scooby_kernel", kernel_file)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    cache = {}

    def kernel_for(bias):
        k = cache.get(bias.shape[0])
        if k is None:
            k = mod.ModelNew(bias.shape[0]).cuda()
            cache[bias.shape[0]] = k
        k.bias = bias                                       # share the training parameter (no copy)
        return k

    class FusedBiasGELU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, b):
            ctx.save_for_backward(x, b)
            with torch.no_grad():
                return kernel_for(b)(x.contiguous())

        @staticmethod
        def backward(ctx, g):
            x, b = ctx.saved_tensors
            z = x + b
            dg = 0.5 * (1 + torch.erf(z / math.sqrt(2))) + z * torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
            gx = g * dg
            return gx, gx.sum(0)
    return FusedBiasGELU.apply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--refine", type=int, default=2)
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda"
    gpu = torch.cuda.get_device_name()
    model = GPT(d=a.d, layers=a.layers, heads=max(1, a.d // 64), ctx=a.ctx).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    n_params = sum(p.numel() for p in model.parameters())
    g = torch.Generator(device=dev).manual_seed(0)

    def data():
        x = torch.randint(0, 8192, (a.batch, a.ctx + 1), device=dev, generator=g)
        return x[:, :-1], x[:, 1:]
    tokens = a.batch * a.ctx
    event("start", gpu=gpu, params_m=round(n_params / 1e6, 1), tokens_per_step=tokens, kernel_model=a.model,
          note="shared department GPU: timings are relative (same run, same GPU, back to back)")

    # 1. baseline training
    event("phase", name="train", title="Training with PyTorch kernels")
    train_steps(model, opt, data, 5, "warmup")
    t_before, _ = train_steps(model, opt, data, a.steps, "before")
    # 2. profile
    event("phase", name="profile", title="Profiling one training step")
    shares = profile(model, opt, data)
    event("profile", shares=shares, target="GELU",
          note="target = the MLP's bias add + GELU; its add kernels sit inside the 'elementwise add' bucket")
    # 3. the slow op becomes a task
    rows, feats = a.batch * a.ctx, 4 * a.d
    tid = write_task(rows, feats)
    event("task", task="L9_1_BiasGELU", shape=[rows, feats], reference="gelu(x + bias)")
    # 4. kernel agent: write + verify (checker) + make faster
    event("phase", name="kernel_agent", title="Kernel agent writing and verifying Triton kernels")
    os.environ.setdefault("KA_MAX_INPUT_ELEMS", str(rows * feats))
    from kernel_agent import expit, rsi_loop
    from kernel_agent.tasks import get_task
    km, tok = rsi_loop._load(a.model)
    task = get_task(tid)
    out = HERE / "runs" / "mfu_demo"
    rows_, best = expit.search(km, tok, [task], a.k, a.refine, out, seed=0)
    del km; rsi_loop._free()
    for r in rows_:
        event("kernel_try", tag=r["tag"], correct=r["correct"], stage=r.get("stage"),
              speedup_compile=r.get("speedup_compile"), file=r.get("code_file"))
    if not best:
        event("result", ok=False, reason="no verified kernel this run")
        return
    b = best[task.name]
    code = (rsi_loop.ROOT / b["code_file"]).read_text()
    event("verified", tag=b["tag"], speedup_compile=b.get("speedup_compile"), code=code,
          checks="hidden inputs x1/x3/x0.01/negative, two shapes, train+eval mode, Triton launch count, banned-code scan")
    # 5. hot-swap into the running training
    event("phase", name="swap", title="Hot-swapping the verified kernel into training")
    op = swap_op(rsi_loop.ROOT / b["code_file"])
    with torch.no_grad():
        h = torch.randn(rows, feats, device=dev)
        ref = F.gelu(h + model.blocks[0].mlp.b1)
        got = op(h, model.blocks[0].mlp.b1)
        diff = float((ref - got).abs().max())
    event("swap_check", max_abs_diff=diff, ok=diff < 1e-4)
    if diff >= 1e-4:
        event("result", ok=False, reason=f"swapped op differs by {diff:.2e}; kept PyTorch")
        return
    for blk in model.blocks:
        blk.mlp.act = op
    t_after, _ = train_steps(model, opt, data, a.steps, "after")
    med = lambda v: sorted(v)[len(v) // 2]
    sb, sa = med(t_before), med(t_after)
    flops = 6 * n_params * tokens
    event("result", ok=True, step_ms_before=round(sb * 1e3, 2), step_ms_after=round(sa * 1e3, 2),
          speedup=round(sb / sa, 3), tokens_s_before=round(tokens / sb), tokens_s_after=round(tokens / sa),
          approx_tflops_before=round(flops / sb / 1e12, 1), approx_tflops_after=round(flops / sa / 1e12, 1),
          tflops_note="approximate: 6 x parameters x tokens per step, attention FLOPs not counted",
          kernel_speedup_vs_compile=b.get("speedup_compile"))


if __name__ == "__main__":
    main()

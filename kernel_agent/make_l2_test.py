"""L2-style TRAINING problems (level 7, 6 Dec). KernelBench L2 and L3 stay official TEST sets (user, 6 Dec: never train
on them), so the model learns fused heavy-op + epilogue kernels from new problems of the same kind and size instead.

Each problem = one heavy operator (Conv2d, Conv3d, ConvTranspose2d, ConvTranspose3d, Gemm) at KernelBench L2 sizes,
followed by a chain of 2-4 cheap ops drawn from the same vocabulary L2 uses (activations, scaling, bias add, clamps,
one normalisation, one reduction / pool). Written in KernelBench's exact file format (Model, sizes, get_inputs,
get_init_inputs), so KernelBench's own eval and timing scripts run it unchanged.

Decontamination: a problem is dropped if its op sequence (heavy op + chain) equals the op sequence of any KernelBench
L2 or L3 problem name (case-insensitive, synonyms merged: Scaling/Scale/Multiply, Swish/SiLU). Every file is then
executed on the GPU (validate) and torch.compile must run it too; problems whose eager time is outside 0.2-60 ms are
dropped (same range as L2). The seed is fixed, so the set is reproducible.

  python -m kernel_agent.make_l2_test write --n 50 --out kernel_agent/l2h_tasks
  python -m kernel_agent.make_l2_test validate --dir kernel_agent/l2h_tasks      (GPU)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re

HERE = pathlib.Path(__file__).parent

HEAVY = {   # name: (init line, forward line, sizes block, input expr, init args, dims of the output)
    "Conv2d": ("self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)", "x = self.conv(x)",
               "batch_size = 128\nin_channels = 64\nout_channels = 128\nheight = width = 128\nkernel_size = 3",
               "torch.rand(batch_size, in_channels, height, width)", ["in_channels", "out_channels", "kernel_size"], 4),
    "Conv3d": ("self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)", "x = self.conv(x)",
               "batch_size = 128\nin_channels = 3\nout_channels = 16\ndepth, height, width = 16, 32, 32\nkernel_size = 3",
               "torch.rand(batch_size, in_channels, depth, height, width)", ["in_channels", "out_channels", "kernel_size"], 5),
    "ConvTranspose2d": ("self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)",
                        "x = self.conv_transpose(x)",
                        "batch_size = 128\nin_channels = 64\nout_channels = 64\nheight = width = 64\nkernel_size = 3\nstride = 2\npadding = 1\noutput_padding = 1",
                        "torch.rand(batch_size, in_channels, height, width)",
                        ["in_channels", "out_channels", "kernel_size", "stride", "padding", "output_padding"], 4),
    "ConvTranspose3d": ("self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)",
                        "x = self.conv_transpose(x)",
                        "batch_size = 32\nin_channels = 32\nout_channels = 32\ndepth, height, width = 16, 32, 32\nkernel_size = 3\nstride = 2\npadding = 1",
                        "torch.rand(batch_size, in_channels, depth, height, width)",
                        ["in_channels", "out_channels", "kernel_size", "stride", "padding"], 5),
    "Gemm": ("self.gemm = nn.Linear(in_features, out_features)", "x = self.gemm(x)",
             "batch_size = 1024\nin_features = 8192\nout_features = 8192", "torch.rand(batch_size, in_features)",
             ["in_features", "out_features"], 2),
}
CH = {2: "out_features", 4: "out_channels", 5: "out_channels"}

# name: (kind, init lines (format {C}), forward line, extra size lines, extra init args)
OPS = {
    "ReLU": ("act", [], "x = torch.relu(x)", [], []),
    "LeakyReLU": ("act", [], "x = torch.nn.functional.leaky_relu(x, negative_slope)", ["negative_slope = 0.05"], ["negative_slope"]),
    "GELU": ("act", [], "x = torch.nn.functional.gelu(x)", [], []),
    "Sigmoid": ("act", [], "x = torch.sigmoid(x)", [], []),
    "Tanh": ("act", [], "x = torch.tanh(x)", [], []),
    "Mish": ("act", [], "x = torch.nn.functional.mish(x)", [], []),
    "Swish": ("act", [], "x = x * torch.sigmoid(x)", [], []),
    "HardSwish": ("act", [], "x = torch.nn.functional.hardswish(x)", [], []),
    "Hardtanh": ("act", [], "x = torch.nn.functional.hardtanh(x, min_val=-1.0, max_val=1.0)", [], []),
    "Clamp": ("act", [], "x = torch.clamp(x, min=clamp_min, max=clamp_max)", ["clamp_min = -0.5", "clamp_max = 0.5"], ["clamp_min", "clamp_max"]),
    "Scaling": ("act", [], "x = x * scaling_factor", ["scaling_factor = 1.5"], ["scaling_factor"]),
    "Divide": ("act", [], "x = x / divisor", ["divisor = 2.0"], ["divisor"]),
    "Subtract": ("act", [], "x = x - subtract_value", ["subtract_value = 0.5"], ["subtract_value"]),
    "BiasAdd": ("act", ["self.bias = nn.Parameter(torch.randn(bias_shape) * 0.02)"], "x = x + self.bias", ["bias_shape = BIAS"], ["bias_shape"]),
    "GroupNorm": ("norm", ["self.group_norm = nn.GroupNorm(num_groups, {C})"], "x = self.group_norm(x)", ["num_groups = 8"], ["num_groups"]),
    "BatchNorm": ("norm", ["self.bn = nn.BatchNormND({C})"], "x = self.bn(x)", [], []),
    "InstanceNorm": ("norm", ["self.inorm = nn.InstanceNormND({C})"], "x = self.inorm(x)", [], []),
    "LayerNorm": ("norm2", ["self.ln = nn.LayerNorm({C})"], "x = self.ln(x)", [], []),
    "Softmax": ("red_keep", [], "x = torch.softmax(x, dim=1)", [], []),
    "LogSumExp": ("red", [], "x = torch.logsumexp(x, dim=1, keepdim=True)", [], []),
    "Sum": ("red", [], "x = torch.sum(x, dim=1, keepdim=True)", [], []),
    "Max": ("red", [], "x = torch.amax(x, dim=1, keepdim=True)", [], []),
    "Mean": ("red", [], "x = torch.mean(x, dim=1, keepdim=True)", [], []),
    "MaxPool": ("pool", [], "x = torch.nn.functional.max_poolND(x, 2)", [], []),
    "AvgPool": ("pool", [], "x = torch.nn.functional.avg_poolND(x, 2)", [], []),
    "GlobalAvgPool": ("gpool", [], "x = torch.mean(x, dim=DIMS, keepdim=True)", [], []),
}
SYN = {"scale": "scaling", "multiply": "scaling", "silu": "swish", "conv2d": "conv2d", "matmul": "gemm", "bmm": "gemm"}


def _seq(name: str) -> tuple:
    toks = re.sub(r"^\d+_", "", name.replace(".py", "")).split("_")
    return tuple(SYN.get(t.lower(), t.lower()) for t in toks)


def _taken() -> set:
    s = set()
    for lv in (2, 3):
        for p in (HERE / f"kb_level{lv}").glob("*.py"):
            s.add(_seq(p.name))
    return s


def _chain(rng, dims):
    """2-4 ops: activations / scaling freely, at most one normalisation, at most one shape-changing op (last-ish)."""
    acts = [k for k, v in OPS.items() if v[0] == "act"]
    norms = [k for k, v in OPS.items() if v[0] == ("norm2" if dims == 2 else "norm")] + (["GroupNorm"] if dims == 2 else [])
    norms = [n for n in norms if not (dims == 2 and n in ("InstanceNorm",))]
    shapers = [k for k, v in OPS.items() if v[0] in ("red", "red_keep")] + ([k for k, v in OPS.items() if v[0] in ("pool", "gpool")] if dims > 2 else [])
    n = rng.randint(2, 4)
    out, used_norm, used_shape = [], False, False
    for i in range(n):
        r = rng.random()
        if r < 0.2 and not used_norm and not used_shape:
            out.append(rng.choice(norms)); used_norm = True
        elif r < 0.4 and not used_shape and i >= 1:
            out.append(rng.choice(shapers)); used_shape = True
        else:
            c = rng.choice(acts)
            if out and out[-1] == c:
                continue
            out.append(c)
    return out


def render(idx: int, heavy: str, chain: list[str]) -> tuple[str, str]:
    init, fwd, sizes, inp, args, dims = HEAVY[heavy]
    C = CH[dims]
    init_lines, fwd_lines, size_lines, extra = [init], [fwd], [sizes], list(args)
    nd = {4: "2d", 5: "3d", 2: "1d"}[dims]
    for op in chain:
        kind, il, fl, sl, ea = OPS[op]
        for x in il:
            init_lines.append(x.format(C=C).replace("ND", nd))
        fl = fl.replace("ND", nd).replace("DIMS", "(2, 3)" if dims == 4 else "(2, 3, 4)")
        for x in ea:                                    # scalar constants live on the module, as in KernelBench L2
            if x in ("bias_shape", "num_groups"):
                continue
            if f"self.{x} = {x}" not in init_lines:
                init_lines.append(f"self.{x} = {x}")
            fl = re.sub(rf"\b(?<!self\.){x}\b", f"self.{x}", fl)
        if op == "BiasAdd" and any(OPS[o][0] in ("red", "pool", "gpool") for o in chain[:chain.index(op)]):
            fl = "x = x + self.bias.mean()"     # bias shape no longer matches after a reduction: keep it scalar-like
        fwd_lines.append(fl)
        for x in sl:
            x = x.replace("BIAS", f"({C}, 1, 1)" if dims == 4 else f"({C}, 1, 1, 1)" if dims == 5 else f"({C},)")
            if x.split(" = ")[0] not in "\n".join(size_lines):
                size_lines.append(x)
        for x in ea:
            if x not in extra:
                extra.append(x)
    name = f"{idx}_{heavy}_" + "_".join(chain)
    sig = ", ".join(extra)
    body = "\n".join("        " + l for l in init_lines)
    fbody = "\n".join("        " + l for l in fwd_lines)
    src = f'''import torch
import torch.nn as nn


class Model(nn.Module):
    """
    {heavy} followed by {", ".join(chain)}. (SCOOBY L2-style held-out test problem, generated by make_l2_test.py)
    """
    def __init__(self, {sig}):
        super(Model, self).__init__()
{body}

    def forward(self, x):
{fbody}
        return x


{chr(10).join(size_lines)}


def get_inputs():
    return [{inp}]


def get_init_inputs():
    return [{sig}]
'''
    return name, src


def write(n: int, out: pathlib.Path, seed: int = 2026):
    rng = random.Random(seed)
    taken, seen = _taken(), set()
    out.mkdir(parents=True, exist_ok=True)
    plan = (["Conv2d"] * 13 + ["Conv3d"] * 10 + ["ConvTranspose2d"] * 9 + ["ConvTranspose3d"] * 8 + ["Gemm"] * 15)
    rng.shuffle(plan)
    made = 0
    for heavy in plan * 40:
        if made >= n:
            break
        chain = _chain(rng, HEAVY[heavy][5])
        seq = _seq(heavy + "_" + "_".join(chain))
        if len(chain) < 2 or seq in taken or seq in seen:
            continue
        seen.add(seq); made += 1
        name, src = render(made, heavy, chain)
        (out / f"{name}.py").write_text(src)
    print(json.dumps({"written": made, "dir": str(out)}))


def validate(d: pathlib.Path, compile_check: bool = True):
    """Run every problem eagerly and with torch.compile on the GPU; drop the ones that fail or are out of range."""
    import importlib.util
    import time
    import torch
    keep, drop = [], {}
    for p in sorted(d.glob("*.py"), key=lambda p: int(p.name.split("_")[0])):
        try:
            spec = importlib.util.spec_from_file_location(p.stem, p); m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            model = m.Model(*m.get_init_inputs()).cuda().eval()
            x = [t.cuda() for t in m.get_inputs()]
            with torch.no_grad():
                y = model(*x); torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(5):
                    model(*x)
                torch.cuda.synchronize(); ms = (time.time() - t0) / 5 * 1e3
                if compile_check:
                    torch.compile(model)(*x)
            if not torch.isfinite(y).all():
                raise ValueError("non-finite output")
            if not (0.2 <= ms <= 60):
                raise ValueError(f"eager {ms:.2f} ms out of range")
            keep.append((p.name, round(ms, 2)))
        except Exception as e:
            drop[p.name] = f"{type(e).__name__}: {str(e)[:100]}"
            p.rename(p.with_suffix(".dropped"))
        torch.cuda.empty_cache()
    print(json.dumps({"kept": len(keep), "dropped": drop, "eager_ms": keep}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "validate"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", default=str(HERE / "l2h_tasks"))
    ap.add_argument("--dir", default=str(HERE / "l2h_tasks"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-compile", action="store_true", help="training set: eager check only")
    a = ap.parse_args()
    write(a.n, pathlib.Path(a.out), a.seed) if a.cmd == "write" else validate(pathlib.Path(a.dir), not a.no_compile)

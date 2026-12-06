"""Reference solutions for the L2-style TRAINING problems (level 7, make_l2_test.py), 6 Dec.

Why: the 1.7B model ignores a prompt rule to keep conv/GEMM on cuDNN/cuBLAS (70 of 75 L2 tries rewrote the conv in
Triton, 1/25 correct). It has to SEE the habit. torch.compile writes exactly this structure (extern conv + one fused
Triton epilogue) but in machine form (symbolic index algebra, inductor runtime, kernels compiled from strings), so the
same structure is written here in clean, readable Triton instead:
  - the heavy operator stays the nn module call (cuDNN / cuBLAS, identical numerics to the reference)
  - every maximal run of elementwise ops (activations, scaling, clamps, bias add) becomes ONE Triton kernel, in place
  - normalisations, reductions and pools stay PyTorch calls between the fused runs
Every solution is checked by kernel_agent.checker (hidden values, two shapes, train + eval) before it is used.

  python -m kernel_agent.fuse_solutions write                 # kernel_agent/l2s_solutions/*.py + plans.jsonl
  python -m kernel_agent.fuse_solutions check                 # GPU: checker on every solution -> l2s_checked.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

from kernel_agent.make_l2_test import HEAVY, OPS

HERE = pathlib.Path(__file__).parent
SRC, OUT = HERE / "l2s_tasks", HERE / "l2s_solutions"

# elementwise op -> (Triton expression on `v`, scalar args it needs)
EW = {
    "ReLU": ("tl.maximum(v, 0.0)", []),
    "LeakyReLU": ("tl.where(v >= 0, v, v * negative_slope)", ["negative_slope"]),
    "GELU": ("0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))", []),
    "Sigmoid": ("tl.sigmoid(v)", []),
    "Tanh": ("2.0 * tl.sigmoid(2.0 * v) - 1.0", []),
    "Mish": ("v * (2.0 * tl.sigmoid(2.0 * tl.where(v > 20.0, v, tl.log(1.0 + tl.exp(v)))) - 1.0)", []),
    "Swish": ("v * tl.sigmoid(v)", []),
    "HardSwish": ("v * tl.minimum(tl.maximum(v + 3.0, 0.0), 6.0) / 6.0", []),
    "Hardtanh": ("tl.minimum(tl.maximum(v, -1.0), 1.0)", []),
    "Clamp": ("tl.minimum(tl.maximum(v, clamp_min), clamp_max)", ["clamp_min", "clamp_max"]),
    "Scaling": ("v * scaling_factor", ["scaling_factor"]),
    "Divide": ("v / divisor", ["divisor"]),
    "Subtract": ("v - subtract_value", ["subtract_value"]),
    "BiasAdd": (None, []),                               # per-channel (or scalar after a shape change), see below
}


def _parse(name: str):
    parts = name.replace(".py", "").split("_")
    return int(parts[0]), parts[1], parts[2:]


def _init_lines(src: str) -> list[str]:
    body = src.split("super(Model, self).__init__()")[1].split("def forward")[0]
    return [l.strip() for l in body.splitlines() if l.strip()]


def _fwd_lines(src: str) -> list[str]:
    body = src.split("def forward(self, x):")[1].split("return x")[0]
    return [l.strip() for l in body.splitlines() if l.strip()]


def solve(path: pathlib.Path) -> tuple[str, str]:
    src = path.read_text()
    idx, heavy, chain = _parse(path.name)
    init, fwd = _init_lines(src), _fwd_lines(src)
    sig = src.split("def __init__(self, ")[1].split(")")[0]
    dims = HEAVY[heavy][5]
    kernels, body, seg, k = [], [fwd[0]], [], 0
    shaped = False                                        # after a reduction / pool the bias is a scalar

    def flush():
        nonlocal seg, k
        if not seg:
            return
        args, lines, bias = [], [], None
        for op, line in seg:
            expr, sc = EW[op]
            if op == "BiasAdd":
                bias = "scalar" if "mean()" in line else "channel"
                expr = "v + b"
            for s in sc:
                if s not in args:
                    args.append(s)
            lines.append(f"    v = {expr}")
        kname = f"fused_{'_'.join(o.lower() for o, _ in seg)}_{k}"
        params = ["x_ptr", "n", "C", "S"] + (["b_ptr"] if bias else []) + args
        kb = [f"@triton.jit", f"def {kname}({', '.join(params)}, BLOCK: tl.constexpr):",
              "    pid = tl.program_id(0)",
              "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
              "    mask = offs < n",
              "    v = tl.load(x_ptr + offs, mask=mask, other=0.0)"]
        if bias == "channel":
            kb.append("    b = tl.load(b_ptr + (offs // S) % C, mask=mask, other=0.0)")
        elif bias == "scalar":
            kb.append("    b = tl.load(b_ptr)")
        kb += [l.replace("    v = v + b", "    v = v + b") for l in lines]
        kb.append("    tl.store(x_ptr + offs, v, mask=mask)")
        kernels.append("\n".join(kb))
        call = [f"x = x.contiguous()",
                f"n = x.numel(); C = x.shape[1]; S = n // (x.shape[0] * C)" if dims > 2 else
                f"n = x.numel(); C = x.shape[-1]; S = 1",
                ]
        if bias == "scalar":
            call.append("b = self.bias.mean().reshape(1).contiguous()")
        elif bias == "channel":
            call.append("b = self.bias.reshape(-1).contiguous()")
        cargs = ["x", "n", "C", "S"] + (["b"] if bias else []) + [f"self.{s}" for s in args]
        call.append(f"{kname}[(triton.cdiv(n, 1024),)]({', '.join(cargs)}, BLOCK=1024)")
        body.extend(call)
        seg = []; k += 1

    for op, line in zip(chain, fwd[1:]):
        if op in EW:
            if op == "BiasAdd" and dims == 2 and not shaped:
                line = line                               # (C,) bias on a (B, C) output: channel = offs % C
            seg.append((op, line))
        else:
            flush()
            body.append(line)
            if OPS[op][0] in ("red", "pool", "gpool"):
                shaped = True
    flush()
    if dims == 2:                                         # 2-D: channel = last dim, S = 1, index = offs % C
        kernels = [kk.replace("(offs // S) % C", "offs % C") for kk in kernels]
    code = ["import torch", "import torch.nn as nn", "import triton", "import triton.language as tl", "", ""]
    code += [kk + "\n\n" for kk in kernels]
    code += ["class ModelNew(nn.Module):", f"    def __init__(self, {sig}):", "        super().__init__()"]
    code += ["        " + l for l in init]
    code += ["", "    def forward(self, x):"] + ["        " + l for l in body] + ["        return x", ""]
    ew = [o for o in chain if o in EW]
    rest = [o for o in chain if o not in EW]
    plan = (f"Plan: the {heavy} is the expensive part and cuDNN/cuBLAS already run it near the hardware limit, so I "
            f"keep it as the PyTorch module call. Each following elementwise op ({', '.join(ew) or 'none'}) would read "
            f"and write the whole tensor again, so I fuse each run of them into ONE Triton kernel that works in place on "
            f"the {heavy} output (1-D grid, BLOCK 1024, masked tail"
            + (", per-channel bias index (offs // S) % C" if "BiasAdd" in ew else "") + ")."
            + (f" {', '.join(rest)} stay PyTorch calls between the fused runs." if rest else ""))
    return "\n".join(code), plan


def write():
    OUT.mkdir(exist_ok=True)
    rows = []
    for p in sorted(SRC.glob("*.py"), key=lambda p: int(p.name.split("_")[0])):
        code, plan = solve(p)
        (OUT / p.name).write_text(code)
        rows.append({"task": "L7_" + p.stem, "file": p.name, "plan": plan})
    (OUT / "plans.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(json.dumps({"written": len(rows)}))


def check():
    from kernel_agent.loop import run_checker, RUNS
    rows = [json.loads(l) for l in (OUT / "plans.jsonl").read_text().splitlines()]
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        res = run_checker(r["task"].split("_")[0] + "_" + r["task"].split("_")[1], OUT / r["file"],
                          RUNS / "baseline_cache_l2s.json", timing=False)
        print(r["file"], res.get("stage"), flush=True)
        return {**r, "correct": bool(res.get("correct")), "stage": res.get("stage"),
                "feedback": (res.get("feedback") or "")[:300]}
    with ThreadPoolExecutor(6) as ex:                    # correctness only (no timing): parallel is safe
        out = list(ex.map(one, rows))
    (OUT / "l2s_checked.jsonl").write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(json.dumps({"correct": sum(x["correct"] for x in out), "of": len(out)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "check"])
    {"write": write, "check": check}[ap.parse_args().cmd]()

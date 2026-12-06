"""Second round of the compiler-strategy idea (6 Dec): fuse the norms, reductions and pools too, as torch.compile does.

fuse_solutions.py taught the model to keep conv/GEMM on cuDNN/cuBLAS and fuse runs of elementwise ops (L2 1/25 ->
16/25 official), but left GroupNorm / InstanceNorm / LayerNorm / softmax / reductions / pools as separate PyTorch
calls, so its kernels run at a median 0.64x torch.compile. Here every such op becomes ONE Triton kernel that also
absorbs the elementwise ops just before it (prologue, applied as values are loaded) and just after it (epilogue,
applied before the store), so the activation tensor is read once per norm / reduction instead of once per op:
  row      contiguous rows: GroupNorm (row = one group of one sample), InstanceNorm (one channel), LayerNorm and every
           dim-1 reduction / softmax on a 2-D GEMM output (one sample), global average pool (one channel)
           norms: pass 1 mean, pass 2 variance (two-pass, fp32), pass 3 normalise + affine + epilogue
  chan     dim-1 reductions / softmax on 4-D / 5-D outputs: one program per (sample, block of spatial positions),
           looping over channels (online max + rescaled sum for logsumexp / softmax)
  pool     2x2 (2-D) or 2x2x2 (3-D) max / average pool, stride 2, floor
BatchNorm stays the PyTorch call (train mode updates running statistics). Every solution is checked by
kernel_agent.checker before it is used; only checked ones become training data.

  python -m kernel_agent.fuse_full write      # kernel_agent/l2s_full/*.py + plans.jsonl
  python -m kernel_agent.fuse_full check      # GPU: checker -> l2s_full/checked.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib

from kernel_agent.fuse_solutions import EW, _fwd_lines, _init_lines, _parse
from kernel_agent.make_l2_test import HEAVY, OPS

HERE = pathlib.Path(__file__).parent
SRC, OUT = HERE / "l2s_tasks", HERE / "l2s_full"
RED = {"Sum", "Mean", "Max", "LogSumExp", "Softmax"}
ROWNORM = {"GroupNorm", "InstanceNorm", "LayerNorm"}
MODNAME = {"GroupNorm": "self.group_norm", "InstanceNorm": "self.inorm", "LayerNorm": "self.ln", "BatchNorm": "self.bn"}


def _ew(ops, cvar):
    """Elementwise ops on `v` as Triton lines; BiasAdd reads pb (per channel, index cvar) or sb (scalar)."""
    lines, scal = [], []
    for op, scalar_bias in ops:
        if op == "BiasAdd":
            lines.append(f"v = v + tl.load(sb_ptr)" if scalar_bias else f"v = v + tl.load(pb_ptr + {cvar})")
            continue
        expr, sc = EW[op]
        lines.append(f"v = {expr}")
        scal += [s for s in sc if s not in scal]
    return lines, scal


def _has_bias(ops):
    return any(o == "BiasAdd" and not s for o, s in ops), any(o == "BiasAdd" and s for o, s in ops)


def _sig(pro, epi):
    pc, ps = _has_bias(pro); ec, es = _has_bias(epi)
    ptrs = (["pb_ptr"] if pc or ec else []) + (["sb_ptr"] if ps or es else [])
    scal = []
    for ops in (pro, epi):
        for o, _ in ops:
            if o != "BiasAdd":
                scal += [s for s in EW[o][1] if s not in scal]
    return ptrs, scal


def _indent(lines, n):
    return [" " * n + l for l in lines]


def kernel_row(name, op, pro, epi):
    """One program per contiguous row of length R; channel of element i = (row % NG) * CPG + i // S."""
    ptrs, scal = _sig(pro, epi)
    pl, _ = _ew(pro, "c")
    el, _ = _ew(epi, "c" if op in ROWNORM or op == "Softmax" else "row")
    params = ["x_ptr", "y_ptr", "R", "S", "NG", "CPG"] + (["w_ptr", "nb_ptr", "eps"] if op in ROWNORM else []) + ptrs + scal
    L = [f"@triton.jit", f"def {name}({', '.join(params)}, AFFINE: tl.constexpr, BLOCK: tl.constexpr):",
         "    row = tl.program_id(0)", "    base = row.to(tl.int64) * R", "    g = row % NG"]
    load = ["offs = start + tl.arange(0, BLOCK)", "m = offs < R", "c = g * CPG + offs // S",
            "v = tl.load(x_ptr + base + offs, mask=m, other=0.0)"] + pl
    if op in ROWNORM or op in ("Mean", "Sum"):
        L += ["    acc = tl.zeros([BLOCK], tl.float32)", "    for start in range(0, R, BLOCK):"]
        L += _indent(load + ["acc += tl.where(m, v, 0.0)"], 8)
        L += ["    tot = tl.sum(acc, axis=0)", "    mean = tot / R"]
    if op in ROWNORM:
        L += ["    acc2 = tl.zeros([BLOCK], tl.float32)", "    for start in range(0, R, BLOCK):"]
        L += _indent(load + ["d = tl.where(m, v - mean, 0.0)", "acc2 += d * d"], 8)
        L += ["    rstd = 1.0 / tl.sqrt(tl.sum(acc2, axis=0) / R + eps)", "    for start in range(0, R, BLOCK):"]
        L += _indent(load + ["v = (v - mean) * rstd",
                             "if AFFINE:", "    v = v * tl.load(w_ptr + c, mask=m, other=1.0) + tl.load(nb_ptr + c, mask=m, other=0.0)"]
                     + el + ["tl.store(y_ptr + base + offs, v, mask=m)"], 8)
        return "\n".join(L)
    if op in ("Max", "LogSumExp", "Softmax"):
        L += ["    mx = tl.full([BLOCK], float('-inf'), tl.float32)", "    sm = tl.zeros([BLOCK], tl.float32)",
              "    for start in range(0, R, BLOCK):"]
        upd = ["v = tl.where(m, v, float('-inf'))"] + (
            ["mx = tl.maximum(mx, v)"] if op == "Max" else
            ["nm = tl.maximum(mx, v)",                 # lanes that only saw masked values stay at -inf: no NaN
             "sm = tl.where(nm == float('-inf'), 0.0, sm * tl.exp(mx - nm) + tl.where(m, tl.exp(v - nm), 0.0))",
             "mx = nm"])
        L += _indent(load + upd, 8)
        if op == "Max":
            L += ["    v = tl.max(mx, axis=0)"]
        else:
            L += ["    M = tl.max(mx, axis=0)", "    T = tl.sum(tl.where(mx == float('-inf'), 0.0, sm * tl.exp(mx - M)), axis=0)"]
            if op == "LogSumExp":
                L += ["    v = M + tl.log(T)"]
            else:
                L += ["    for start in range(0, R, BLOCK):"]
                L += _indent(load + ["v = tl.exp(v - M) / T"] + el + ["tl.store(y_ptr + base + offs, v, mask=m)"], 8)
                return "\n".join(L)
    else:
        L += ["    v = mean" if op in ("Mean",) else "    v = tot"] if op in ("Mean", "Sum") else []
    L += _indent(el, 4) + ["    tl.store(y_ptr + row, v)"]
    return "\n".join(L)


def kernel_chan(name, op, pro, epi):
    """Dim-1 reduction / softmax on (B, C, S) contiguous: program (b, block of S), loop over the C channels."""
    ptrs, scal = _sig(pro, epi)
    pl, _ = _ew(pro, "ch")
    el, _ = _ew(epi, "ch")
    params = ["x_ptr", "y_ptr", "C", "S"] + ptrs + scal
    L = [f"@triton.jit", f"def {name}({', '.join(params)}, BLOCK: tl.constexpr):",
         "    b = tl.program_id(0)", "    s = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)", "    m = s < S",
         "    base = b.to(tl.int64) * C * S"]
    load = ["v = tl.load(x_ptr + base + ch * S + s, mask=m, other=0.0)"] + pl
    if op in ("Sum", "Mean"):
        L += ["    acc = tl.zeros([BLOCK], tl.float32)", "    for ch in range(0, C):"] + _indent(load + ["acc += v"], 8)
        L += ["    v = acc" + (" / C" if op == "Mean" else "")]
    elif op == "Max":
        L += ["    acc = tl.full([BLOCK], float('-inf'), tl.float32)", "    for ch in range(0, C):"]
        L += _indent(load + ["acc = tl.maximum(acc, v)"], 8) + ["    v = acc"]
    else:
        L += ["    mx = tl.full([BLOCK], float('-inf'), tl.float32)", "    sm = tl.zeros([BLOCK], tl.float32)",
              "    for ch in range(0, C):"]
        L += _indent(load + ["nm = tl.maximum(mx, v)", "sm = sm * tl.exp(mx - nm) + tl.exp(v - nm)", "mx = nm"], 8)
        if op == "LogSumExp":
            L += ["    v = mx + tl.log(sm)"]
        else:
            L += ["    for ch in range(0, C):"]
            L += _indent(load + ["v = tl.exp(v - mx) / sm"] + el + ["tl.store(y_ptr + base + ch * S + s, v, mask=m)"], 8)
            return "\n".join(L)
    L += ["    ch = 0"] + _indent(el, 4) + ["    tl.store(y_ptr + b.to(tl.int64) * S + s, v, mask=m)"]
    return "\n".join(L)


def kernel_pool(name, op, pro, epi, dims):
    ptrs, scal = _sig(pro, epi)
    pl, _ = _ew(pro, "c")
    el, _ = _ew(epi, "c")
    sp = ["H", "W"] if dims == 4 else ["D", "H", "W"]
    params = ["x_ptr", "y_ptr", "n_out", "C"] + sp + ptrs + scal
    L = [f"@triton.jit", f"def {name}({', '.join(params)}, BLOCK: tl.constexpr):",
         "    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)", "    m = idx < n_out"]
    outs = [f"{d}o = {d} // 2" for d in sp]
    L += _indent(outs, 4)
    if dims == 4:
        L += ["    ow = idx % Wo", "    oh = (idx // Wo) % Ho", "    bc = idx // (Wo * Ho)", "    c = bc % C",
              "    base = bc.to(tl.int64) * H * W"]
        taps = [(f"(oh * 2 + {i}) * W + ow * 2 + {j}") for i in (0, 1) for j in (0, 1)]
    else:
        L += ["    ow = idx % Wo", "    oh = (idx // Wo) % Ho", "    od = (idx // (Wo * Ho)) % Do", "    bc = idx // (Wo * Ho * Do)",
              "    c = bc % C", "    base = bc.to(tl.int64) * D * H * W"]
        taps = [(f"((od * 2 + {k}) * H + oh * 2 + {i}) * W + ow * 2 + {j}") for k in (0, 1) for i in (0, 1) for j in (0, 1)]
    L += ["    acc = tl.full([BLOCK], float('-inf'), tl.float32)" if op == "MaxPool" else "    acc = tl.zeros([BLOCK], tl.float32)"]
    for t in taps:
        L += [f"    v = tl.load(x_ptr + base + {t}, mask=m, other=0.0)"] + _indent(pl, 4)
        L += ["    acc = tl.maximum(acc, v)" if op == "MaxPool" else "    acc += v"]
    L += ["    v = acc" + ("" if op == "MaxPool" else f" / {len(taps)}.0")] + _indent(el, 4)
    L += ["    tl.store(y_ptr + idx, v, mask=m)"]
    return "\n".join(L)


def solve(path: pathlib.Path):
    src = path.read_text()
    idx, heavy, chain = _parse(path.name)
    init, fwd = _init_lines(src), _fwd_lines(src)
    sig = src.split("def __init__(self, ")[1].split(")")[0]
    dims = HEAVY[heavy][5]
    steps = list(zip(chain, fwd[1:]))
    # group: every non-elementwise op takes the elementwise run before it (prologue) and after it (epilogue)
    groups, pending = [], []
    for op, line in steps:
        if op in EW:
            pending.append((op, "mean()" in line))
        else:
            groups.append({"op": op, "line": line, "pro": pending, "epi": []}); pending = []
    if groups:
        groups[-1]["epi"] = pending                    # runs between two ops were taken as the next op's prologue
    else:
        return None                                    # nothing but elementwise ops: covered by fuse_solutions.py
    kernels, body = [], [fwd[0], "x = x.contiguous()"]
    for k, gr in enumerate(groups):
        op, pro, epi = gr["op"], gr["pro"], gr["epi"]
        name = f"fused_{op.lower()}_{k}"
        ptrs, scal = _sig(pro, epi)
        pc, ps = _has_bias(pro); ec, es = _has_bias(epi)
        bias_args = (["self.bias.reshape(-1)"] if pc or ec else []) + (["self.bias.mean().reshape(1)"] if ps or es else [])
        sargs = [f"self.{s}" for s in scal]
        if op == "BatchNorm" or (dims > 2 and op == "LayerNorm"):
            if pro:                                    # keep the PyTorch op; elementwise neighbours as one kernel each
                kernels.append(_ew_kernel(f"fused_pre_{k}", pro, dims)); body += _ew_call(f"fused_pre_{k}", pro, dims)
            body.append(gr["line"]); body.append("x = x.contiguous()")
            if epi:
                kernels.append(_ew_kernel(f"fused_post_{k}", epi, dims)); body += _ew_call(f"fused_post_{k}", epi, dims)
            continue
        if op in ("MaxPool", "AvgPool"):
            kernels.append(kernel_pool(name, op, pro, epi, dims))
            sp = "x.shape[2], x.shape[3]" if dims == 4 else "x.shape[2], x.shape[3], x.shape[4]"
            osh = "(x.shape[0], x.shape[1], x.shape[2] // 2, x.shape[3] // 2)" if dims == 4 else \
                  "(x.shape[0], x.shape[1], x.shape[2] // 2, x.shape[3] // 2, x.shape[4] // 2)"
            body += [f"y = torch.empty({osh}, device=x.device, dtype=x.dtype)", "n_out = y.numel()",
                     f"{name}[(triton.cdiv(n_out, 256),)](x, y, n_out, x.shape[1], {sp}, {', '.join(bias_args + sargs + ['BLOCK=256'])})",
                     "x = y"]
            continue
        rowwise = op in ROWNORM or op == "GlobalAvgPool" or dims == 2
        if rowwise:
            kop = "Mean" if op == "GlobalAvgPool" else op
            kernels.append(kernel_row(name, kop, pro, epi))
            if dims == 2:
                setup = ["B, F = x.shape"]
                if op == "GroupNorm":
                    setup += ["G = self.group_norm.num_groups", "R, S, NG, CPG, rows = F // G, 1, G, F // G, B * G"]
                else:
                    setup += ["R, S, NG, CPG, rows = F, 1, 1, F, B"]
            else:
                setup = ["B, C = x.shape[0], x.shape[1]", "S = x.numel() // (B * C)"]
                if op == "GroupNorm":
                    setup += ["G = self.group_norm.num_groups", "R, NG, CPG, rows = (C // G) * S, G, C // G, B * G"]
                else:
                    setup += ["R, NG, CPG, rows = S, C, 1, B * C"]
            if op in ROWNORM or op == "Softmax":
                setup += ["y = torch.empty_like(x)"]
            elif dims == 2:
                setup += ["y = torch.empty((B, 1), device=x.device, dtype=x.dtype)"]
            else:
                setup += ["y = torch.empty(x.shape[:2] + (1,) * (x.dim() - 2), device=x.device, dtype=x.dtype)"]
            norm_args = []
            if op in ROWNORM:
                mod = MODNAME[op]
                aff = f"{mod}.weight is not None"
                norm_args = [f"{mod}.weight if {aff} else x", f"{mod}.bias if {aff} else x", f"{mod}.eps"]
                tail = [f"AFFINE={aff}"]
            else:
                tail = ["AFFINE=False"]
            body += setup + [f"{name}[(rows,)](x, y, R, S, NG, CPG, {', '.join(norm_args + bias_args + sargs + tail + ['BLOCK=1024'])})",
                             "x = y"]
            continue
        # dim-1 reductions / softmax on 4-D / 5-D outputs
        kernels.append(kernel_chan(name, op, pro, epi))
        body += ["B, C = x.shape[0], x.shape[1]", "S = x.numel() // (B * C)",
                 "y = torch.empty_like(x)" if op == "Softmax" else
                 "y = torch.empty((B, 1) + tuple(x.shape[2:]), device=x.device, dtype=x.dtype)",
                 f"{name}[(B, triton.cdiv(S, 256))](x, y, C, S, {', '.join(bias_args + sargs + ['BLOCK=256'])})", "x = y"]
    code = ["import torch", "import torch.nn as nn", "import triton", "import triton.language as tl", "", ""]
    code += [kk + "\n\n" for kk in kernels]
    code += ["class ModelNew(nn.Module):", f"    def __init__(self, {sig}):", "        super().__init__()"]
    code += ["        " + l for l in init]
    code += ["", "    def forward(self, x):"] + ["        " + l for l in body] + ["        return x", ""]
    fused = [g["op"] for g in groups if g["op"] != "BatchNorm"]
    plan = (f"Plan: the {heavy} stays the PyTorch module call (cuDNN/cuBLAS, near the hardware limit). Everything after "
            f"it is fused so the activation is read once per reduction instead of once per op: "
            + "; ".join(f"{g['op']} as one Triton kernel"
                        + (f" with {', '.join(o for o, _ in g['pro'])} applied while loading" if g["pro"] else "")
                        + (f" and {', '.join(o for o, _ in g['epi'])} applied before the store" if g["epi"] else "")
                        for g in groups if g["op"] in fused)
            + ". Norms use fp32 two-pass mean / variance per row; softmax / logsumexp use an online max with a "
              "rescaled running sum." + (" BatchNorm stays the PyTorch call (it updates running statistics in "
                                         "training mode)." if "BatchNorm" in [g["op"] for g in groups] else ""))
    return "\n".join(code), plan


def _ew_kernel(name, ops, dims):
    lines, scal = _ew(ops, "c")
    ptrs, _ = _sig(ops, [])
    params = ["x_ptr", "n", "C", "S"] + ptrs + scal
    L = [f"@triton.jit", f"def {name}({', '.join(params)}, BLOCK: tl.constexpr):",
         "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)", "    m = offs < n",
         "    c = (offs // S) % C" if dims > 2 else "    c = offs % C",
         "    v = tl.load(x_ptr + offs, mask=m, other=0.0)"] + _indent(lines, 4) + ["    tl.store(x_ptr + offs, v, mask=m)"]
    return "\n".join(L)


def _ew_call(name, ops, dims):
    pc, ps = _has_bias(ops)
    _, scal = _sig(ops, [])
    args = (["self.bias.reshape(-1)"] if pc else []) + (["self.bias.mean().reshape(1)"] if ps else []) + [f"self.{s}" for s in scal]
    cs = "x.shape[1], x.numel() // (x.shape[0] * x.shape[1])" if dims > 2 else "x.shape[-1], 1"
    return ["x = x.contiguous()", f"{name}[(triton.cdiv(x.numel(), 1024),)](x, x.numel(), {cs}, {', '.join(args + ['BLOCK=1024'])})"]


def write():
    OUT.mkdir(exist_ok=True)
    rows = []
    for p in sorted(SRC.glob("*.py"), key=lambda p: int(p.name.split("_")[0])):
        r = solve(p)
        if r is None:
            continue
        code, plan = r
        (OUT / p.name).write_text(code)
        rows.append({"task": "L7_" + p.stem, "file": p.name, "plan": plan})
    (OUT / "plans.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(json.dumps({"written": len(rows)}))


def check():
    from concurrent.futures import ThreadPoolExecutor
    from kernel_agent.loop import RUNS, run_checker
    rows = [json.loads(l) for l in (OUT / "plans.jsonl").read_text().splitlines()]

    def one(r):
        tid = "_".join(r["task"].split("_")[:2])
        res = run_checker(tid, OUT / r["file"], RUNS / "baseline_cache_l2s.json", timing=True)
        print(r["file"], res.get("stage"), res.get("speedup_compile"), flush=True)
        return {**r, "correct": bool(res.get("correct")), "stage": res.get("stage"),
                "speedup_eager": res.get("speedup_eager"), "speedup_compile": res.get("speedup_compile"),
                "feedback": (res.get("feedback") or "")[:300]}
    with ThreadPoolExecutor(4) as ex:
        out = list(ex.map(one, rows))
    (OUT / "checked.jsonl").write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(json.dumps({"correct": sum(x["correct"] for x in out), "of": len(out)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "check"])
    {"write": write, "check": check}[ap.parse_args().cmd]()

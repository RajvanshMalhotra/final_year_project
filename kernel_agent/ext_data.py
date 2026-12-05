"""Outside Triton training data, re-verified with OUR checker and decontaminated against level 1 by OUR rule.

Why (5 Dec): the strongest open small model (cgpadwick2020/qwen3-1.7b-triton-grpo-run10, 69.1% one-try on our
20 tasks with our checker) was trained on ~20k verified KernelBook kernels that are not published. Public data
of the same kind is used instead, without trusting anyone's labels:
  gft     g-factor-technologies/GFT-Triton-Kernels-SFT-H100-Verified (2,034 rows, KernelBench chat format)
  (siro1 Kimi-K2 on KernelBook, 20,625 rows, needs a format conversion: next step, not here yet)

Pipeline:
  1. parse: the reference `Model` module (from the user turn) and the `ModelNew` answer (assistant turn)
  2. decontaminate (stricter than the source's text-similarity filter): the set of operations of the reference
     (torch / F / tensor-method calls, nn layers, `@`, arithmetic; shape plumbing ignored) is compared with each
     of the 100 level-1 task files; a row whose operations are a SUBSET of one level-1 task's operations is
     dropped (e.g. a module that only does GELU-tanh = KernelBench GELU / MinGPTNewGelu). Every drop is counted.
  3. sizes: integer literals >= 64 inside get_inputs become module constants (equal values share one constant),
     so our checker can build its second input shape (otherwise that hidden test would be skipped)
  4. write the reference as a level-5 task (kernel_agent/ext_tasks/<n>_<name>.py) and the answer as a candidate
  5. verify with the strict checker, correctness only, in parallel (timing is a separate, sequential pass)

  python -m kernel_agent.ext_data prepare --src gft --file /workspace/extdata/gft_train.jsonl
  python -m kernel_agent.ext_data verify --workers 16
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from kernel_agent.loop import ROOT, RUNS, run_checker
from kernel_agent.tasks import TASK_DIRS

EXT = TASK_DIRS[5]
CODE = RUNS / "ext_code"
ROWS = RUNS / "ext_rows.jsonl"          # one row per prepared example (decontam decision included)
VERIFIED = RUNS / "ext_verified.jsonl"
TRIVIAL = {"view", "reshape", "contiguous", "permute", "transpose", "unsqueeze", "squeeze", "size", "flatten",
           "expand", "expandas", "to", "float", "cuda", "clone", "super", "init", "randn", "rand", "zeros", "ones",
           "empty", "tensor", "parameter", "module", "registerbuffer", "item", "dim", "t", "numel", "type", "len",
           "range", "int", "list", "tuple", "isinstance", "getattr", "setattr", "print", "device", "dtype", "detach",
           "zeroslike", "oneslike", "emptylike", "fulllike", "arange", "full", "modulelist", "sequential", "dict"}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def ops_of(src: str) -> set[str]:
    """Operations performed by class Model (calls, layers, operators); shape plumbing ignored."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return {"<unparsable>"}
    model = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"), None)
    if model is None:
        return {"<no Model>"}
    ops = set()
    for node in ast.walk(model):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            if name:
                ops.add(_norm(name))
        elif isinstance(node, ast.BinOp):
            ops.add("matmul" if isinstance(node.op, ast.MatMult) else "pow" if isinstance(node.op, ast.Pow) else "arith")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            ops.add("arith")
    return {o for o in ops if o and o not in TRIVIAL}


def l1_opsets() -> dict[str, set[str]]:
    return {p.stem: ops_of(p.read_text()) for p in sorted(TASK_DIRS[1].glob("*.py"))}


def contaminated(src: str, l1: dict[str, set[str]]) -> str | None:
    ops = ops_of(src)
    if not ops or ops & {"<unparsable>", "<no Model>"}:
        return f"cannot read ops: {sorted(ops)}"
    for name, l1ops in l1.items():
        if ops <= l1ops:
            return f"ops {sorted(ops)} within level-1 task {name}"
    return None


def name_sizes(src: str) -> str:
    """Integer literals >= 64 inside get_inputs -> module constants (same value = same constant)."""
    m = re.search(r"^def get_inputs\(\):\n((?:[ \t]+.*\n|\n)+)", src, flags=re.M)
    if not m:
        return src
    body = m.group(1)
    vals = sorted({int(v) for v in re.findall(r"(?<![\w.])(\d+)(?![\w.])", body) if int(v) >= 64}, reverse=True)
    if not vals:
        return src
    for v in vals:
        body = re.sub(rf"(?<![\w.]){v}(?![\w.])", f"DIM_{v}", body)
    consts = "".join(f"DIM_{v} = {v}\n" for v in vals)
    src = src[:m.start(1)] + body + src[m.end(1):]
    first_def = re.search(r"^(class |def )", src, flags=re.M)
    return src[:first_def.start()] + consts + "\n" + src[first_def.start():]


def _gft_rows(path):
    head, tail = "You are given the following architecture:", "\n\nNote: The kernels should"
    for r in map(json.loads, open(path)):
        user, ans = r["messages"][1]["content"], r["messages"][2]["content"]
        if head not in user:
            continue
        ref = user.split(head, 1)[1]
        ref = ref.split(tail, 1)[0] if tail in ref else ref.split("\n\nOptimize the architecture", 1)[0]
        code = re.findall(r"```(?:python|py)?\s*\n(.*?)```", ans, flags=re.S)
        yield dict(src_id=f"gft:{r['id']}", source=r["source"], op=r["task"], ref=ref.strip() + "\n",
                   code=(code[-1] if code else ans), claimed_speedup_vs_compile=r.get("speedup_vs_torch_compile"))


def prepare(src: str, file: str):
    EXT.mkdir(exist_ok=True); CODE.mkdir(parents=True, exist_ok=True)
    l1 = l1_opsets()
    start = 1 + max([int(p.name.split("_")[0]) for p in EXT.glob("*.py")] or [0])
    n, why = start, Counter()
    with ROWS.open("a") as out:
        for row in {"gft": _gft_rows}[src](file):
            c = contaminated(row["ref"], l1)
            row["dropped"] = c
            why["dropped: " + c.split(" within")[0].split(":")[0] if c else "kept"] += 1
            if not c:
                safe = re.sub(r"[^A-Za-z0-9]", "", row["op"].split("/")[-1])[:40] or "task"
                tp = EXT / f"{n}_{safe}.py"
                tp.write_text(name_sizes(row["ref"]))
                cp = CODE / f"{n}.py"
                cp.write_text(row["code"])
                row.update(tid=f"L5_{n}", task_file=str(tp.relative_to(ROOT)), code_file=str(cp.relative_to(ROOT)))
                n += 1
            row.pop("code"); row.pop("ref")
            out.write(json.dumps(row) + "\n")
    print(json.dumps({"source": src, "written": n - start, **why}, indent=1))


def verify(workers: int):
    rows = [r for r in map(json.loads, ROWS.read_text().splitlines()) if r.get("tid")]
    done = {json.loads(l)["tid"] for l in VERIFIED.read_text().splitlines()} if VERIFIED.exists() else set()
    todo = [r for r in rows if r["tid"] not in done]
    print(f"{len(todo)} to verify", flush=True)
    cache = RUNS / "baseline_cache_unshared.json"

    def one(r):
        res = run_checker(r["tid"], ROOT / r["code_file"], cache, timing=False)
        with VERIFIED.open("a") as f:
            f.write(json.dumps(dict(tid=r["tid"], src_id=r["src_id"], source=r["source"], op=r["op"],
                                    stage=res.get("stage"), correct=res.get("correct"),
                                    skipped_tests=res.get("skipped_tests"), feedback=(res.get("feedback") or "")[:300])) + "\n")
        return res.get("stage")

    with ThreadPoolExecutor(workers) as ex:
        st = Counter(ex.map(one, todo))
    print(json.dumps(dict(st)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "verify", "l1ops"])
    ap.add_argument("--src", default="gft")
    ap.add_argument("--file")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.src, a.file)
    elif a.cmd == "verify":
        verify(a.workers)
    else:
        for k, v in l1_opsets().items():
            print(k, sorted(v))

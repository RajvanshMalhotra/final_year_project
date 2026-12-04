"""Reasoning distillation: the teacher writes the short plan behind each kernel we already have; the student learns
plan + code, i.e. how to think about a kernel, not only what to type.

Why (5 Dec): the teacher solves 86.7% of the validation tasks in one try, the student 15%; the student copies code
patterns but cannot plan a new kernel (65% of its tries crash). Evidence that kernel-specific reasoning traces help
small models: TritonRL (arXiv 2510.17891; R1 reasoning + code SFT on KernelBook tasks, 8B). Short traces work
better than long ones (ConCuR, arXiv 2510.07356), so plans are capped at ~120 words. No paper compares
reasoning + code with code only on the same kernels; the arms here do (same rows, same seeds).

Method ("rationalization", as in STaR, Zelikman et al. 2022): the teacher sees the task and a checker-verified kernel
and writes the plan an expert would make BEFORE writing it. No new kernels are bought. A plan is dropped (the row
keeps no plan) if it contains code blocks or is not 15-200 words.

  python -m kernel_agent.reason run --data cap8_train,v2_val
  python -m kernel_agent.reason add --data cap8 --name cap8plan     # ds_cap8plan_{train,val}.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

from kernel_agent import llm
from kernel_agent.loop import LOG_LOCK, RUNS
from kernel_agent.tasks import get_task

PLANS = RUNS / "plans.jsonl"
PROMPT = """You are given a PyTorch task and a CORRECT, verified Triton implementation of it.
Write the short reasoning an expert does BEFORE writing this kernel: 3-6 terse bullet points, at most 120 words:
- the computation reduced to its pattern (elementwise, row reduction, two passes over a row, scan, tiled matmul...)
- how the work is split: what one program instance handles, the grid, block sizes, loops over chunks
- masks and tails (sizes that are not powers of 2), numerics (e.g. subtract the max before exp), dtypes
- what ModelNew must keep from Model (__init__ arguments, parameters, output shape)
Write it as a plan for a kernel not yet written, in your own words. No code and no code blocks; do not mention that
a solution was shown to you.

Task:
```python
{task}
```

Verified solution:
```python
{code}
```"""


def _key(task: str, code: str) -> str:
    return hashlib.sha1(f"{task}\n{code}".encode()).hexdigest()


def _rows(name: str) -> list[dict]:
    return [json.loads(l) for l in (RUNS / f"ds_{name}.jsonl").read_text().splitlines() if l.strip()]


def _plans() -> dict[str, str]:
    if not PLANS.exists():
        return {}
    return {r["key"]: r["plan"] for r in map(json.loads, PLANS.read_text().splitlines()) if r.get("plan")}


def _ok(plan: str) -> bool:
    return "```" not in plan and 15 <= len(plan.split()) <= 200


def run(datasets: list[str], workers: int, model: str):
    have = {json.loads(l)["key"] for l in PLANS.read_text().splitlines()} if PLANS.exists() else set()
    todo, seen = [], set()
    for d in datasets:
        for r in _rows(d):
            k = _key(r["task"], r["code"])
            if "prev_code" not in r and k not in have and k not in seen:
                seen.add(k); todo.append((k, r))
    print(f"{len(todo)} plans to write -> {PLANS}", flush=True)

    def one(i, k, r):
        msg = PROMPT.format(task=get_task(r["task"]).prompt_source().strip(), code=r["code"].strip())
        try:
            g = llm.generate([{"role": "user", "content": msg}], model=model, temperature=0.3, seed=i, max_tokens=4096)
        except Exception as e:                            # noqa: BLE001 - budget stop or API error: log, go on
            row = dict(key=k, task=r["task"], plan=None, error=str(e)[:300])
        else:
            plan = g["text"].strip()
            row = dict(key=k, task=r["task"], plan=plan if _ok(plan) else None, raw=None if _ok(plan) else plan[:2000],
                       words=len(plan.split()), prompt_tokens=g["prompt_tokens"], completion_tokens=g["completion_tokens"])
        with LOG_LOCK, PLANS.open("a") as f:
            f.write(json.dumps(row) + "\n")

    with ThreadPoolExecutor(workers) as ex:
        for f in [ex.submit(one, i, k, r) for i, (k, r) in enumerate(todo)]:
            f.result()
    p = _plans()
    print(json.dumps({"plans_ok": len(p), "rows_seen": len(seen)}))


def add(data: str, name: str):
    """ds_<name>_{train,val} = ds_<data>_train / ds_v2_val rows with the plan attached where one exists."""
    p = _plans()
    for split, src in (("train", f"{data}_train"), ("val", "v2_val")):
        rows = _rows(src)
        for r in rows:
            if "prev_code" not in r and _key(r["task"], r["code"]) in p:
                r["plan"] = p[_key(r["task"], r["code"])]
        (RUNS / f"ds_{name}_{split}.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
        print(json.dumps({"split": split, "rows": len(rows), "with_plan": sum("plan" in r for r in rows)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "add"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--name")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default=llm.MODEL)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.data.split(","), a.workers, a.model)
    else:
        add(a.data, a.name)

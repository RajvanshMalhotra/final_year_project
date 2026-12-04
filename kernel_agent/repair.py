"""Repair data: the teacher fixes the STUDENT's own broken kernels, so the student learns to use checker feedback.

Why (5 Dec): with up to 4 tries and the checker's message, the student fixed 0 kernels (CHEAP_BOOSTS.md #2); it was
trained on final answers only. Here each example is one repair step in the agent-loop format
(task -> student's broken code -> checker feedback -> fixed code), and only fixes the checker passes are kept.

  1. pick: up to PER_TASK failed student kernels per training task from the STaR samples (no level 1, no
     validation ops), different failure stages first
  2. run: the teacher writes one fix per failure; the strict checker (correctness only) tests it
  3. add: correct fixes join a dataset as extra training rows (`prev_code` + `feedback`, read by distill._encode)

  python -m kernel_agent.repair run --per-task 2
  python -m kernel_agent.repair add --base v4 --name v4r
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from kernel_agent import distill, llm, prompts
from kernel_agent.loop import MAX_TOKENS, ROOT, RUNS, _log, run_checker
from kernel_agent.star import _val_ops
from kernel_agent.dataset import _op

SOURCE = "star_r1_samples"
NAME = "repair_r1"
FAILED = ("compile_error", "runtime_error", "wrong_output")


def pick(per_task: int, seed: int = 0) -> list[dict]:
    rows = [json.loads(l) for l in (RUNS / f"{SOURCE}.jsonl").read_text().splitlines() if l.strip()]
    val = _val_ops()
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        if r["result"].get("stage") in FAILED and r.get("code_file") and _op(r["task"]) not in val:
            by_task.setdefault(r["task"], []).append(r)
    rng = random.Random(seed)
    out = []
    for task, rs in sorted(by_task.items()):
        rng.shuffle(rs)
        seen, first, rest = set(), [], []                 # one per failure stage first
        for r in rs:
            (rest if r["result"]["stage"] in seen else first).append(r)
            seen.add(r["result"]["stage"])
        out += (first + rest)[:per_task]
    return out


def run(per_task: int, workers: int, model: str):
    log_path, code_dir, cache = RUNS / f"{NAME}.jsonl", RUNS / NAME, RUNS / "baseline_cache.json"
    code_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if log_path.exists():                                 # resume after a stop
        done = {r["prev_code_file"] for r in map(json.loads, log_path.read_text().splitlines())
                if r and r.get("stage") != "llm_error"}      # API timeouts / budget stops are retried
    todo = [r for r in pick(per_task) if r["code_file"] not in done]
    print(f"{len(todo)} repairs to run -> {log_path}", flush=True)

    def one(i, r):
        prev = (ROOT / r["code_file"]).read_text()
        fb = r["result"].get("feedback", "")
        msgs = distill._messages(r["task"]) + [{"role": "assistant", "content": f"```python\n{prev.strip()}\n```"},
                                               prompts.next_turn(fb)]
        try:
            g = llm.generate(msgs, model=model, temperature=0.7, seed=i, max_tokens=MAX_TOKENS)
        except Exception as e:                            # noqa: BLE001 - budget stop or API error: log, go on
            return _log(log_path, dict(task=r["task"], prev_code_file=r["code_file"], stage="llm_error",
                                       error=str(e)[:300]))
        code = prompts.extract_code(g["text"])
        path = code_dir / f"{r['task']}__{i}.py"
        if code is None:
            res = {"stage": "no_code", "correct": False}
        else:
            path.write_text(code)
            res = run_checker(r["tid"], path, cache, timing=False)
        return _log(log_path, dict(task=r["task"], tid=r["tid"], prev_code_file=r["code_file"],
                                   prev_stage=r["result"]["stage"], feedback=fb, result=res,
                                   code_file=str(path.relative_to(ROOT)) if code else None,
                                   prompt_tokens=g["prompt_tokens"], completion_tokens=g["completion_tokens"]))

    with ThreadPoolExecutor(workers) as ex:
        for f in [ex.submit(one, i, r) for i, r in enumerate(todo)]:
            f.result()
    rows = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    ok = [r for r in rows if r.get("result", {}).get("correct")]
    print(json.dumps({"repairs": len(rows), "fixed": len(ok), "tasks": len({r["task"] for r in ok})}))


def add(base: str, name: str, seed: int = 0):
    """ds_<name>_train = ds_<base>_train + the correct repairs (validation set unchanged)."""
    rows = [json.loads(l) for l in (RUNS / f"{NAME}.jsonl").read_text().splitlines() if l.strip()]
    rep = [dict(task=r["task"], code=(ROOT / r["code_file"]).read_text(),
                prev_code=(ROOT / r["prev_code_file"]).read_text(), feedback=r["feedback"], source=NAME)
           for r in rows if r.get("result", {}).get("correct")]
    train = [json.loads(l) for l in (RUNS / f"ds_{base}_train.jsonl").read_text().splitlines() if l.strip()]
    train += rep
    random.Random(seed).shuffle(train)
    (RUNS / f"ds_{name}_train.jsonl").write_text("\n".join(json.dumps(x) for x in train) + "\n")
    print(json.dumps({"base": base, "base_rows": len(train) - len(rep), "repairs_added": len(rep),
                      "train": len(train)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "add"])
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--model", default=llm.MODEL)
    ap.add_argument("--base")
    ap.add_argument("--name")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.per_task, a.workers, a.model)
    else:
        add(a.base, a.name)

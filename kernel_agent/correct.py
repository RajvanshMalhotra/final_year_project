"""Step B: the teacher corrects the STUDENT's own mistakes (on-policy, sequence-level distillation).

One round:
  1. the student (a local model) writes a kernel for each training task (KernelBench levels 2-3)
  2. the checker tests it
  3. if it failed, the teacher (GLM via Sarvam) gets the student's code + the checker's feedback and fixes it
  4. the checker tests the fix; ONLY verified fixes become training data
  5. (train.py-style) the student is fine-tuned on: its own correct kernels + (its mistake -> verified fix) steps

Why: data matches what the student actually gets wrong (cf. teacher-repair distillation for code, 2024;
SCoRe-style teacher correction). Uses the API only, no per-token scores needed.

  python -m kernel_agent.correct --round 1 --student runs/student_C --tasks l2 --budget 60
Output: runs/correct_r{round}.jsonl (every try), runs/correct_r{round}_steps.jsonl (training examples)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from kernel_agent import llm, prompts
from kernel_agent.loop import RUNS, ROOT, _log, run_checker
from kernel_agent.tasks import all_tasks, get_task

TEACHER_MAX_TOKENS = int(os.environ.get("KA_MAX_TOKENS", "16384"))   # GLM thinks before answering; 8192 often ran out
FIX_NOTE = "Fix this code. Keep what works and change only what the checker shows is wrong."


def one_task(tid: str, student: str, teacher: str, rnd: int, seed: int, log_path, code_dir, cache) -> dict:
    task = get_task(tid)
    msgs = [prompts.system_prompt("NVIDIA GPU (strict FP32)"), prompts.first_turn(task.prompt_source())]
    s = llm.generate(msgs, model=student, temperature=0.7, seed=seed, provider="hf", max_tokens=2048)
    code = prompts.extract_code(s["text"])
    base = f"{task.name}__r{rnd}__s{seed}__{uuid.uuid4().hex[:8]}"
    if code is None:
        res = {"stage": "no_code", "correct": False, "feedback": "No ```python block defining class ModelNew was found."}
    else:
        p = code_dir / f"{base}__student.py"; p.write_text(code)
        res = run_checker(task.tid, p, cache)
    row = {"experiment": f"correct_r{rnd}", "task": task.name, "tid": task.tid, "seed": seed, "who": "student",
           "result": res, "code_file": str((code_dir / f"{base}__student.py").relative_to(ROOT)) if code else None,
           "time": time.time()}
    _log(log_path, row)
    if res.get("correct"):
        return {"task": task.name, "code": code, "kind": "student_correct"}
    # teacher fixes the student's own attempt
    fix_msgs = msgs + [{"role": "assistant", "content": s["text"]},
                       prompts.next_turn(res.get("feedback", ""), FIX_NOTE)]
    try:
        t = llm.generate(fix_msgs, model=teacher, temperature=0.7, seed=seed, provider="sarvam",
                         max_tokens=TEACHER_MAX_TOKENS)
    except Exception as e:
        _log(log_path, dict(row, who="teacher", stage="llm_error", error=str(e)[:300]))
        return {}
    fixed = prompts.extract_code(t["text"])
    if fixed is None:
        _log(log_path, dict(row, who="teacher", result={"stage": "no_code", "correct": False}))
        return {}
    fp = code_dir / f"{base}__teacher_fix.py"; fp.write_text(fixed)
    fres = run_checker(task.tid, fp, cache)
    _log(log_path, dict(row, who="teacher", result=fres, code_file=str(fp.relative_to(ROOT))))
    if fres.get("correct"):
        return {"task": task.name, "prev_code": code or s["text"], "feedback": res.get("feedback", ""),
                "code": fixed, "kind": "student_fix"}
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", default="glm5.3-flash")
    ap.add_argument("--tasks", default="l2", help="l2 | l3 | l23")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tids = [t.tid for L in ({"l2": [2], "l3": [3], "l23": [2, 3]}[a.tasks]) for t in all_tasks(L)]
    log_path = RUNS / f"correct_r{a.round}.jsonl"
    code_dir = RUNS / f"correct_r{a.round}"; code_dir.mkdir(parents=True, exist_ok=True)
    cache = RUNS / "baseline_cache.json"
    with ThreadPoolExecutor(a.workers) as pool:
        out = [x for x in pool.map(lambda t: one_task(t, a.student, a.teacher, a.round, a.seed, log_path,
                                                       code_dir, cache), tids) if x]
    steps = RUNS / f"correct_r{a.round}_steps.jsonl"
    steps.write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(f"round {a.round}: {len(tids)} tasks -> {sum(x['kind'] == 'student_correct' for x in out)} student correct, "
          f"{sum(x['kind'] == 'student_fix' for x in out)} verified teacher fixes -> {steps}")


if __name__ == "__main__":
    main()

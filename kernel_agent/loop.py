"""The agent loop: write -> check -> feedback -> rewrite, for a fixed number of turns.

Every turn is one JSON line in runs/<experiment>.jsonl (prompt tokens, code, checker result,
guidance shown). Everything later (tables, distillation data, the world model) reads that file.

  python -m kernel_agent.loop --experiment principles --tasks eval \
      --arms plain,principle,random,engineering --seeds 0,1,2 --turns 3

LLM calls run in parallel threads; GPU checks run one at a time (fair timing).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import json
import pathlib
import random
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

from kernel_agent import llm, prompts
from kernel_agent.principles import guidance, situation
from kernel_agent.tasks import EVAL_TASKS, all_tasks, get_task, train_tasks

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS = ROOT / "kernel_agent" / "runs"
GPU_LOCK = threading.Lock()
LOG_LOCK = threading.Lock()
CHECK_TIMEOUT_S = 300


class _GpuLock:
    """One TIMED check on the GPU at a time, across threads AND across separate loop processes
    (two experiments may run side by side; their timings must not overlap).
    shared=True is for correctness-only checks: they may run together, but never during a timed check."""

    def __init__(self, shared: bool = False):
        self.shared = shared

    def __enter__(self):
        if not self.shared:
            GPU_LOCK.acquire()
        self.f = open(os.environ.get("KA_GPU_LOCK", "/tmp/kernel_agent_gpu.lock"), "w")
        fcntl.flock(self.f, fcntl.LOCK_SH if self.shared else fcntl.LOCK_EX)

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()
        if not self.shared:
            GPU_LOCK.release()


def run_checker(task_id: str, code_path: pathlib.Path, cache: pathlib.Path, timing: bool = True) -> dict:
    """Out-of-memory on the SHARED GPU is usually other users' memory, not the kernel: retry twice, then label it
    'infra_oom' so analyses can leave it out instead of counting it as the model's failure."""
    for attempt in range(3):
        res = _run_checker_once(task_id, code_path, cache, timing)
        if res.get("feedback") != "Ran out of GPU memory.":
            return res
        time.sleep(30)
    return dict(res, stage="infra_oom", infra=True)


def _run_checker_once(task_id: str, code_path: pathlib.Path, cache: pathlib.Path, timing: bool = True) -> dict:
    out = code_path.with_suffix(".result.json")
    with _GpuLock(shared=not timing):
        try:
            subprocess.run([sys.executable, "-m", "kernel_agent.checker", "--task", task_id,
                            "--candidate", str(code_path), "--out", str(out), "--baseline-cache", str(cache)]
                           + ([] if timing else ["--no-timing"]),
                           cwd=ROOT, timeout=CHECK_TIMEOUT_S, capture_output=True)
        except subprocess.TimeoutExpired:
            return {"stage": "timeout", "correct": False,
                    "feedback": f"Timed out after {CHECK_TIMEOUT_S} s (hang, deadlock or far too slow)."}
    if not out.exists():
        return {"stage": "checker_error", "correct": False, "feedback": "The checker process died (likely a GPU crash)."}
    return json.loads(out.read_text())


# Opt-in settings (teacher data runs only; experiments that compare arms keep the defaults so runs stay comparable).
MAX_TOKENS = int(os.environ.get("KA_MAX_TOKENS", "8192"))
STOP_ON_CAP = os.environ.get("KA_STOP_ON_CAP") == "1"
CODE_FIRST = os.environ.get("KA_CODE_FIRST") == "1"
CODE_FIRST_NOTE = ("Keep any reasoning short. Write the complete ```python code block first, "
                   "then at most a few lines of explanation.")


def episode(exp: str, task_id: str, arm: str, seed: int, turns: int, model: str, gpu: str,
            log_path: pathlib.Path, code_dir: pathlib.Path, cache: pathlib.Path, temperature: float) -> list[dict]:
    task = get_task(task_id)
    ep_id = uuid.uuid4().hex[:10]
    rng = random.Random(int(hashlib.md5(f"{task.name}|{seed}".encode()).hexdigest()[:8], 16))
    msgs = [prompts.system_prompt(gpu), prompts.first_turn(task.prompt_source())]
    if CODE_FIRST:
        msgs[1] = dict(msgs[1], content=msgs[1]["content"] + "\n\n" + CODE_FIRST_NOTE)
    rows = []
    for turn in range(1, turns + 1):
        try:
            r = llm.generate(msgs, model=model, temperature=temperature, seed=seed * 100 + turn, max_tokens=MAX_TOKENS)
        except Exception as e:
            rows.append(_log(log_path, dict(experiment=exp, episode=ep_id, task=task.name, arm=arm, seed=seed,
                                            turn=turn, model=model, stage="llm_error", error=str(e)[:500])))
            break
        code = prompts.extract_code(r["text"])
        path = code_dir / f"{task.name}__{arm}__s{seed}__t{turn}__{ep_id}.py"
        if code is None:
            res = {"stage": "no_code", "correct": False,
                   "feedback": "No ```python block defining class ModelNew was found in your reply."}
        else:
            path.write_text(code)
            res = run_checker(task.tid, path, cache)
        capped = code is None and (r["completion_tokens"] or 0) >= MAX_TOKENS
        if capped:                                      # keep the raw reply so we can see what used the tokens
            path.with_suffix(".capped.txt").write_text(r["text"])
        sit = situation(res)
        guide = guidance(arm, sit, rng) if turn < turns else ""
        rows.append(_log(log_path, dict(
            experiment=exp, episode=ep_id, task=task.name, tid=task.tid, arm=arm, seed=seed, turn=turn, model=r["model"],
            temperature=temperature, prompt_tokens=r["prompt_tokens"], completion_tokens=r["completion_tokens"],
            llm_seconds=r["seconds"], code_file=str(path.relative_to(ROOT)) if code else None,
            situation=sit, guidance_next=guide, result=res, time=time.time(),
            **({"stopped": "output_cap"} if capped and STOP_ON_CAP else {}))))
        if capped and STOP_ON_CAP:                      # a reply that ran out of tokens is paid for and usually
            break                                       # repeats on the next try; stop this episode instead
        # Short memory: the model sees the task, its LAST attempt and the feedback (not every earlier turn).
        # Keeps prompts small and the same size each turn, so arms are compared at equal context.
        msgs = msgs[:2] + [{"role": "assistant", "content": r["text"]},
                           prompts.next_turn(res.get("feedback", ""), guide)]
    return rows


def _log(path: pathlib.Path, row: dict) -> dict:
    with LOG_LOCK, path.open("a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    return row


def _done(log_path: pathlib.Path, turns: int) -> set:
    done = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            r = json.loads(line)
            if r.get("turn") == turns or r.get("stopped"):   # llm_error / budget-stop episodes are retried on resume
                done.add((r["task"], r["arm"], r["seed"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--tasks", default="eval", help="eval | train | comma list of task numbers")
    ap.add_argument("--arms", default="plain")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--turns", type=int, default=3)
    ap.add_argument("--model", default=llm.MODEL)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    import torch
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "unknown"
    gpu_desc = f"{gpu} (strict FP32: TF32 is disabled and not allowed; inputs are float32)"
    sets = {"eval": EVAL_TASKS, "train": [t.tid for t in train_tasks()],
            "l2": [t.tid for t in all_tasks(2)], "l3": [t.tid for t in all_tasks(3)],
            "synth": [t.tid for t in all_tasks(0)],
            "synth2": [t.tid for t in all_tasks(0) if 121 < int(t.tid.split("_")[1]) <= 151],   # round 2 (4 Dec)
            "synth3": [t.tid for t in all_tasks(0) if int(t.tid.split("_")[1]) > 151]}           # round 3 (5 Dec)
    ids = sets.get(a.tasks, a.tasks.split(","))
    RUNS.mkdir(parents=True, exist_ok=True)
    log_path = RUNS / f"{a.experiment}.jsonl"
    code_dir = RUNS / a.experiment
    code_dir.mkdir(exist_ok=True)
    cache = RUNS / "baseline_cache.json"
    done = _done(log_path, a.turns)
    jobs = [(t, arm, int(s)) for s in a.seeds.split(",") for t in ids for arm in a.arms.split(",")]
    jobs = [j for j in jobs if (get_task(j[0]).name, j[1], j[2]) not in done]
    print(f"{len(jobs)} episodes to run -> {log_path}", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        futs = {pool.submit(episode, a.experiment, t, arm, s, a.turns, a.model, gpu_desc, log_path, code_dir,
                            cache, a.temperature): (t, arm, s) for t, arm, s in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            t, arm, s = futs[f]
            try:
                rows = f.result()
                last = rows[-1]
                st = last.get("result", {}).get("stage", last.get("stage"))
                print(f"[{i}/{len(jobs)}] task {t} {arm} s{s}: {st}", flush=True)
            except Exception as e:
                print(f"[{i}/{len(jobs)}] task {t} {arm} s{s}: ERROR {e}", flush=True)


if __name__ == "__main__":
    main()

"""Speed DPO (6 Dec): teach the model which of two CORRECT kernels is faster, from its own search on training tasks.

Why: the agent finds a faster kernel on only ~2 of 82 L1 problems, and SFT on the fastest kernel never shows the
model what makes the slower one slow. A pair (same task, both correct, chosen at least MIN_GAP x faster than
rejected) is the speed analogue of the correctness pairs in dpo.py (PIE, Shypula et al. 2024: training on
slow -> fast program pairs made LLM-written code faster).

  1. search   expit.search on TRAINING tasks only (grpo.task_pool, no level-1 problems): k samples + refine tries,
              every correct kernel timed against torch.compile (speedup_compile)
  2. pairs    per task, every (fast, slow) pair of correct kernels with speedup ratio >= MIN_GAP. The threshold is
              1.25, not 1.1: on a shared GPU (HPC) timings are noisier, so only clear gaps become labels
  3. train    dpo.train_dpo (LoRA r16, beta 0.1, + NLL on the chosen answer, settings fixed before the run)
  4. check    the trained model and the starting model are both searched on HELD-OUT training tasks (same seed, same
              k, no refine): correct share and median / mean speedup of correct kernels vs torch.compile. Official
              L1 speed is measured on the Vast H100 (not shared), never on the busy HPC GPU.

Every step appends an EVENT line to the log so the Mac side can push the results to GitHub at that moment.

  python -m kernel_agent.speed_dpo --init <model dir> --name sdpo1 --out /dev/shm/scooby/models
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import random
import statistics
import time

from kernel_agent import dpo, expit, grpo, rsi_loop
from kernel_agent.loop import ROOT, RUNS

MIN_GAP = 1.25


def event(name, **kw):
    print("EVENT", json.dumps({"event": name, "utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), **kw}), flush=True)


def stats(rows):
    sp = [r["speedup_compile"] for r in rows if r["correct"] and r.get("speedup_compile")]
    return {"samples": len(rows), "correct_share": round(sum(r["correct"] for r in rows) / max(1, len(rows)), 4),
            "timed_correct": len(sp), "median_speedup_compile": round(statistics.median(sp), 3) if sp else None,
            "mean_speedup_compile": round(statistics.mean(sp), 3) if sp else None,
            "faster_than_compile": sum(x > 1 for x in sp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, help="where the trained model is saved (/dev/shm on the HPC)")
    ap.add_argument("--tasks", type=int, default=96, help="training tasks searched for pairs")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--refine", type=int, default=2)
    ap.add_argument("--held", type=int, default=40, help="held-out training tasks for the before/after check")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    work = RUNS / "sdpo"; work.mkdir(parents=True, exist_ok=True)
    log = RUNS / f"speed_dpo_{a.name}.jsonl"
    from kernel_agent.tasks import all_tasks
    pool = ([t for t in grpo.task_pool() if not t.name.startswith("L2_")]   # KernelBench L2/L3 = official TEST sets
            + all_tasks(7))                                              # L2-style training problems (make_l2_test.py)
    random.Random(a.seed).shuffle(pool)
    train_t, held_t = pool[:a.tasks], pool[a.tasks:a.tasks + a.held]

    def write(row):
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")

    t0 = time.time()
    model, tok = rsi_loop._load(a.init)
    rows, best = expit.search(model, tok, train_t, a.k, a.refine, work / f"{a.name}_search", a.seed)
    (work / f"{a.name}_search.jsonl").write_text("\n".join(json.dumps({k: v for k, v in r.items() if k != "response"}) for r in rows) + "\n")
    s = {"step": "search", **stats(rows), "tasks": len(train_t), "tasks_with_correct": len(best),
         "minutes": round((time.time() - t0) / 60, 1)}
    write(s); event("search_done", **s)

    by_task = {}
    for r in rows:
        if r["correct"] and r.get("speedup_compile"):
            by_task.setdefault(r["task"], []).append(r)
    pairs = []
    for task, rs in by_task.items():
        for x, y in itertools.combinations(rs, 2):
            f, sl = (x, y) if x["speedup_compile"] >= y["speedup_compile"] else (y, x)
            if f["speedup_compile"] >= MIN_GAP * sl["speedup_compile"]:
                pairs.append(dict(task=task, chosen=(ROOT / f["code_file"]).read_text(),
                                  rejected=(ROOT / sl["code_file"]).read_text(), kind="speed",
                                  gap=round(f["speedup_compile"] / sl["speedup_compile"], 3)))
    dpo.PAIRS = work / f"{a.name}_pairs.jsonl"
    dpo.PAIRS.write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    s = {"step": "pairs", "pairs": len(pairs), "tasks": len({p["task"] for p in pairs}), "min_gap": MIN_GAP,
         "median_gap": statistics.median([p["gap"] for p in pairs]) if pairs else None}
    write(s); event("pairs_built", **s)
    if len(pairs) < 10:
        event("stopped", reason=f"only {len(pairs)} speed pairs: too few to train on")
        return

    model, info = dpo.train_dpo(model, tok, seed=a.seed)
    out = pathlib.Path(a.out) / f"{a.name}_dpo"
    model.save_pretrained(out); tok.save_pretrained(out)
    del model; rsi_loop._free()
    s = {"step": "train", "dir": str(out), **{k: v for k, v in info.items() if k != "log"}, "log": info["log"]}
    write(s); event("trained", dir=str(out), log=info["log"])

    for nm, d in (("before", a.init), ("after", str(out))):      # same held-out tasks, same seed, no refine
        m, t = rsi_loop._load(d)
        hr, _ = expit.search(m, t, held_t, a.k, 0, work / f"{a.name}_held_{nm}", a.seed + 99)
        del m; rsi_loop._free()
        (work / f"{a.name}_held_{nm}.jsonl").write_text("\n".join(json.dumps({k: v for k, v in r.items() if k != "response"}) for r in hr) + "\n")
        s = {"step": f"held_{nm}", **stats(hr), "tasks": len(held_t)}
        write(s); event(f"held_{nm}", **s)
    event("done", minutes=round((time.time() - t0) / 60, 1))


if __name__ == "__main__":
    main()

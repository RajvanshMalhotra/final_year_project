"""Re-time already-correct kernels on an UNSHARED GPU: the first trustworthy speed numbers of the project.

All earlier timings came from the shared HPC H100 (other users' jobs running), so no speed claim was made. Here
every selected kernel goes through the same checker with timing on (correctness again, then interleaved timing
rounds against PyTorch eager and torch.compile, median ratio; checker.py), one kernel at a time.

Selection (to fit the GPU budget):
  - every correct kernel the teacher wrote for the 20 validation tasks (principles_glm, all arms and turns)
  - one correct kernel per training task from the teacher runs (synthetic, level 2, level 3), the first one found
  - every correct kernel of an outside model scored with eval_external (sources named ext_*)
Output: runs/retime.jsonl (one row per kernel) and a summary printed at the end: how many are faster than eager,
faster than torch.compile, by task level.

  python -m kernel_agent.retime --sources principles_glm,teacher_glm_synth,teacher_glm_synth2,teacher_glm_synth3,teacher_glm_l2,teacher_glm_l3
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

from kernel_agent.loop import ROOT, RUNS, run_checker

OUT = RUNS / "retime.jsonl"


def select(sources: list[str]) -> list[dict]:
    picked, seen_task = [], set()
    for src in sources:
        p = RUNS / f"{src}.jsonl"
        if not p.exists():
            print(f"missing source {src}", flush=True); continue
        for r in map(json.loads, p.read_text().splitlines()):
            res = r.get("result") or {}
            if not res.get("correct") or not r.get("code_file") or not (ROOT / r["code_file"]).exists():
                continue
            all_of_task = src == "principles_glm" or src.startswith("ext_")   # validation tasks: every kernel
            if not all_of_task and r["task"] in seen_task:
                continue
            seen_task.add(r["task"])
            picked.append(dict(source=src, task=r["task"], tid=r.get("tid") or r["task"].split("_")[0],
                               code_file=r["code_file"]))
    return picked


def run(sources: list[str]):
    done = set()
    if OUT.exists():                                    # resume
        done = {json.loads(l)["code_file"] for l in OUT.read_text().splitlines() if l.strip()}
    todo = [k for k in select(sources) if k["code_file"] not in done]
    print(f"{len(todo)} kernels to time -> {OUT}", flush=True)
    cache = RUNS / "baseline_cache_unshared.json"       # baselines timed on THIS gpu, not the HPC's cache
    for i, k in enumerate(todo):
        res = run_checker(k["tid"], ROOT / k["code_file"], cache, timing=True)
        row = dict(k, stage=res.get("stage"), correct=res.get("correct"), speedup_eager=res.get("speedup_eager"),
                   speedup_compile=res.get("speedup_compile"), rounds=res.get("speedup_eager_rounds"),
                   coverage=res.get("coverage"),
                   gpu=res.get("gpu"))
        with OUT.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if i % 20 == 0:
            print(f"[{i}/{len(todo)}] {k['task']}: {row['stage']} eager x{row['speedup_eager']} compile x{row['speedup_compile']}", flush=True)
    summary()


def summary():
    rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    by = defaultdict(list)
    for r in rows:
        lvl = (r["source"] if r["source"].startswith("ext_") else "val_L1" if r["source"] == "principles_glm"
               else "L0" if r["task"].startswith("L0_") else r["task"][:2])
        by[lvl].append(r)
    out = {}
    for lvl, rs in sorted(by.items()):
        ok = [r for r in rs if r.get("correct") and r.get("speedup_eager")]
        se = [r["speedup_eager"] for r in ok]
        sc = [r["speedup_compile"] for r in ok if r.get("speedup_compile")]
        out[lvl] = {"kernels": len(rs), "still_correct": len(ok),
                    "faster_than_eager": sum(x > 1.0 for x in se), "faster_than_compile": sum(x > 1.0 for x in sc),
                    # > 1.0 includes timing noise; >= 1.1 is the count we would actually claim
                    "eager_x1.1_or_more": sum(x >= 1.1 for x in se), "compile_x1.1_or_more": sum(x >= 1.1 for x in sc),
                    "median_speedup_eager": round(statistics.median(se), 3) if se else None,
                    "median_speedup_compile": round(statistics.median(sc), 3) if sc else None,
                    "lazy_coverage_below_0.3": sum(1 for r in ok if (r.get("coverage") or 1) < 0.3)}
    print("SUMMARY", json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="principles_glm,teacher_glm_synth,teacher_glm_synth2,teacher_glm_synth3,"
                                         "teacher_glm_l2,teacher_glm_l3")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()
    summary() if a.summary_only else run(a.sources.split(","))

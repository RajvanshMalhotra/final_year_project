"""Score our kernels with the OFFICIAL KernelBench evaluation (headline numbers).

Protocol (fixed 2 Dec 2026, before any results; see docs/research/2026-12-02-kernelbench-protocol.md):
  KernelBench commit 423217d, level 1 (all 100 problems), ORIGINAL sizes, backend=triton, precision=fp32,
  official scripts and their defaults: num_correct_trials=5, num_perf_trials=100, timing=cuda_event,
  official tolerance for fp32 (1e-4 at this commit). Also reported at 1e-2 (KernelBench v0/v0.1),
  clearly labelled, because older papers used that.
  Missing problems count as failures. One sample per problem (pass@1).
  Primary: the agent's LAST turn (no picking by measured speed). Secondary, labelled: best correct turn.

Our strict checker is an extra cheat filter, never a replacement.

  python -m kernel_agent.kb_official export --run runs/principles.jsonl --arm plain --seed 0 \
      --name ours_plain_s0 --kb ~/gpu_research/KernelBench
  (then run KernelBench's scripts/eval_from_generations.py and benchmark_eval_analysis.py, see run_kb.sh)
"""
from __future__ import annotations

import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def export(run: pathlib.Path, arm: str, seed: int, name: str, kb: pathlib.Path, pick: str = "last") -> dict:
    rows = [json.loads(l) for l in run.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get("arm") == arm and r.get("seed") == seed]
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    out_dir = kb / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for task, turns in sorted(by_task.items()):
        turns.sort(key=lambda r: r["turn"])
        if pick == "last":
            chosen = turns[-1]
        else:  # best correct turn by our checker's measured speed (secondary, must be labelled)
            ok = [t for t in turns if t.get("result", {}).get("correct")]
            chosen = max(ok, key=lambda t: t["result"].get("speedup_eager") or 0) if ok else turns[-1]
        pid = int(task.split("_")[0])
        if not chosen.get("code_file"):
            skipped.append(pid)              # no code produced: the official eval will count it as missing/failed
            continue
        src = (ROOT / chosen["code_file"]).read_text()
        (out_dir / f"level_1_problem_{pid}_sample_0_kernel.py").write_text(src)
        written.append(pid)
    meta = {"source_run": str(run), "arm": arm, "seed": seed, "pick": pick, "written": sorted(written),
            "no_code": sorted(skipped)}
    (out_dir / "export_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export"])
    ap.add_argument("--run", type=pathlib.Path, required=True)
    ap.add_argument("--arm", default="plain")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--kb", type=pathlib.Path, required=True)
    ap.add_argument("--pick", choices=["last", "best"], default="last")
    a = ap.parse_args()
    print(json.dumps(export(a.run, a.arm, a.seed, a.name, a.kb, a.pick), indent=1))


if __name__ == "__main__":
    main()

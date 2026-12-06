"""Weight interpolation against catastrophic forgetting (WiSE-FT, Wortsman et al. 2022), 6 Dec.

Full fine-tuning on the 117 fused-epilogue examples took official L2 1-25 from 1/25 to 16/25 but official L1 from 42%
to 8% (the model applied the L2 template everywhere). WiSE-FT: theta(lam) = (1 - lam) * theta_old + lam * theta_new,
no extra training. This reproduces the setup on the HPC model (round-0 grpo10; the Vast models cannot be copied to the
HPC) and sweeps lam, scoring each mix on
  L1-style : the 20 selection tasks (KernelBench L1 problems used for model selection; pass@1 with k samples, our
             checker): does the old skill survive?
  L2-style : held-out L2-style TRAINING problems (half B of fuse_sft's split: never in the SFT data), k samples,
             no refine: does the new skill survive?
Correctness only (shared GPU): the official confirmation on Vast follows for the best lam.

  python -m kernel_agent.interp --init <round-0 dir> --work /dev/shm/scooby/models
"""
from __future__ import annotations

import argparse
import json
import pathlib

from kernel_agent import distill, expit, rsi_loop
from kernel_agent.loop import RUNS
from kernel_agent.tasks import get_task

D = pathlib.Path(__file__).parent / "l2s_solutions"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--lams", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--l2-tasks", type=int, default=30)
    a = ap.parse_args()
    from kernel_agent.fuse_sft import split
    split()                                            # writes sft_half_a.jsonl / grpo_half_b.txt (fixed seed)
    work = pathlib.Path(a.work)
    log = RUNS / "interp.jsonl"
    new_model, _ = distill.train("B", a.init, RUNS / "interp_sft", seed=0, epochs_override=2,
                                 data_file=str(D / "sft_half_a.jsonl"), save=False)
    _, sel, _, _ = rsi_loop.task_sets(1, 0)
    held = [get_task(t) for t in (D / "grpo_half_b.txt").read_text().split()][:a.l2_tasks]
    dirs = {}
    for lam in [float(x) for x in a.lams.split(",")]:
        d = work / f"interp_lam{lam}"
        changed = rsi_loop.push(a.init, new_model, lam, d)
        dirs[lam] = (d, changed)
    del new_model; rsi_loop._free()
    print("EVENT", json.dumps({"event": "interp_models_ready", "lams": list(dirs)}), flush=True)
    for lam, (d, changed) in dirs.items():
        l1 = rsi_loop.score(d, f"interp_lam{lam}_sel", sel, a.k)
        m, tok = rsi_loop._load(d)
        rows, _ = expit.search(m, tok, held, a.k, 0, RUNS / f"interp_lam{lam}_l2s", seed=11)
        del m; rsi_loop._free()
        row = {"lam": lam, "changed": changed, "l1_sel_pass1": l1,
               "l2style_correct_share": round(sum(r["correct"] for r in rows) / len(rows), 4),
               "l2style_tasks_solved": len({r["task"] for r in rows if r["correct"]}), "l2style_tasks": len(held)}
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("EVENT", json.dumps({"event": "interp_lam", **row}), flush=True)


if __name__ == "__main__":
    main()

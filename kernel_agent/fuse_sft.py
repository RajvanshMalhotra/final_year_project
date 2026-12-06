"""Teach the L2 habit (6 Dec, user's design): SFT on HALF of the L2-style training problems, then GRPO on the OTHER
half, so the reinforcement stage only sees problems whose solutions the model was never shown (it has to solve them
itself and learns from its own failures; SFT-then-RL as in DeepSeek-R1 / TritonRL).

Data: the 234 checker-verified fused-epilogue solutions (fuse_solutions.py) of the 240 L2-style TRAINING problems,
split 50/50 by a fixed seed. No KernelBench problem is involved anywhere.
  sft   : distill.train recipe B, 2 epochs, native reply format (<think></think> Plan + code), on half A
  grpo  : grpo.train_grpo phase "speed" (reward: correct, + bonus for speed vs torch.compile) on half B only
          (KA_GRPO_TASKS), LoRA r16, STEPS steps of 8 tasks x 8 samples
Tests after each stage (official KernelBench eval, queue script): L2 problems 1-25 with the agent settings of
l2_p1_25 (baseline 1/25), and L1 greedy one-shot (damage check).

  python -m kernel_agent.fuse_sft sft  --init <r2 dir> --out kernel_agent/runs/rsi/fuse_sft
  python -m kernel_agent.fuse_sft grpo --init kernel_agent/runs/rsi/fuse_sft --out kernel_agent/runs/rsi/fuse_grpo
"""
from __future__ import annotations

import argparse
import json
import os
import random

from kernel_agent import distill, rsi_loop
from kernel_agent.loop import ROOT

D = ROOT / "kernel_agent/l2s_solutions"


def split(seed: int = 0, rows_file: str = "sft_rows.jsonl"):
    """Fixed 50/50 split by TASK (the same task never lands in both halves)."""
    rows = [json.loads(l) for l in (D / rows_file).read_text().splitlines() if l.strip()]
    tasks = sorted({r["task"] for r in rows})
    random.Random(seed).shuffle(tasks)
    half = set(tasks[:len(tasks) // 2])
    a = [r for r in rows if r["task"] in half]
    b_tasks = [t for t in tasks if t not in half]
    tag = "" if rows_file == "sft_rows.jsonl" else "_" + rows_file.split(".")[0].split("_")[-1]
    (D / f"sft_half_a{tag}.jsonl").write_text("\n".join(json.dumps(x) for x in a) + "\n")
    (D / f"grpo_half_b{tag}.txt").write_text("\n".join(b_tasks) + "\n")
    return a, b_tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sft", "grpo"])
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--rows", default="sft_rows.jsonl", help="sft_rows_v3.jsonl = best checked solution per task "
                    "(full fusion of norms / reductions / pools where available, else elementwise fusion)")
    ap.add_argument("--replay", action="store_true",
                    help="mix in the model's own correct native replies on synthetic single-op tasks (GRPO logs) so it "
                         "keeps its L1 skill (6 Dec: SFT on fused examples alone took official L1 from 42% to 8%)")
    a = ap.parse_args()
    half_a, half_b = split(rows_file=a.rows)
    tag = "" if a.rows == "sft_rows.jsonl" else "_" + a.rows.split(".")[0].split("_")[-1]
    if a.stage == "sft":
        data = list(half_a)
        if a.replay:
            import glob
            seen = {}
            for f in sorted(glob.glob(str(ROOT / "kernel_agent/runs/rsi_grpo2_grpo_r*_texts.jsonl"))):
                for l in open(f):
                    r = json.loads(l)
                    if r.get("stage") == "correct" and r["task"].startswith("L0_") and seen.get(r["task"], 0) < 3:
                        seen[r["task"]] = seen.get(r["task"], 0) + 1
                        data.append({"task": r["task"], "code": "", "response": r["text"], "src": "replay_own"})
        dfile = D / f"sft_half_a{tag}{'_replay' if a.replay else ''}.jsonl"
        random.Random(1).shuffle(data)
        dfile.write_text("\n".join(json.dumps(x) for x in data) + "\n")
        model, _ = distill.train("B", a.init, ROOT / "kernel_agent/runs/rsi/fuse_sft_train", seed=0,
                                 epochs_override=a.epochs, data_file=str(dfile), save=False)
        info = {"rows": len(data), "fused": len(half_a), "replay": len(data) - len(half_a), "epochs": a.epochs,
                "lora": os.environ.get("KA_LORA", "0")}
    else:
        os.environ["KA_GRPO_TASKS"] = str(D / f"grpo_half_b{tag}.txt")
        from kernel_agent import grpo
        grpo.STEPS = a.steps
        model, tok = rsi_loop._load(a.init)
        model, ginfo = grpo.train_grpo(model, tok, seed=0, phase="speed", name="fuse_grpo")
        info = {"tasks": len(half_b), "steps": a.steps, **{k: v for k, v in ginfo.items() if k != "log"}}
    changed = rsi_loop.push(a.init, model, 1.0, ROOT / a.out)
    print("FUSE_" + a.stage.upper(), json.dumps({**info, "changed": changed, "out": a.out}, default=str), flush=True)


if __name__ == "__main__":
    main()

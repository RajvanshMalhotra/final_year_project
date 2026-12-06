"""Teach the L2 habit by example (6 Dec): fine-tune on the 234 checker-verified fused-epilogue solutions of the
L2-style TRAINING problems (fuse_solutions.py; no KernelBench problem), in the model's native reply format
(<think></think> Plan: ... ```python```), then save the model for the official tests.

Before/after (pre-registered in docs/research/2026-12-05-vast-results.md): official KernelBench L2 problems 1-25 with
the same agent settings as l2_p1_25 (1/25 before), and official L1 greedy one-shot to check nothing else broke.

  python -m kernel_agent.fuse_sft --init kernel_agent/runs/rsi/grpo2_r2_a1.0 --out kernel_agent/runs/rsi/fuse_sft
"""
from __future__ import annotations

import argparse
import json

from kernel_agent import distill, rsi_loop
from kernel_agent.loop import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    data = ROOT / "kernel_agent/l2s_solutions/sft_rows.jsonl"
    model, info = distill.train("B", a.init, ROOT / "kernel_agent/runs/rsi/fuse_sft_train", seed=0,
                                epochs_override=a.epochs, data_file=str(data), save=False)
    changed = rsi_loop.push(a.init, model, 1.0, ROOT / a.out)
    print("FUSE_SFT", json.dumps({"rows": sum(1 for _ in open(data)), "epochs": a.epochs, "changed": changed,
                                  "out": a.out}), flush=True)


if __name__ == "__main__":
    main()

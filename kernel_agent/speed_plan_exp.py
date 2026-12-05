"""Speed-plan experiment (6 Dec, user's idea): does asking the model to argue WHY its kernel will be fast, before the
code, give faster kernels without losing correctness?

Same model (the starting 1.7B), same held-out tasks and seeds as RSI round 0; the only difference is the prompt
(prompts.SPEED_NOTE, switched on by KA_SPEED_PLAN=1). Plain-prompt arm = the existing round-0 logs of spiral1.
Reported for both arms: pass@1 on the 80 held-out level-1 tasks (k=1) and the 14 real-model tasks (k=4), and the
speed of every correct held-out kernel vs torch.compile (rsi_loop.speed, one kernel at a time, timing on).

  KA_SPEED_PLAN=1 python -m kernel_agent.speed_plan_exp --model /workspace/models/qwen3-1.7b-triton-grpo-run10
"""
from __future__ import annotations

import argparse
import json

from kernel_agent import prompts, rsi_loop
from kernel_agent.loop import RUNS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--plain", default="rsi_spiral1_r0", help="log prefix of the plain-prompt arm")
    a = ap.parse_args()
    assert prompts.SPEED_PLAN, "run with KA_SPEED_PLAN=1"
    _, _, test80, real = rsi_loop.task_sets(1, 0)
    out = {"speed_plan": {"test80": rsi_loop.score(a.model, "speedplan_test80", test80, 1),
                          "real": rsi_loop.score(a.model, "speedplan_real", real, 4)}}
    out["speed_plan"]["test80_speed"] = rsi_loop.speed("speedplan_test80")
    out["speed_plan"]["real_speed"] = rsi_loop.speed("speedplan_real")
    out["plain"] = {"test80_speed": rsi_loop.speed(f"{a.plain}_test80"), "real_speed": rsi_loop.speed(f"{a.plain}_real")}
    (RUNS / "speed_plan_exp.json").write_text(json.dumps(out, indent=1))
    print("RESULT", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()

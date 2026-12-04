"""Training set for distillation, built with standard data hygiene (diagnosis + fixes: docs/plan/DISTILLATION_FIX.md).

From teacher runs (runs/<name>.jsonl) keep a kernel only if:
  1. the checker passed it (all hidden tests, both shapes, train + eval mode)
  2. it does the work in Triton: coverage >= MIN_COVERAGE when measured, and forward() does not hand the main op back
     to PyTorch (conv / linear / matmul calls)
  3. it is not a duplicate (same code after removing comments and spaces) and its task has < MAX_PER_TASK kept
  4. it fits the training context (checked in distill.train; longer ones are skipped, never cut)
Split: whole OPERATIONS of the synthetic set are held out as validation (every shape variant of an op goes to the
same side), so validation measures new ops, not new shapes of seen ops. Level 1 is never used here.
Every decision is counted in a dataset card (runs/ds_<name>_card.json).

  python -m kernel_agent.dataset --name v2 --sources teacher_glm_synth,teacher_glm_l2,teacher_glm_l3 --max-l23 0.3
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import tokenize
from collections import Counter

from kernel_agent.loop import ROOT, RUNS

MIN_COVERAGE = 0.8
MAX_PER_TASK = 3
VAL_FRACTION = 0.15
HANDS_BACK = re.compile(r"F\.conv|nn\.Conv|F\.linear|torch\.matmul|torch\.mm\(|torch\.bmm|self\.(conv|linear|fc)\w*\(|\s@\s")


def _norm(code: str) -> str:
    try:
        toks = [t.string for t in tokenize.generate_tokens(io.StringIO(code).readline)
                if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)]
        return " ".join(toks)
    except Exception:
        return re.sub(r"\s+", " ", code)


def _forward_body(code: str) -> str:
    m = re.search(r"class ModelNew.*?def forward\(.*?\):(.*?)(?=\n    def |\nclass |\Z)", code, flags=re.S)
    return m.group(1) if m else code


def _op(task: str) -> str:
    """synthetic task 'L0_12_Mish_v1' -> 'Mish' (shape variants share the op)"""
    rest = task.split("_", 2)[2] if task.startswith("L0_") else task
    return re.split(r"_v\d|_dim\d", rest)[0]


def build(name: str, sources: list[str], max_l23: float, seed: int = 0, val_ops: set[str] | None = None,
          max_per_task: int = MAX_PER_TASK) -> dict:
    """val_ops: hold out exactly these synthetic ops (e.g. v2's, so later datasets share one validation set)."""
    rng = random.Random(seed)
    card = Counter()
    kept, seen = {}, set()
    for src in sources:
        f = RUNS / f"{src}.jsonl"
        if not f.exists():
            card[f"missing_source:{src}"] += 1
            continue
        for l in f.read_text().splitlines():
            r = json.loads(l)
            res = r.get("result") or {}
            if not r.get("code_file"):
                continue
            card["candidates"] += 1
            if not res.get("correct"):
                card["drop_not_correct"] += 1; continue
            code = (ROOT / r["code_file"]).read_text()
            cov = res.get("coverage")
            if cov is not None and cov < MIN_COVERAGE:
                card["drop_low_coverage"] += 1; continue
            if HANDS_BACK.search(_forward_body(code)):
                card["drop_hands_back_to_pytorch"] += 1; continue
            h = hashlib.sha1(_norm(code).encode()).hexdigest()
            if h in seen:
                card["drop_duplicate"] += 1; continue
            lst = kept.setdefault(r["task"], [])
            if len(lst) >= max_per_task:
                card["drop_task_full"] += 1; continue
            seen.add(h); lst.append({"task": r["task"], "code": code, "source": src})
    synth_ops = sorted({_op(t) for t in kept if t.startswith("L0_")})
    rng.shuffle(synth_ops)
    if val_ops is None:
        val_ops = set(synth_ops[:max(1, round(VAL_FRACTION * len(synth_ops)))]) if synth_ops else set()
    train, val, l23 = [], [], []
    for t, exs in kept.items():
        if t.startswith("L0_"):
            (val if _op(t) in val_ops else train).extend(exs)
        else:
            l23.extend(exs)
    if train and max_l23 < 1:                           # mixture: cap the share of fused level-2/3 examples
        cap = int(max_l23 / (1 - max_l23) * len(train))
        rng.shuffle(l23); card["drop_l23_over_mixture_cap"] += max(0, len(l23) - cap); l23 = l23[:cap]
    train += l23
    rng.shuffle(train)
    for split, rows in (("train", train), ("val", val)):
        (RUNS / f"ds_{name}_{split}.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    out = dict(card, train=len(train), val=len(val), train_tasks=len({x["task"] for x in train}),
               val_ops=sorted(val_ops), l23_in_train=len(l23),
               filters={"min_coverage": MIN_COVERAGE, "max_per_task": max_per_task, "val_fraction": VAL_FRACTION,
                        "max_l23_share": max_l23}, sources=sources)
    (RUNS / f"ds_{name}_card.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--max-l23", type=float, default=0.3)
    a = ap.parse_args()
    build(a.name, a.sources.split(","), a.max_l23)

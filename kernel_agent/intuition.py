"""Idea 11 (intuition), step 1: can a cheap model guess which kernel is FASTER before it is run?

Data: every checker-correct kernel we logged with a measured speed (speedup vs eager PyTorch).
Question per task: given two correct kernels for the same task, which one is faster? (pairs closer than 5% = ties,
left out: the shared GPU's timing noise is about that size.)
Split: by TASK (whole tasks held out), and level-1 tasks are never used for training (they are our test set);
level-1 results are reported separately as an extra check.
Models: random (50%), two simple rules (shorter code wins; fewer kernel launches wins), and a gradient-boosted model
on features read from the code text (no running needed).
Usefulness: for each held-out task, pick the kernel the model ranks first; report its speed as a share of the best
kernel's speed (1.0 = always picked the fastest), vs picking at random.

Runs on CPU with the system Python (numpy + scikit-learn):  python -m kernel_agent.intuition
"""
from __future__ import annotations

import glob
import itertools
import json
import math
import random
import re

from kernel_agent.loop import ROOT, RUNS

TIE = 1.05


def features(code: str) -> list[float]:
    f = {
        "chars": len(code), "lines": code.count("\n"),
        "jit": len(re.findall(r"@triton\.jit", code)), "autotune": int("triton.autotune" in code),
        "dot": code.count("tl.dot"), "loads": code.count("tl.load"), "stores": code.count("tl.store"),
        "for": len(re.findall(r"\bfor\b", code)), "range": code.count("tl.range") + code.count("tl.static_range"),
        "mask": code.count("mask"), "where": code.count("tl.where"), "reduce": len(re.findall(r"tl\.(sum|max|min)\(", code)),
        "exp": code.count("tl.exp"), "atomic": code.count("tl.atomic"), "program_id": code.count("tl.program_id"),
        "launch": len(re.findall(r"\]\(", code)), "torch_calls_fwd": len(re.findall(r"torch\.\w+\(", code)),
        "contig": code.count(".contiguous()"), "empty": code.count("torch.empty"), "num_warps": code.count("num_warps"),
        "num_stages": code.count("num_stages"), "constexpr": code.count("tl.constexpr"),
    }
    blocks = [int(x) for x in re.findall(r"BLOCK\w*\s*=\s*(\d+)", code)]
    warps = [int(x) for x in re.findall(r"num_warps\s*=\s*(\d+)", code)]
    f["block_max"] = math.log2(max(blocks)) if blocks else 0
    f["block_n"] = len(blocks)
    f["warps_max"] = max(warps) if warps else 0
    return list(f.values())


def load() -> dict[str, list[tuple[str, float]]]:
    by_task: dict[str, dict[str, float]] = {}
    for fn in glob.glob(str(RUNS / "*.jsonl")):
        for l in open(fn):
            try:
                r = json.loads(l)
            except Exception:
                continue
            res = r.get("result") or {}
            if not (res.get("correct") and res.get("speedup_eager") and r.get("code_file")):
                continue
            try:
                code = (ROOT / r["code_file"]).read_text()
            except FileNotFoundError:
                continue
            tid = r.get("tid") or r.get("task", "").split("_")[0]
            by_task.setdefault(str(tid), {})[code] = res["speedup_eager"]   # same code twice -> one entry
    return {t: list(v.items()) for t, v in by_task.items() if len(v) >= 2}


def pairs(tasks, data):
    X, y = [], []
    for t in tasks:
        for (a, sa), (b, sb) in itertools.combinations(data[t], 2):
            if max(sa, sb) / min(sa, sb) < TIE:
                continue
            fa, fb = features(a), features(b)
            X.append([u - v for u, v in zip(fa, fb)]); y.append(int(sa > sb))
            X.append([v - u for u, v in zip(fa, fb)]); y.append(int(sb > sa))
    return X, y


def main():
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier
    data = load()
    is_l1 = lambda t: not t.startswith("L")
    train_pool = sorted(t for t in data if not is_l1(t))
    random.Random(0).shuffle(train_pool)
    cut = int(0.8 * len(train_pool))
    tr, te, l1 = train_pool[:cut], train_pool[cut:], sorted(t for t in data if is_l1(t))
    Xtr, ytr = pairs(tr, data)
    model = GradientBoostingClassifier(random_state=0).fit(np.array(Xtr), np.array(ytr))

    def task_acc(tasks, rule=None):
        """accuracy per task (each task weighs the same; tasks with many kernels do not dominate)"""
        out = []
        for t in tasks:
            X, y = pairs([t], data)
            if not X:
                continue
            if rule is None:
                pred = model.predict(np.array(X))
                out.append(float((pred == np.array(y)).mean()))
            else:
                hits = [(row[rule[0]] * rule[1] > 0) == bool(lab) for row, lab in zip(X, y) if row[rule[0]] != 0]
                if hits:
                    out.append(float(np.mean(hits)))
        return out

    def boot(v):
        rng = np.random.default_rng(0)
        m = [np.mean(rng.choice(v, len(v))) for _ in range(2000)]
        return [round(float(np.mean(v)), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]

    def evaluate(tasks):
        X, y = pairs(tasks, data)
        if not X:
            return {}
        acc = float((model.predict(np.array(X)) == np.array(y)).mean())
        # simple rules, BOTH directions (feature 0 = chars, 15 = launches); a rule below 50% reversed is above 50%
        rules = {"longer_code_wins": (0, 1), "shorter_code_wins": (0, -1),
                 "more_launches_wins": (15, 1), "fewer_launches_wins": (15, -1)}
        per_task = {"model": boot(task_acc(tasks))} | {k: boot(task_acc(tasks, r)) for k, r in rules.items()}
        shorter = float(np.mean([(row[0] < 0) == bool(lab) for row, lab in zip(X, y) if row[0] != 0]))
        fewer = float(np.mean([(row[15] < 0) == bool(lab) for row, lab in zip(X, y) if row[15] != 0]))
        picked, rand = [], []
        for t in tasks:
            ks = data[t]
            best = max(s for _, s in ks)
            score = [sum(model.predict_proba(np.array([[u - v for u, v in zip(features(a), features(b))]]))[0][1]
                         for b, _ in ks if b is not a) for a, _ in ks]
            picked.append(ks[int(np.argmax(score))][1] / best)
            rand.append(np.mean([s for _, s in ks]) / best)
        return {"tasks": len(tasks), "pairs": len(X) // 2,
                "per_task_accuracy_mean_and_95ci": per_task, "model_pair_accuracy": round(acc, 3),
                "rule_shorter_code": round(shorter, 3), "rule_fewer_launches": round(fewer, 3), "random": 0.5,
                "pick_top1_speed_vs_best": round(float(np.mean(picked)), 3),
                "random_pick_speed_vs_best": round(float(np.mean(rand)), 3)}

    out = {"kernels": sum(len(v) for v in data.values()), "tasks_with_2plus": len(data),
           "train_tasks": len(tr), "train_pairs": len(Xtr) // 2,
           "held_out_tasks_L0_L2_L3": evaluate(te), "level1_tasks_never_trained_on": evaluate(l1)}
    (RUNS / "intuition_report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

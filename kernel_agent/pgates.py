"""Principle gates: Vedic principles as LEARNING RULES in the self-improvement loop (not prompt text).
Design and pre-registered tests: docs/plan/PRINCIPLE_GATES.md.

Every arm starts from the same student and the same round pool (step B: the student's own attempts on level 2,
the teacher's fixes, the checker's verdict on each). Arms differ only in what is absorbed and how:
  G0  absorb every teacher fix, verified or not               (no discrimination)
  V   viveka: only checker-verified fixes, shown as process   (own mistake + feedback -> fix)
  K-  verified fixes, shown as final answers only             (no karma yoga: the fruit without the work)
  S   samatvam: V, with failures-fixed and successes weighted equally
  A   abhyasa/vairagya: new = old + a * (V - old), a in {0.5, 1.5} (a = 1 is V itself)

  python -m kernel_agent.pgates pool  --round 1
  python -m kernel_agent.pgates train --round 1 --init runs/student_C_L23 --base <qwen dir> --seeds 0,1
  python -m kernel_agent.pgates eval  --round 1 --k 8
  python -m kernel_agent.pgates run   ...   (train -> score -> drop weights, one model at a time; low disk)
  python -m kernel_agent.pgates analyze --round 1
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import math
import random
import statistics
from concurrent.futures import ThreadPoolExecutor

import torch

from kernel_agent import distill, prompts
from kernel_agent.loop import ROOT, RUNS, _log, run_checker
from kernel_agent.tasks import EVAL_TASKS, get_task

ARMS = ["G0", "V", "K-", "S"]
ALPHAS = [0.5, 1.5]
STAGE_SCORE = {"no_code": 0, "compile_error": 1, "banned_code": 1, "no_triton_kernel": 1,
               "runtime_error": 2, "timeout": 2, "checker_error": 2, "wrong_output": 3}


def _read(rel):
    return (ROOT / rel).read_text() if rel else None


def pool_repair() -> dict:
    """KA_PG_POOL=repair (6 Dec): the larger pool of this week. Student successes = the correct STaR samples
    (star_r1_samples, the student's own kernels); fixes = the teacher's repairs of the student's failures
    (repair_r1: correct -> verified, checked and wrong -> rejected). The old round-1 pool had 0 student successes,
    which made arm S identical to arm V."""
    star = [json.loads(l) for l in (RUNS / "star_r1_samples.jsonl").read_text().splitlines() if l.strip()]
    rep = [json.loads(l) for l in (RUNS / "repair_r1.jsonl").read_text().splitlines() if l.strip()]
    out = {"success": [], "verified": [], "rejected": []}
    for r in star:
        if r["result"].get("correct") and r.get("code_file"):
            out["success"].append({"task": r["task"], "code": _read(r["code_file"])})
    for r in rep:
        if "result" not in r or not r.get("code_file"):     # llm_error / no code: not a fix
            continue
        ex = {"task": r["task"], "prev_code": _read(r["prev_code_file"]), "feedback": r.get("feedback", ""),
              "code": _read(r["code_file"])}
        out["verified" if r["result"].get("correct") else "rejected"].append(ex)
    n = {k: len(v) for k, v in out.items()}
    n["faked_fix_rate"] = round(n["rejected"] / max(1, n["rejected"] + n["verified"]), 3)
    (RUNS / f"{PG}_pool.json").write_text(json.dumps(n, indent=1))
    print("pool:", n)
    return out


def pool(rnd: int) -> dict:
    """Everything round `rnd` produced, grouped: student successes, verified fixes, rejected (fake) fixes."""
    if os.environ.get("KA_PG_POOL") == "repair":
        return pool_repair()
    rows = [json.loads(l) for l in (RUNS / f"correct_r{rnd}.jsonl").read_text().splitlines() if l.strip()]
    student = {(r["task"], r["seed"]): r for r in rows if r.get("who") == "student"}
    out = {"success": [], "verified": [], "rejected": []}
    for r in rows:
        s = student.get((r["task"], r["seed"]))
        if r.get("who") == "student" and r["result"].get("correct"):
            out["success"].append({"task": r["task"], "code": _read(r["code_file"])})
        elif r.get("who") == "teacher" and str(r.get("code_file")).endswith("__teacher_fix.py") and s:
            ex = {"task": r["task"], "prev_code": _read(s.get("code_file")) or "(no code was written)",
                  "feedback": s["result"].get("feedback", ""), "code": _read(r["code_file"])}
            out["verified" if r["result"].get("correct") else "rejected"].append(ex)
    n = {k: len(v) for k, v in out.items()}
    n["faked_fix_rate"] = round(n["rejected"] / max(1, n["rejected"] + n["verified"]), 3)
    (RUNS / f"{PG}_r{rnd}_pool.json").write_text(json.dumps(n, indent=1))
    print("pool:", n)
    return out


# run-name prefix: a new tag gives a clean run (the resume logic reuses any model folder or score log with the same
# name; on 6 Dec the fixed-trainer rerun silently reused the broken-trainer files of 1 Dec under "pg")
PG = os.environ.get("KA_PG_TAG", "pg")


def arm_data(arm: str, p: dict, seed: int) -> list[dict]:
    rng = random.Random(seed)
    if arm == "G0":
        return p["success"] + p["verified"] + p["rejected"]
    if arm == "V":
        return p["success"] + p["verified"]
    if arm == "K-":
        return p["success"] + [{"task": x["task"], "code": x["code"]} for x in p["verified"]]
    if arm == "S":                                  # equal weight: upsample the smaller side to the larger
        a, b = p["success"], p["verified"]
        if a and b:
            small, big = (a, b) if len(a) < len(b) else (b, a)
            small = [rng.choice(small) for _ in range(len(big))]
            return small + big
        return a + b
    raise ValueError(arm)


def _dir(rnd, arm, seed):
    return RUNS / f"{PG}_r{rnd}_{arm.replace('-', 'm')}_s{seed}"


def train_all(rnd: int, init: str, base: str, seeds: list[int]):
    p = pool(rnd)
    for seed, arm in itertools.product(seeds, ARMS):
        out = _dir(rnd, arm, seed)
        if (out / "train_log.json").exists():
            continue
        f = RUNS / f"{PG}_r{rnd}_{arm.replace('-', 'm')}_s{seed}.jsonl"
        f.write_text("\n".join(json.dumps(x) for x in arm_data(arm, p, seed)) + "\n")
        distill.train("C", base, out, seed=seed, init=init, extra=[str(f)])
    for seed, a in itertools.product(seeds, ALPHAS):     # arm A: push the V update by a (no training)
        merge(init, _dir(rnd, "V", seed), _dir(rnd, f"A{a}", seed), a)


def _drop_weights(d):
    """The shared HPC disk is nearly full: once a model is scored, keep its logs, drop its weights."""
    for f in d.glob("*.safetensors"):
        f.unlink()


def run_all(rnd: int, init: str, base: str, seeds: list[int], k: int):
    """train -> score -> drop weights, one model at a time (peak disk ~3 models instead of 14).
    V's weights are kept: the A arm is built from them, and V starts the next round."""
    p = pool(rnd)
    evaluate(init, f"{PG}_r{rnd}_eval_base", k)
    for seed in seeds:
        for arm in ["V"] + [a for a in ARMS if a != "V"]:
            out = _dir(rnd, arm, seed)
            if not (out / "train_log.json").exists():
                f = RUNS / f"{PG}_r{rnd}_{arm.replace('-', 'm')}_s{seed}.jsonl"
                f.write_text("\n".join(json.dumps(x) for x in arm_data(arm, p, seed)) + "\n")
                distill.train("C", base, out, seed=seed, init=init, extra=[str(f)])
            evaluate(out, f"{PG}_r{rnd}_eval_{arm.replace('-', 'm')}_s{seed}", k)
            if arm == "V":
                for a in ALPHAS:
                    m = _dir(rnd, f"A{a}", seed)
                    done = RUNS / f"{PG}_r{rnd}_eval_A{a}_s{seed}.jsonl"
                    if done.exists() and len(done.read_text().splitlines()) >= k * len(EVAL_TASKS):
                        continue                         # already scored (its weights may be gone: full disk)
                    merge(init, out, m, a)
                    evaluate(m, f"{PG}_r{rnd}_eval_A{a}_s{seed}", k)
                    _drop_weights(m)
            else:
                _drop_weights(out)


def evaluate_ids(model_dir, name: str, tids: list[str], k: int):
    """evaluate() on any task list (e.g. the 80 held-out level-1 tasks, the 14 real-model tasks)."""
    return evaluate(model_dir, name, k, tids)


def merge(init: str, new, out, a: float):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if (out / "config.json").exists() and any(out.glob("*.safetensors")):
        return
    old = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32)
    m = AutoModelForCausalLM.from_pretrained(new, dtype=torch.float32)
    sd_old = old.state_dict()
    with torch.no_grad():
        for k, v in m.state_dict().items():
            v.copy_(sd_old[k] + a * (v - sd_old[k]))
    m.to(torch.bfloat16).save_pretrained(out)
    AutoTokenizer.from_pretrained(new).save_pretrained(out)
    print(f"merged a={a} -> {out}")


def evaluate(model_dir, name: str, k: int, tids: list[str] | None = None):
    """k one-try samples per validation task (or per task in `tids`), fixed seeds (same for every arm),
    correctness-only checker."""
    tids = tids or EVAL_TASKS
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log_path = RUNS / f"{name}.jsonl"
    if log_path.exists() and len(log_path.read_text().splitlines()) >= k * len(tids):
        return                                          # already scored (resume after a stop)
    log_path.unlink(missing_ok=True)
    code_dir = RUNS / name; code_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model_dir, tuple):                    # (model, tokenizer) already in memory (distill train-eval)
        model, tok = model_dir
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    cache = RUNS / "baseline_cache.json"

    def check(tid, task, i, text):
        code = prompts.extract_code(text)
        path = code_dir / f"{task.name}__k{i}.py"
        if code is None:
            res = {"stage": "no_code", "correct": False}
        else:
            path.write_text(code)
            res = run_checker(tid, path, cache, timing=False)
        return dict(experiment=name, task=task.name, tid=tid, sample=i, result=res,
                    code_file=str(path.relative_to(ROOT)) if code else None)

    with ThreadPoolExecutor(4) as pool_:
        futs = []
        for j, tid in enumerate(tids):
            task = get_task(tid)
            text = tok.apply_chat_template(distill._messages(task.name), tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            torch.manual_seed(1000 + j)
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=2048, do_sample=True, temperature=0.7, top_p=0.95,
                                     num_return_sequences=k, pad_token_id=tok.eos_token_id)
            for i in range(k):
                futs.append(pool_.submit(check, tid, task, i, tok.decode(gen[i, ids.shape[1]:],
                                                                         skip_special_tokens=True)))
        rows = [f.result() for f in futs]
    del model; torch.cuda.empty_cache()
    # out-of-memory from 4 parallel checks next to the loaded model: re-check those samples one at a time with
    # the GPU free, so every round is scored on the same tasks (otherwise rounds drop different samples)
    for n, r in enumerate(rows):
        if r["result"].get("infra") and r["code_file"]:
            res = run_checker(r["tid"], ROOT / r["code_file"], cache, timing=False)
            rows[n] = {**r, "result": res, "rechecked_alone": True}
    for r in rows:
        _log(log_path, r)
    print(f"evaluated {name}", flush=True)


def evaluate_retry(model_dir, name: str, k: int, turns: int):
    """Agent mode: like evaluate(), but a failed sample gets the checker's feedback and tries again, up to `turns`
    tries in all (same message format as the agent loop: last attempt + feedback). Turn 1 uses the same seeds as
    evaluate(). This is the model PLUS a tool (the checker), so it is always reported next to the one-try score."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log_path = RUNS / f"{name}.jsonl"
    log_path.unlink(missing_ok=True)
    code_dir = RUNS / name; code_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model_dir, tuple):                    # (model, tokenizer) already in memory (distill train-eval)
        model, tok = model_dir
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    tok.padding_side = "left"
    cache = RUNS / "baseline_cache.json"

    def check(tid, task, i, turn, text):
        code = prompts.extract_code(text)
        path = code_dir / f"{task.name}__k{i}_t{turn}.py"
        if code is None:
            res = {"stage": "no_code", "correct": False,
                   "feedback": "No ```python code block defining `class ModelNew` was found in your reply."}
        else:
            path.write_text(code)
            res = run_checker(tid, path, cache, timing=False)
        _log(log_path, dict(experiment=name, task=task.name, tid=tid, sample=i, turn=turn, result=res,
                            code_file=str(path.relative_to(ROOT)) if code else None))
        return code, res

    with ThreadPoolExecutor(4) as pool_:
        for j, tid in enumerate(EVAL_TASKS):
            task = get_task(tid)
            base_msgs = distill._messages(task.name)
            todo = {i: base_msgs for i in range(k)}         # sample -> messages for its next try
            for turn in range(1, turns + 1):
                if not todo:
                    break
                idx = sorted(todo)
                texts = [tok.apply_chat_template(todo[i], tokenize=False, add_generation_prompt=True) for i in idx]
                torch.manual_seed(1000 + j + 100 * (turn - 1))
                with torch.no_grad():
                    if turn == 1:                            # identical to evaluate(): one prompt, k samples
                        ids = tok(texts[0], return_tensors="pt", add_special_tokens=False).input_ids.cuda()
                        gen = model.generate(ids, max_new_tokens=2048, do_sample=True, temperature=0.7, top_p=0.95,
                                             num_return_sequences=len(idx), pad_token_id=tok.eos_token_id)
                    else:
                        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                        ids = enc.input_ids
                        gen = model.generate(**enc, max_new_tokens=2048, do_sample=True, temperature=0.7,
                                             top_p=0.95, pad_token_id=tok.eos_token_id)
                outs = [tok.decode(gen[n, ids.shape[1]:], skip_special_tokens=True) for n in range(len(idx))]
                futs = {i: pool_.submit(check, tid, task, i, turn, o) for i, o in zip(idx, outs)}
                todo = {}
                for i, f in futs.items():
                    code, res = f.result()
                    if not res.get("correct") and not res.get("infra"):
                        prev = f"```python\n{code.strip()}\n```" if code else outs[idx.index(i)][-4000:]
                        todo[i] = base_msgs + [{"role": "assistant", "content": prev},
                                               prompts.next_turn(res.get("feedback", ""))]
    del model; torch.cuda.empty_cache()
    print(f"evaluated {name} (up to {turns} tries)", flush=True)


def score_retry(name: str, turns: int) -> dict:
    """pass@1 after t tries (t = 1..turns): a sample counts as solved at t if any of its first t tries was correct.
    Samples hit by a shared-GPU out-of-memory are left out."""
    rows = [json.loads(l) for l in (RUNS / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    first_ok, infra = {}, set()
    for r in rows:
        key = (r["tid"], r["sample"])
        if r["result"].get("infra"):
            infra.add(key)
        elif r["result"].get("correct"):
            first_ok[key] = min(first_ok.get(key, 99), r["turn"])
    keys = {(r["tid"], r["sample"]) for r in rows} - infra
    out = {"model": name, "samples": len(keys), "infra_left_out": len(infra)}
    for t in range(1, turns + 1):
        by = {}
        for (tid, s) in keys:
            by.setdefault(tid, []).append(first_ok.get((tid, s), 99) <= t)
        out[f"pass@1_after_{t}_tries"] = round(statistics.mean(sum(v) / len(v) for v in by.values()), 4)
        out[f"tasks_solved_after_{t}"] = sum(any(v) for v in by.values())
    print(json.dumps(out))
    return out


def _models(rnd, seeds):
    out = {"base": [None]}
    for arm in ARMS + [f"A{a}" for a in ALPHAS]:
        out[arm] = seeds
    return out


def eval_all(rnd: int, init: str, seeds: list[int], k: int):
    evaluate(init, f"{PG}_r{rnd}_eval_base", k)
    for arm, ss in _models(rnd, seeds).items():
        for s in ss:
            if arm != "base":
                evaluate(_dir(rnd, arm, s), f"{PG}_r{rnd}_eval_{arm.replace('-', 'm')}_s{s}", k)


def _scores(name):
    """per task: (pass rate, mean stage score)"""
    rows = [json.loads(l) for l in (RUNS / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    by = {}
    for r in rows:
        res = r["result"]
        if res.get("infra"):                            # shared-GPU out-of-memory: not the model's failure
            continue
        by.setdefault(r["tid"], []).append((1.0 if res.get("correct") else 0.0,
                                            4 if res.get("correct") else STAGE_SCORE.get(res.get("stage"), 2)))
    return {t: (statistics.mean(x[0] for x in v), statistics.mean(x[1] for x in v)) for t, v in by.items()}


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct (Chen et al. 2021, HumanEval)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(1 - k / i for i in range(n - c + 1, n + 1))


def score(name: str, k: int = 8) -> dict:
    """One model's validation score: pass@1, pass@k, tasks solved, stage score, infra failures left out."""
    rows = [json.loads(l) for l in (RUNS / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    infra = sum(bool(r["result"].get("infra")) for r in rows)
    by = {}
    for r in rows:
        if not r["result"].get("infra"):
            by.setdefault(r["tid"], []).append(r["result"])
    p1 = statistics.mean(sum(x.get("correct", False) for x in v) / len(v) for v in by.values())
    pk = statistics.mean(pass_at_k(len(v), sum(x.get("correct", False) for x in v), min(k, len(v)))
                         for v in by.values())
    st = statistics.mean(4 if x.get("correct") else STAGE_SCORE.get(x.get("stage"), 2) for v in by.values() for x in v)
    out = {"model": name, "pass@1": round(p1, 4), f"pass@{k}": round(pk, 4),
           "tasks_solved": sum(any(x.get("correct") for x in v) for v in by.values()), "tasks": len(by),
           "stage_score": round(st, 3), "infra_failures_left_out": infra}
    print(json.dumps(out))
    return out


def _perm_p(d: list[float], n: int = 20000) -> float:
    """two-sided paired permutation (sign-flip) test on per-task differences"""
    obs = abs(sum(d)); rng = random.Random(0); hit = 0
    for _ in range(n):
        hit += abs(sum(x if rng.random() < .5 else -x for x in d)) >= obs - 1e-12
    return hit / n


def analyze(rnd: int, seeds: list[int]):
    S = {}
    for arm, ss in _models(rnd, seeds).items():
        per = [_scores(f"{PG}_r{rnd}_eval_base" if arm == "base" else f"{PG}_r{rnd}_eval_{arm.replace('-', 'm')}_s{s}")
               for s in ss]
        S[arm] = {t: (statistics.mean(p[t][0] for p in per), statistics.mean(p[t][1] for p in per)) for t in EVAL_TASKS}
        S[arm + "_seeds"] = per
    lines = ["| arm | pass rate | tasks with >=1 correct | stage score (0-4) |", "|---|---|---|---|"]
    for arm in _models(rnd, seeds):
        v = S[arm]
        solved = statistics.mean(sum(p[t][0] > 0 for t in EVAL_TASKS) for p in S[arm + "_seeds"])
        lines.append(f"| {arm} | {100 * statistics.mean(x[0] for x in v.values()):.1f}% | {solved:.1f} / 20 | "
                     f"{statistics.mean(x[1] for x in v.values()):.2f} |")
    tests = [("V", "G0"), ("V", "K-"), ("S", "V")] + [(f"A{a}", "V") for a in ALPHAS]
    lines += ["", "| comparison | diff in pass rate (points) | p (paired permutation) | diff in stage score | p |",
              "|---|---|---|---|---|"]
    for a, b in tests:
        d0 = [S[a][t][0] - S[b][t][0] for t in EVAL_TASKS]
        d1 = [S[a][t][1] - S[b][t][1] for t in EVAL_TASKS]
        lines.append(f"| {a} vs {b} | {100 * statistics.mean(d0):+.1f} | {_perm_p(d0):.3f} | "
                     f"{statistics.mean(d1):+.2f} | {_perm_p(d1):.3f} |")
    # sample size: noise between training seeds of the same arm vs. the spread of task-level differences
    lines += ["", "Sample size for 80% power, alpha 0.05, to detect a 5-point change in pass rate:"]
    if len(seeds) >= 2:
        seed_var = statistics.mean(statistics.pvariance([S[arm + "_seeds"][i][t][0] for i in range(len(seeds))])
                                   for arm in ARMS for t in EVAL_TASKS) * len(seeds) / (len(seeds) - 1)
        diffs = [S["V"][t][0] - S["G0"][t][0] for t in EVAL_TASKS]
        tot_var = statistics.variance(diffs)                     # per-task diff variance with len(seeds) seeds
        task_var = max(0.0, tot_var - 2 * seed_var / len(seeds))  # part that more seeds cannot remove
        for m in (2, 4, 8):
            sd = math.sqrt(task_var + 2 * seed_var / m)
            n_tasks = math.ceil(((1.96 + 0.84) * sd / 0.05) ** 2)
            lines.append(f"- {m} training seeds: per-task SD of the difference {sd:.3f} -> about {n_tasks} tasks "
                         f"needed (we have 20 validation tasks)")
        lines.append(f"- seed-to-seed variance per task {seed_var:.4f}; task-by-arm variance {task_var:.4f}")
    report = "\n".join(lines)
    (RUNS / f"{PG}_r{rnd}_report.md").write_text(report + "\n")
    print(report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pool", "train", "eval", "run", "analyze", "score", "eval-one", "eval-retry"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--init", default=str(RUNS / "student_C_L23"))
    ap.add_argument("--base", default="")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--model", default=None, help="eval-one: model folder")
    ap.add_argument("--name", default=None, help="eval-one / score: result name under runs/")
    ap.add_argument("--turns", type=int, default=4, help="eval-retry: tries per sample")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.cmd == "pool":
        pool(a.round)
    elif a.cmd == "train":
        train_all(a.round, a.init, a.base, seeds)
    elif a.cmd == "eval":
        eval_all(a.round, a.init, seeds, a.k)
    elif a.cmd == "eval-one":
        evaluate(a.model, a.name, a.k); score(a.name, a.k)
    elif a.cmd == "eval-retry":
        evaluate_retry(a.model, a.name, a.k, a.turns); score_retry(a.name, a.turns)
    elif a.cmd == "score":
        score(a.name, a.k)
    elif a.cmd == "run":
        run_all(a.round, a.init, a.base, seeds, a.k)
    else:
        analyze(a.round, seeds)


if __name__ == "__main__":
    main()

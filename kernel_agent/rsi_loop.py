"""Spiral RSI: a verifier-gated self-improvement loop with weight-space extrapolation (the user's idea 4).

Each round, starting from the last ACCEPTED model M_r (no teacher anywhere in the loop):
  1. sample   M_r writes K kernels for each of N training tasks (tasks only; no solutions are given)
  2. verify   the strict checker keeps correct kernels (correctness only; speed enters in a later phase)
  3. train    M' = SFT of M_r on its OWN verified kernels (rarely solved tasks first, at most 2 per task)
  4. push     candidates M_r + a * (M' - M_r), a in ALPHAS (a = 1 is plain self-training, a > 1 pushes further
              along the improvement direction, idea 4), scored on the SELECTION set
  5. gate     accept the best candidate only if it does not score below M_r on the selection set; otherwise
              roll back (ideas 7 / 14). The accepted model starts the next round (recursive).
  6. test     the accepted model is scored on the FINAL TEST sets, never used for any choice. With --official
              (6 Dec, the user's rule: official benchmarks everywhere): OFFICIAL KernelBench level 1 (official
              problems, sizes, prompt, greedy, official eval; numbers for all 100 and for the 80 outside the
              selection set) and our 14 real-model tasks. Without it: our resized level-1 copies (used before
              6 Dec; internal numbers only).
Every round appends one row to runs/rsi_<name>.jsonl (what a live dashboard reads).

Task sets (three-way split, fixed before any run):
  training   synthetic level 0 (minus the validation ops) + level 2 + outside-data references (level 5, the
             reference module only, never its solution)
  selection  the 20 validation tasks (EVAL_TASKS)
  test       the other 80 level-1 tasks + the 14 real-model tasks (level 6)
Limits, stated: one seed per run; the control (same compute on fixed outside data instead of own kernels) is a
separate run with --control; official KernelBench is scored separately and includes the 20 selection tasks.

  KA_MAX_INPUT_ELEMS=536870912 python -m kernel_agent.rsi_loop --init /workspace/models/qwen3-1.7b-triton-grpo-run10 \
      --name spiral1 --rounds 3
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch

from kernel_agent import distill, grpo, pgates, prompts
from kernel_agent.dataset import _op
from kernel_agent.loop import ROOT, RUNS, run_checker
from kernel_agent.star import _val_ops
from kernel_agent.tasks import EVAL_TASKS, all_tasks, train_tasks

ALPHAS = [1.0, 1.5, 2.0]
WORK = RUNS / "rsi"


def l1_clean(tasks):
    """Drop training tasks whose operations all appear in one official level-1 problem (ext_data.contaminated's
    rule). 6 Dec: 48 of 135 synthetic tasks failed it (Square, Reciprocal, Abs, ...), so earlier RSI runs trained
    on near-copies of test problems; level 2 and the outside tasks had none."""
    from kernel_agent.ext_data import ops_of
    l1 = [ops_of(p.read_text()) for p in (ROOT / "kernel_agent" / "kb_level1").glob("*.py")]
    return [t for t in tasks if not any(ops_of(t.prompt_source()) <= o for o in l1)]


def task_sets(n_train: int, seed: int):
    val = _val_ops()
    pool = l1_clean([t for t in all_tasks(0) if _op(t.name) not in val]) + all_tasks(2) + all_tasks(5)
    random.Random(seed).shuffle(pool)
    return pool[:n_train], list(EVAL_TASKS), [t.tid for t in train_tasks()], [t.tid for t in all_tasks(6)]


def _load(path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path); tok.padding_side = "left"
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval(), tok


def sample(model, tok, tasks, k: int, out_dir, seed: int, batch: int = 8) -> list[dict]:
    """K samples per task (temperature 0.7, top-p 0.95, our prompt), checked for correctness."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = RUNS / "baseline_cache_unshared.json"
    jobs = []
    for i in range(0, len(tasks), batch):
        chunk = tasks[i:i + batch]
        txt = [tok.apply_chat_template(distill._messages(t.name), tokenize=False, add_generation_prompt=True) for t in chunk]
        enc = tok(txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(seed * 100000 + i)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=3072, do_sample=True, temperature=0.7, top_p=0.95,
                                 num_return_sequences=k, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
        texts = [x.split(tok.eos_token)[0].replace(tok.pad_token or "\0", "") for x in texts]   # full reply, think tags kept
        for j, text in enumerate(texts):
            jobs.append((chunk[j // k], j % k, text))
        print(f"  sampled {min(i + batch, len(tasks))}/{len(tasks)} tasks", flush=True)

    def check(job):
        t, s, text = job
        code = prompts.extract_code(text)
        if code is None:
            return dict(task=t.name, tid=t.tid, sample=s, correct=False, stage="no_code")
        p = out_dir / f"{t.tid}__{s}.py"; p.write_text(code)
        res = run_checker(t.tid, p, cache, timing=False)
        return dict(task=t.name, tid=t.tid, sample=s, correct=bool(res.get("correct")), stage=res.get("stage"),
                    code_file=str(p.relative_to(ROOT)), response=text)
    with ThreadPoolExecutor(12) as ex:
        return list(ex.map(check, jobs))


def own_data(rows: list[dict], per_task: int = 2, max_solve: float = 1.0) -> list[dict]:
    """Verified own kernels; rarely solved tasks first (they carry the most new skill), at most 2 per task.
    max_solve < 1: only tasks the model solved in at most that share of its samples (hard tasks; easy ones repeat
    what it already writes; spiral2 rounds 1-2 trained on all and held-out accuracy drifted down)."""
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    data = []
    for task, rs in sorted(by.items(), key=lambda kv: sum(r["correct"] for r in kv[1]) / len(kv[1])):
        if sum(r["correct"] for r in rs) / len(rs) > max_solve:
            continue
        seen = set()
        for r in rs:
            if r["correct"] and len(seen) < per_task:
                code = (ROOT / r["code_file"]).read_text()
                if code not in seen:
                    seen.add(code); data.append({"task": task, "code": code, "response": r["response"]})
    return data


def _free():
    """Release the trained model before scoring: the checker's child processes need the GPU memory."""
    import gc
    gc.collect(); torch.cuda.empty_cache()
    print(f"GPU memory held by the loop after freeing: {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)


def push(base_dir, new_model, alpha: float, out_dir):
    """out = base + alpha * (new - base), computed in fp32, saved in bf16."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    new_sd = new_model.state_dict()
    changed, total = 0, 0
    with torch.no_grad():
        for n, p in base.named_parameters():
            d = new_sd[n].detach().float().cpu() - p
            p.add_(alpha * d)
            changed += int((d != 0).sum()); total += d.numel()
    base.to(torch.bfloat16).save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
    return round(changed / total, 4)


def speed(name: str) -> dict:
    """Time every correct held-out kernel of an evaluation (one at a time, timing on): is the model getting faster?"""
    rows = [json.loads(l) for l in (RUNS / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    sp, per = [], defaultdict(list)
    for r_ in rows:
        if r_["result"].get("correct") and r_.get("code_file"):
            res = run_checker(r_["tid"], ROOT / r_["code_file"], RUNS / "baseline_cache_unshared.json", timing=True)
            if res.get("correct") and res.get("speedup_compile"):
                sp.append(res["speedup_compile"]); per[r_["tid"]].append(round(res["speedup_compile"], 4))
    sp.sort()
    return {"timed": len(sp), "median_vs_compile": round(sp[len(sp) // 2], 3) if sp else None,
            "faster_than_compile": sum(x > 1.0 for x in sp), "at_least_1.1x": sum(x >= 1.1 for x in sp),
            "per_task": dict(per)}                      # rounds are compared on tasks correct in both (paired)


KB = pathlib.Path(os.environ.get("KA_KB", "/workspace/KernelBench"))
KB_ENV = dict(os.environ, PYTHONPATH=f"{KB / 'src'}:{ROOT}:{os.environ.get('PYTHONPATH', '')}")


def official_score(run: str, sel_ids: list[str]) -> dict:
    """Official KernelBench level-1 numbers of one generated run (protocol: docs/research/2026-12-02-...):
    fast_p vs eager and vs torch.compile, baselines timed on this GPU (kb_baseline.py). Reported for all 100
    problems and for the 80 never used for selection (the 20 selection tasks are level-1 problems)."""
    res = json.loads((KB / "runs" / run / "eval_results.json").read_text())
    out = {}
    for bname, key in (("baseline_time_torch", "eager"), ("baseline_time_torch_compile_inductor_default", "compile")):
        raw = json.loads((KB / "results/timing/H100_SXM_vast" / f"{bname}.json").read_text())["level1"]
        base = {k.split("_")[0]: (v or {}).get("mean") for k, v in raw.items()}
        for subset, ids in (("all100", [str(i) for i in range(1, 101)]),
                            ("held80", [str(i) for i in range(1, 101) if str(i) not in sel_ids])):
            sp = []
            for pid in ids:
                x = (res.get(pid) or [{}])[0]
                if x.get("correctness") and base.get(pid):
                    sp.append(base[pid] / x["runtime"])
            n = len(ids)
            out.setdefault(subset, {})["fast_0"] = round(sum(1 for pid in ids if (res.get(pid) or [{}])[0].get("correctness")) / n, 4)
            out[subset][f"fast_1_{key}"] = round(sum(x > 1 for x in sp) / n, 4)
            out[subset][f"fast_1.5_{key}"] = round(sum(x > 1.5 for x in sp) / n, 4)
            out[subset][f"median_speedup_{key}"] = round(sorted(sp)[len(sp) // 2], 3) if sp else None
    out["per_problem"] = {pid: [(v or [{}])[0].get("correctness", False), (v or [{}])[0].get("runtime")]
                          for pid, v in res.items()}
    return out


def official(model_dir, run: str, sel_ids: list[str]) -> dict:
    """Official KernelBench level 1 for one model: official prompt, greedy, official extraction (kb_generate),
    then KernelBench's own eval_from_generations (fp32, tolerance 1e-4, 5 correctness and 100 timing trials)."""
    import subprocess, sys
    if not (KB / "runs" / run / "eval_results.json").exists():
        subprocess.run([sys.executable, "-m", "kernel_agent.kb_generate", "--model", str(model_dir), "--name", run,
                        "--kb", str(KB), "--level", "1"], check=True, env=KB_ENV, cwd=ROOT)
        subprocess.run([sys.executable, "scripts/eval_from_generations.py", f"run_name={run}", "dataset_src=local",
                        "level=1", "backend=triton", "precision=fp32", "gpu=H100", 'gpu_arch=["Hopper"]',
                        "num_gpu_devices=1", "timeout=300"], check=True, env=KB_ENV, cwd=KB)
    return official_score(run, sel_ids)


def score(model_dir, name: str, tids: list[str], k: int) -> float:
    pgates.evaluate_ids(model_dir, name, tids, k)
    return pgates.score(name, k)["pass@1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=256)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--k-test", type=int, default=2, help="samples per task on the 80 test tasks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grpo-steps", type=int, default=0,
                    help="> 0: the round trains with GRPO (correct first, then faster; grpo.py) instead of SFT on own kernels")
    ap.add_argument("--alphas", default="1.0,1.5,2.0")
    ap.add_argument("--official", action="store_true", help="held-out test = official KernelBench level 1 each round")
    ap.add_argument("--official-r0", default=None, help="existing official run of the starting model (e.g. grpo10_l1)")
    ap.add_argument("--max-solve", type=float, default=1.0, help="train only on tasks solved in <= this share")
    ap.add_argument("--control", action="store_true", help="train on fixed outside data instead of own kernels")
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    log = RUNS / f"rsi_{a.name}.jsonl"
    train_set, sel, test80, real = task_sets(a.n_train, a.seed)
    alphas = [float(x) for x in a.alphas.split(",")]
    cur = WORK / f"{a.name}_r0"
    if not cur.exists():
        shutil.copytree(a.init, cur)
    if not log.exists():                               # round 0 = the starting model, same measurements
        row = {"round": 0, "accepted": True, "sel": score(cur, f"rsi_{a.name}_r0_sel", sel, a.k),
               "test80": score(cur, f"rsi_{a.name}_r0_test80", test80, a.k_test),
               "real": score(cur, f"rsi_{a.name}_r0_real", real, a.k), "time": time.time()}
        log.write_text(json.dumps(row) + "\n"); print(row, flush=True)
    done = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    if a.official and "kernelbench" not in done[0]:   # round 0 on official KernelBench (same model, same protocol)
        done[0]["kernelbench"] = official(cur, a.official_r0 or f"rsi_{a.name}_r0", sel)
        log.write_text("".join(json.dumps(x) + "\n" for x in done)); print(done[0], flush=True)
    elif not a.official and "test80_speed" not in done[0]:
        done[0]["test80_speed"] = speed(f"rsi_{a.name}_r0_test80")
        log.write_text("".join(json.dumps(x) + "\n" for x in done)); print(done[0], flush=True)
    for row in done[1:]:                               # resume: continue from the last accepted model
        if row.get("accepted"):
            cur = WORK / f"{a.name}_r{row['round']}_a{row['best_alpha']}"
    for r in range(len(done), a.rounds + 1):
        t0 = time.time()
        model, tok = _load(cur)
        if a.grpo_steps:                               # RL round: the model's tries, good and bad, are the signal
            grpo.STEPS = a.grpo_steps
            new_model, info = grpo.train_grpo(model, tok, seed=a.seed + r, phase="speed", name=f"rsi_{a.name}_grpo_r{r}")
            steps = [json.loads(l) for l in (RUNS / f"rsi_{a.name}_grpo_r{r}_steps.jsonl").read_text().splitlines()]
            solved, data = sum(s_["correct_rate"] for s_ in steps) / len(steps), []
            cand = {al: {"dir": WORK / f"{a.name}_r{r}_a{al}"} for al in alphas}
            for al, c in cand.items():
                c["changed"] = push(cur, new_model, al, c["dir"])
            del new_model, model, info; _free()            # the scoring below needs the GPU (6 Dec: 12 of 80 OOM)
        else:
            rows = sample(model, tok, train_set, a.k, WORK / f"{a.name}_samples_r{r}", a.seed + r)
            del model; torch.cuda.empty_cache()
            solved = sum(r_["correct"] for r_ in rows) / len(rows)
            data = own_data(rows, max_solve=a.max_solve)
            if a.control:                                  # same number of examples from fixed outside data
                ext = [json.loads(l) for l in (RUNS / "ext_verified.jsonl").read_text().splitlines()]
                ok = [e for e in ext if e["correct"]]
                random.Random(a.seed + r).shuffle(ok)
                data = [{"task": e["tid"], "code": (ROOT / "kernel_agent/runs/ext_code" / f"{e['tid'][3:]}.py").read_text()}
                        for e in ok[:len(data)]]
            dfile = WORK / f"{a.name}_data_r{r}.jsonl"
            dfile.write_text("\n".join(json.dumps(x) for x in data) + "\n")
            new_model, _ = distill.train("B", str(cur), WORK / f"{a.name}_sft_r{r}", seed=a.seed + r,
                                         epochs_override=1, data_file=str(dfile), save=False)
            cand = {al: {"dir": WORK / f"{a.name}_r{r}_a{al}"} for al in alphas}
            for al, c in cand.items():
                c["changed"] = push(cur, new_model, al, c["dir"])
            del new_model; _free()
        for al, c in cand.items():
            c["sel"] = score(c["dir"], f"rsi_{a.name}_r{r}_a{al}_sel", sel, a.k)
        prev = json.loads(log.read_text().splitlines()[-1])
        best = max(cand, key=lambda al: cand[al]["sel"])
        accepted = cand[best]["sel"] >= prev["sel"] if prev.get("accepted") else True
        row = {"round": r, "train_solved_rate": round(solved, 4), "own_examples": len(data), "control": a.control,
               "alphas": {str(al): {"sel": c["sel"], "changed": c["changed"]} for al, c in cand.items()},
               "best_alpha": best, "accepted": accepted, "minutes": round((time.time() - t0) / 60, 1)}
        if accepted:
            cur = cand[best]["dir"]
            row["sel"] = cand[best]["sel"]
            if a.official:
                row["kernelbench"] = official(cur, f"rsi_{a.name}_r{r}", sel)
            else:
                row["test80"] = score(cur, f"rsi_{a.name}_r{r}_test80", test80, a.k_test)
                row["test80_speed"] = speed(f"rsi_{a.name}_r{r}_test80")
            row["real"] = score(cur, f"rsi_{a.name}_r{r}_real", real, a.k)
        else:
            row["sel"], row["test80"], row["real"] = prev["sel"], prev.get("test80"), prev.get("real")
            row["kernelbench"] = prev.get("kernelbench")
        for al, c in cand.items():                     # keep only the model that continues
            if c["dir"] != cur:
                shutil.rmtree(c["dir"], ignore_errors=True)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)


if __name__ == "__main__":
    main()

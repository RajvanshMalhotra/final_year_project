"""Outcome-conditioned activation steering (user's idea, 6 Dec: "transpose the vector directions").

Map where the model's internal state sits when it writes a kernel that CRASHES, gives WRONG numbers, is CORRECT but
slow, or is CORRECT and fast; then push its state along the transition it needs (crash -> correct, wrong -> correct,
slow -> fast) while it writes. Speed beyond that is left to RSI / GRPO. Related methods: ActAdd (Turner 2023),
representation engineering (Zou 2023), contrastive activation addition (Rimsky 2024), conditional steering (CAST,
Lee 2024). New here: transitions chosen by the verified OUTCOME of a kernel-writing loop.

Data (training tasks only, no KernelBench): the speed-DPO search of the round-0 model (96 tasks, 488 kernels) builds
the directions; its held-out set (40 OTHER tasks, 160 kernels) is the test.
  map    hidden states (layers 8/14/20) of prompt + kernel, teacher-forced: mean over the kernel tokens, and the last
         prompt token (the state BEFORE writing)
  gate1  do the outcome clouds separate on held-out TASKS? logistic probe trained on the search set, scored on the
         held-out set vs the majority-class baseline (kernel states); and does the state before writing predict
         whether a task gets solved (task level)?
  gate2  steer: add alpha * (mean_correct - mean_failed) at one layer to every position while generating, held-out
         tasks, k samples, alpha in {0, 0.5, 1, 2}; metric = correct share (checker). Directions + alpha picked here
         only; official tests come after, only if gate 2 passes.

  python -m kernel_agent.steer map  --model <dir>
  python -m kernel_agent.steer gate1
  python -m kernel_agent.steer gate2 --model <dir> --layer 14
"""
from __future__ import annotations

import argparse
import json
import pathlib

import torch

from kernel_agent import distill
from kernel_agent.loop import ROOT, RUNS

OUT = RUNS / "steer"
SETS = {"search": RUNS / "sdpo/sdpo1_search.jsonl", "held": RUNS / "sdpo/sdpo1_held_before.jsonl"}
LAYERS = (8, 14, 20)   # map: 8 is inside the band (6-11) where the layer scan found the correctness signal


def label(r) -> str | None:
    if r.get("correct"):
        return "correct"
    return {"runtime_error": "crash", "compile_error": "crash", "wrong_output": "wrong"}.get(r.get("stage"))


def _load(model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    return model, tok


def map_states(model_dir):
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = _load(model_dir)
    for name, path in SETS.items():
        rows, feats = [], {f"ans{L}": [] for L in LAYERS} | {f"pre{L}": [] for L in LAYERS}
        for l in path.read_text().splitlines():
            r = json.loads(l)
            lab = label(r)
            if lab is None or not r.get("code_file") or not (ROOT / r["code_file"]).exists():
                continue
            enc = distill._encode(tok, r["task"], (ROOT / r["code_file"]).read_text())
            if enc is None:
                continue
            ids, labels = enc
            n_prompt = int((labels == -100).sum())
            with torch.no_grad():
                hs = model(input_ids=ids[None].cuda(), output_hidden_states=True).hidden_states
            for L in LAYERS:
                h = hs[L][0].float()
                feats[f"ans{L}"].append(h[n_prompt:].mean(0).cpu())
                feats[f"pre{L}"].append(h[n_prompt - 1].cpu())
            rows.append({"task": r["task"], "label": lab, "speedup": r.get("speedup_compile")})
        torch.save({"rows": rows, **{k: torch.stack(v) for k, v in feats.items()}}, OUT / f"{name}.pt")
        print(name, len(rows), {lab: sum(x["label"] == lab for x in rows) for lab in ("crash", "wrong", "correct")},
              flush=True)


def _probe(Xtr, ytr, Xte, yte, classes, steps=400):
    """Multinomial logistic regression (torch, standardised features, L2), trained on train, scored on test."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], len(classes), requires_grad=True)
    b = torch.zeros(len(classes), requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr) + 1e-2 * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return float(((Xte @ W + b).argmax(1) == yte).float().mean())


def gate1():
    s, h = torch.load(OUT / "search.pt"), torch.load(OUT / "held.pt")
    classes = ["crash", "wrong", "correct"]
    ytr = torch.tensor([classes.index(x["label"]) for x in s["rows"]])
    yte = torch.tensor([classes.index(x["label"]) for x in h["rows"]])
    majority = float((yte == torch.bincount(ytr).argmax()).float().mean())
    res = {"held_kernels": len(yte), "majority_baseline": round(majority, 3)}
    for L in LAYERS:
        res[f"kernel_state_L{L}"] = round(_probe(s[f"ans{L}"], ytr, h[f"ans{L}"], yte, classes), 3)
    # before writing: one state per task; target = task solved by at least one of its samples
    def per_task(d, L):
        tasks = {}
        for i, x in enumerate(d["rows"]):
            t = tasks.setdefault(x["task"], {"x": d[f"pre{L}"][i], "solved": 0})
            t["solved"] |= x["label"] == "correct"
        return torch.stack([v["x"] for v in tasks.values()]), torch.tensor([int(v["solved"]) for v in tasks.values()])
    for L in LAYERS:
        Xa, ya = per_task(s, L)
        Xb, yb = per_task(h, L)
        res[f"before_writing_task_solved_L{L}"] = round(_probe(Xa, ya, Xb, yb, [0, 1]), 3)
    Xa, ya = per_task(s, 14)
    Xb, yb = per_task(h, 14)
    res["task_majority_baseline"] = round(float((yb == torch.bincount(ya).argmax()).float().mean()), 3)
    res["held_tasks"] = len(yb)
    # transition directions (search set only) and how far apart the clouds are, per layer
    for L in LAYERS:
        X = s[f"ans{L}"]
        lab = [x["label"] for x in s["rows"]]
        m = {c: X[[i for i, v in enumerate(lab) if v == c]].mean(0) for c in classes}
        sp = [x["speedup"] or 0 for x in s["rows"]]
        corr = [i for i, v in enumerate(lab) if v == "correct" and sp[i] > 0]
        med = sorted(sp[i] for i in corr)[len(corr) // 2]
        fast = X[[i for i in corr if sp[i] >= med]].mean(0); slow = X[[i for i in corr if sp[i] < med]].mean(0)
        dirs = {"crash_to_correct": m["correct"] - m["crash"], "wrong_to_correct": m["correct"] - m["wrong"],
                "failed_to_correct": m["correct"] - X[[i for i, v in enumerate(lab) if v != "correct"]].mean(0),
                "slow_to_fast": fast - slow}
        torch.save(dirs, OUT / f"dirs_L{L}.pt")
        res[f"direction_norms_L{L}"] = {k: round(float(v.norm()), 2) for k, v in dirs.items()}
        res[f"mean_state_norm_L{L}"] = round(float(X.norm(dim=1).mean()), 1)
    (OUT / "gate1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def gate2(model_dir, layer, alphas, k, direction, n_tasks=0, tag=""):
    from kernel_agent import expit
    from kernel_agent.tasks import get_task
    model, tok = _load(model_dir)
    tok.padding_side = "left"
    v = torch.load(OUT / f"dirs_L{layer}.pt")[direction].to("cuda", torch.bfloat16)
    held_tasks = sorted({json.loads(l)["task"] for l in SETS["held"].read_text().splitlines()})
    if n_tasks:                                         # v2: more NEW tasks (never used for the directions or gate 1)
        import random
        from kernel_agent import grpo
        from kernel_agent.tasks import all_tasks
        used = {json.loads(l)["task"] for f in SETS.values() for l in f.read_text().splitlines()}
        pool = [t.name for t in grpo.task_pool() if not t.name.startswith("L2_")] + [t.name for t in all_tasks(7)]
        held_tasks = sorted(random.Random(7).sample([t for t in pool if t not in used], n_tasks))
    tasks = [get_task(t) for t in held_tasks]
    state = {"alpha": 0.0}

    def hook(mod, inp, out):
        if state["alpha"] == 0:
            return out
        if isinstance(out, tuple):
            return (out[0] + state["alpha"] * v,) + tuple(out[1:])
        return out + state["alpha"] * v
    handle = model.model.layers[layer - 1].register_forward_hook(hook)   # hidden_states[L] = output of layer L-1
    res = {"layer": layer, "direction": direction, "tasks": len(tasks), "k": k}
    log = OUT / f"gate2{tag}_L{layer}_{direction}.jsonl"
    per_task = {}
    for a in alphas:
        state["alpha"] = a
        rows, _ = expit.search(model, tok, tasks, k, 0, OUT / f"gate2{tag}_L{layer}_{direction}_a{a}", seed=5)
        per_task[a] = {t.name: sum(r["correct"] for r in rows if r["task"] == t.name) for t in tasks}
        n = len(rows); c = sum(r["correct"] for r in rows)
        stages = {}
        for r in rows:
            stages[r.get("stage")] = stages.get(r.get("stage"), 0) + 1
        sp = sorted(r["speedup_compile"] for r in rows if r["correct"] and r.get("speedup_compile"))
        row = {"alpha": a, "samples": n, "correct_share": round(c / n, 4),
               "tasks_solved": len({r["task"] for r in rows if r["correct"]}), "stages": stages,
               "median_speedup_compile": sp[len(sp) // 2] if sp else None}
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("GATE2", json.dumps(row), flush=True)
        res[f"alpha_{a}"] = row
    handle.remove()
    base = per_task.get(0.0)
    if base is not None:                                # paired by task (same seed): sign test vs alpha 0
        from math import comb
        for a in alphas:
            if a == 0:
                continue
            up = sum(per_task[a][t] > base[t] for t in base); dn = sum(per_task[a][t] < base[t] for t in base)
            n = up + dn; kk = max(up, dn)
            p = min(1.0, 2 * sum(comb(n, i) for i in range(kk, n + 1)) / 2 ** n) if n else 1.0
            row = {"paired_vs_alpha0": a, "tasks_better": up, "tasks_worse": dn, "sign_test_p": round(p, 4)}
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print("GATE2", json.dumps(row), flush=True)
    return res


def layerscan(model_dir):
    """User's idea (7 Dec): find WHERE in depth the model encodes "this kernel will be correct (and fast)". For every
    layer: hidden states (mean over the kernel tokens, teacher-forced) of the labelled kernels; a probe trained on the
    search tasks is scored on the held-out tasks (crash / wrong / correct), plus fast-vs-slow among correct kernels and
    a class-separation ratio (between-class over within-class spread). Output: one row per layer, runs/steer/layerscan.json."""
    model, tok = _load(model_dir)
    n_layers = model.config.num_hidden_layers
    data = {}
    for name, path in SETS.items():
        rows, feats = [], [[] for _ in range(n_layers + 1)]
        for l in path.read_text().splitlines():
            r = json.loads(l)
            lab = label(r)
            if lab is None or not r.get("code_file") or not (ROOT / r["code_file"]).exists():
                continue
            enc = distill._encode(tok, r["task"], (ROOT / r["code_file"]).read_text())
            if enc is None:
                continue
            ids, labels = enc
            n_prompt = int((labels == -100).sum())
            with torch.no_grad():
                hs = model(input_ids=ids[None].cuda(), output_hidden_states=True).hidden_states
            for L in range(n_layers + 1):
                feats[L].append(hs[L][0, n_prompt:].float().mean(0).cpu())
            rows.append({"task": r["task"], "label": lab, "speedup": r.get("speedup_compile")})
        data[name] = (rows, [torch.stack(f) for f in feats])
    classes = ["crash", "wrong", "correct"]
    (rs, Fs), (rh, Fh) = data["search"], data["held"]
    ys = torch.tensor([classes.index(x["label"]) for x in rs]); yh = torch.tensor([classes.index(x["label"]) for x in rh])
    majority = float((yh == torch.bincount(ys).argmax()).float().mean())
    def fast_split(rows):
        idx = [i for i, x in enumerate(rows) if x["label"] == "correct" and x["speedup"]]
        med = sorted(rows[i]["speedup"] for i in idx)[len(idx) // 2]
        return idx, torch.tensor([int(rows[i]["speedup"] >= med) for i in idx])
    is_, ys_f = fast_split(rs); ih_, yh_f = fast_split(rh)
    out = []
    for L in range(1, n_layers + 1):
        acc = _probe(Fs[L], ys, Fh[L], yh, classes)
        accf = _probe(Fs[L][is_], ys_f, Fh[L][ih_], yh_f, [0, 1])
        X = Fs[L]; mu = X.mean(0)
        between = sum(float(((X[ys == c].mean(0) - mu) ** 2).sum()) * int((ys == c).sum()) for c in range(3)) / len(ys)
        within = sum(float(((X[ys == c] - X[ys == c].mean(0)) ** 2).sum()) for c in range(3)) / len(ys)
        out.append({"layer": L, "block_of_7": (L - 1) // 7, "probe_correctness": round(acc, 3),
                    "probe_fast_vs_slow": round(accf, 3), "separation": round(between / within, 4)})
        print("LAYER", json.dumps(out[-1]), flush=True)
    res = {"majority_baseline": round(majority, 3), "fast_slow_baseline": round(float(max(yh_f.float().mean(), 1 - yh_f.float().mean())), 3),
           "held_kernels": len(yh), "layers": out}
    (OUT / "layerscan.json").write_text(json.dumps(res, indent=1))
    best = sorted(out, key=lambda x: -x["probe_correctness"])[:5]
    print("LAYERSCAN", json.dumps({"baseline": res["majority_baseline"], "best_layers": [(b["layer"], b["probe_correctness"]) for b in best]}), flush=True)


def gate3(model_dir, layer, alpha, k, n_tasks):
    """Steering v3 (7 Dec, after v2 found no effect): a fairer test of the user's idea.
    - SAME-TASK directions: for every search task with both correct and failed kernels, mean(correct) - mean(failed)
      of that task; averaged over tasks. Task identity cancels, leaving "good vs bad code" (contrastive pairs, as in
      contrastive activation addition). Separate crash->correct and wrong->correct directions the same way.
    - layer from the layer scan (correctness signal strongest at layers 6-11).
    - arms on the SAME new tasks and seed: none; plain (failed->correct for every task); conditional (a probe on the
      state after reading the problem predicts crash / wrong / correct; push crash->correct, wrong->correct, or, when
      it predicts correct, slow->fast (same-task faster minus slower correct kernels): the user's three transitions).
    Primary: paired sign test per task vs none. Directions and probe use the 96 search tasks only."""
    import random
    from math import comb
    from kernel_agent import expit, grpo
    from kernel_agent.tasks import all_tasks, get_task
    s = torch.load(OUT / "search.pt")
    X, P = s[f"ans{layer}"], s[f"pre{layer}"]
    rows = s["rows"]
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["task"], {"correct": [], "crash": [], "wrong": []})[r["label"]].append(i)
    def paired_dir(bad):
        ds = []
        for t, g in by.items():
            fail = sum((g[b] for b in bad), [])
            if g["correct"] and fail:
                ds.append(X[g["correct"]].mean(0) - X[fail].mean(0))
        return torch.stack(ds).mean(0), len(ds)
    v_fail, n_fail = paired_dir(["crash", "wrong"])
    v_crash, n_crash = paired_dir(["crash"])
    v_wrong, n_wrong = paired_dir(["wrong"])
    # slow -> fast (the user's third transition): within the SAME task, faster correct kernels minus slower ones
    fs = []
    for t, g in by.items():
        c = [i for i in g["correct"] if rows[i].get("speedup")]
        if len(c) >= 2:
            med = sorted(rows[i]["speedup"] for i in c)[len(c) // 2]
            fast = [i for i in c if rows[i]["speedup"] >= med]; slow = [i for i in c if rows[i]["speedup"] < med]
            if fast and slow:
                fs.append(X[fast].mean(0) - X[slow].mean(0))
    v_fast, n_fast = (torch.stack(fs).mean(0), len(fs)) if fs else (None, 0)
    classes = ["crash", "wrong", "correct"]
    y = torch.tensor([classes.index(r["label"]) for r in rows])
    mu, sd = P.mean(0), P.std(0) + 1e-6
    W = torch.zeros(P.shape[1], 3, requires_grad=True); b = torch.zeros(3, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(400):
        loss = torch.nn.functional.cross_entropy(((P - mu) / sd) @ W + b, y) + 1e-2 * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    model, tok = _load(model_dir)
    tok.padding_side = "left"
    used = {json.loads(l)["task"] for f in SETS.values() for l in f.read_text().splitlines()}
    pool = [t.name for t in grpo.task_pool() if not t.name.startswith("L2_")] + [t.name for t in all_tasks(7)]
    tasks = [get_task(t) for t in sorted(random.Random(7).sample([t for t in pool if t not in used], n_tasks))]
    state = {"v": None}

    def hook(mod, inp, out):
        if state["v"] is None:
            return out
        return (out[0] + state["v"],) + tuple(out[1:]) if isinstance(out, tuple) else out + state["v"]
    handle = model.model.layers[layer - 1].register_forward_hook(hook)

    def predict(t):                                     # state after reading the problem, before writing
        enc = distill._encode(tok, t.name, "pass")
        ids, labels = enc
        n_prompt = int((labels == -100).sum())
        with torch.no_grad():
            h = model(input_ids=ids[None, :n_prompt].cuda(), output_hidden_states=True).hidden_states[layer][0, -1].float().cpu()
        return classes[int((((h - mu) / sd) @ W.detach() + b.detach()).argmax())]
    log = OUT / f"gate3_L{layer}.jsonl"
    res, per_task = {}, {}
    plans = {t.name: predict(t) for t in tasks}
    for arm in ("none", "plain", "conditional"):
        jobs = []
        for t in tasks:
            if arm == "none":
                vec = None
            elif arm == "plain":
                vec = v_fail
            else:
                vec = {"crash": v_crash, "wrong": v_wrong, "correct": v_fast}.get(plans[t.name])
            state["v"] = None if vec is None else (alpha * vec).to("cuda", torch.bfloat16)
            texts = expit._gen(model, tok, [distill._messages(t.name)], k, seed=5)
            jobs += [(t, f"s{i}", x) for i, x in enumerate(texts)]
        state["v"] = None
        (OUT / f"gate3_L{layer}_{arm}").mkdir(parents=True, exist_ok=True)   # _check_all writes kernels here
        rws = expit._check_all(jobs, OUT / f"gate3_L{layer}_{arm}", RUNS / "baseline_cache_unshared.json")
        per_task[arm] = {t.name: sum(r["correct"] for r in rws if r["task"] == t.name) for t in tasks}
        sp = sorted(r["speedup_compile"] for r in rws if r["correct"] and r.get("speedup_compile"))
        row = {"arm": arm, "layer": layer, "alpha": alpha, "samples": len(rws),
               "median_speedup_compile_of_correct": sp[len(sp) // 2] if sp else None,
               "correct_share": round(sum(r["correct"] for r in rws) / len(rws), 4),
               "tasks_solved": sum(v > 0 for v in per_task[arm].values()),
               "crashes": sum(r.get("stage") in ("runtime_error", "compile_error") for r in rws)}
        if arm != "none":
            up = sum(per_task[arm][t] > per_task["none"][t] for t in per_task["none"])
            dn = sum(per_task[arm][t] < per_task["none"][t] for t in per_task["none"])
            n = up + dn; kk = max(up, dn)
            row.update(tasks_better=up, tasks_worse=dn,
                       sign_test_p=round(min(1.0, 2 * sum(comb(n, i) for i in range(kk, n + 1)) / 2 ** n), 4) if n else 1.0)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("GATE3", json.dumps(row), flush=True)
    handle.remove()
    print("GATE3_INFO", json.dumps({"task_pairs": {"failed": n_fail, "crash": n_crash, "wrong": n_wrong, "slow_fast": n_fast},
                                    "plans": {c: sum(v == c for v in plans.values()) for c in classes}}), flush=True)


def speedtest(layer):
    """Paired speed test for steering v3 (7 Dec): re-check and time every saved gate3 kernel; per task, best speed vs
    torch.compile among correct kernels, steered arm vs none, on tasks where both have a correct kernel. Sign test and
    geometric-mean speed ratio. Timing uses the checker's interleaved rounds under the GPU lock."""
    import statistics
    from math import comb, exp, log
    from concurrent.futures import ThreadPoolExecutor
    from kernel_agent.loop import run_checker
    cache = RUNS / "baseline_cache_unshared.json"
    best, rows = {}, []
    for arm in ("none", "plain", "conditional"):
        files = sorted((OUT / f"gate3_L{layer}_{arm}").glob("*.py"))

        def one(f):
            tid = f.name.split("__")[0]
            res = run_checker(tid, f, cache, timing=False)
            sp = run_checker(tid, f, cache, timing=True).get("speedup_compile") if res.get("correct") else None
            return {"arm": arm, "tid": tid, "file": f.name, "correct": bool(res.get("correct")), "speedup_compile": sp}
        with ThreadPoolExecutor(8) as ex:
            rr = list(ex.map(one, files))
        rows += rr
        for r in rr:
            if r["correct"] and r["speedup_compile"]:
                k = (arm, r["tid"]); best[k] = max(best.get(k, 0), r["speedup_compile"])
        print("SPEEDTEST_ARM", arm, len(rr), sum(r["correct"] for r in rr), flush=True)
    (OUT / f"speedtest_L{layer}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = {}
    for arm in ("plain", "conditional"):
        tasks = [t for (a, t) in best if a == "none" and (arm, t) in best]
        ratios = [best[(arm, t)] / best[("none", t)] for t in tasks]
        up = sum(x > 1.05 for x in ratios); dn = sum(x < 1 / 1.05 for x in ratios); n = up + dn; kk = max(up, dn)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(kk, n + 1)) / 2 ** n) if n else 1.0
        out[arm] = {"paired_tasks": len(tasks), "faster_by_5pct": up, "slower_by_5pct": dn, "sign_test_p": round(p, 4),
                    "geomean_speed_ratio": round(exp(statistics.mean(log(x) for x in ratios)), 3) if ratios else None}
        print("SPEEDTEST", arm, json.dumps(out[arm]), flush=True)
    (OUT / f"speedtest_L{layer}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["map", "gate1", "gate2", "layerscan", "gate3", "speedtest"])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--model")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--alphas", default="0,0.5,1,2")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--direction", default="failed_to_correct")
    ap.add_argument("--tasks", type=int, default=0, help="v2: this many NEW tasks instead of the 40 held-out ones")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "map":
        map_states(a.model)
    elif a.cmd == "gate1":
        gate1()
    elif a.cmd == "speedtest":
        speedtest(a.layer)
    elif a.cmd == "gate3":
        gate3(a.model, a.layer, a.alpha, a.k, a.tasks or 80)
    elif a.cmd == "layerscan":
        layerscan(a.model)
    else:
        gate2(a.model, a.layer, [float(x) for x in a.alphas.split(",")], a.k, a.direction, a.tasks, a.tag)

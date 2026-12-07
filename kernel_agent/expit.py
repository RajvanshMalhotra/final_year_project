"""Expert-iteration RSI (6 Dec): search improves the policy, training distils the search, repeat (AlphaZero / ReST /
STaR principle), with the user's update-pruning idea (16) tested inside every round.

Round r, starting from the last ACCEPTED model M_r (no teacher anywhere):
  1. search   on TRAINING tasks only (grpo.task_pool: synthetic minus validation ops and near-copies of level-1
              problems, + level 2): k samples per task (correctness checked in parallel), every correct kernel timed
              against torch.compile, then `refine` make-it-faster tries per task that has a correct kernel (the
              prompt gives its measured speed and the hardware principles of expert_prompt.PRINCIPLES).
  2. distil   SFT (LoRA, 1 epoch) on the FASTEST correct kernel of every task, full reply as the target
              (the search's argmax, so the policy moves toward what search finds: correct AND fast).
  3. prune    two candidates from the same training: full update (base + delta) and pruned update (only the 20%
              largest-magnitude entries of each tensor's delta kept, TIES-style trim): does dropping the small,
              probably-noise part of the update help self-improvement?
  4. gate     both candidates scored on the 20 selection tasks (k samples each); the better one is accepted only if
              it is at least as good as M_r (else roll back). Both scores are logged every round.
  5. test     accepted model: official KernelBench level 1 (rsi_loop.official: greedy one-shot, KernelBench's own
              eval), reported for all 100 and the 80 held-out problems.

  python -m kernel_agent.expit --init kernel_agent/runs/rsi/grpo2_r2_a1.0 --name expit1 --rounds 2
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from kernel_agent import distill, grpo, prompts, rsi_loop
from kernel_agent.expert_prompt import PRINCIPLES
from kernel_agent.loop import ROOT, RUNS, run_checker

WORK = RUNS / "rsi"
FASTER = ("Your kernel above is CORRECT. Measured on the H100 it runs at {sp:.2f}x the speed of torch.compile "
          "(above 1.0 means faster). Write a FASTER version that stays correct. Hardware principles:\n\n"
          + PRINCIPLES)


def _gen(model, tok, msgs_list, k, seed, max_new=3072, batch=8):
    out = []
    for i in range(0, len(msgs_list), batch):
        txt = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list[i:i + batch]]
        enc = tok(txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(seed * 100000 + i)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.95,
                               num_return_sequences=k, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        texts = tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=False)
        out += [x.split(tok.eos_token)[0].replace(tok.pad_token or "\0", "") for x in texts]
        print(f"  generated {min(i + batch, len(msgs_list))}/{len(msgs_list)} prompts", flush=True)
    return out


def _check_all(jobs, out_dir, cache):
    """jobs: (task, tag, text). Correctness in parallel; correct kernels then timed one at a time."""
    def one(job):
        t, tag, text = job
        code = prompts.extract_code(text)
        if code is None:
            return dict(task=t.name, tid=t.tid, tag=tag, correct=False, stage="no_code")
        p = out_dir / f"{t.tid}__{tag}.py"
        p.write_text(code)
        res = run_checker(t.tid, p, cache, timing=False)
        row = dict(task=t.name, tid=t.tid, tag=tag, correct=bool(res.get("correct")), stage=res.get("stage"),
                   code_file=str(p.relative_to(ROOT)), response=text)
        if row["correct"]:
            row["speedup_compile"] = run_checker(t.tid, p, cache, timing=True).get("speedup_compile")
        return row
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, jobs))


def search(model, tok, tasks, k, refine, out_dir, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = RUNS / "baseline_cache_unshared.json"
    texts = _gen(model, tok, [distill._messages(t.name) for t in tasks], k, seed)
    rows = _check_all([(tasks[j // k], f"s{j % k}", x) for j, x in enumerate(texts)], out_dir, cache)
    best = {}
    for r in rows:
        if r["correct"] and (r["task"] not in best or (r.get("speedup_compile") or 0) > (best[r["task"]].get("speedup_compile") or 0)):
            best[r["task"]] = r
    if refine and best:
        todo = [t for t in tasks if t.name in best]
        msgs = [distill._messages(t.name) + [{"role": "assistant", "content": best[t.name]["response"]},
                                             {"role": "user", "content": FASTER.format(sp=best[t.name].get("speedup_compile") or 0)}]
                for t in todo]
        rtexts = _gen(model, tok, msgs, refine, seed + 7)
        rrows = _check_all([(todo[j // refine], f"r{j % refine}", x) for j, x in enumerate(rtexts)], out_dir, cache)
        for r in rrows:
            if r["correct"] and (r.get("speedup_compile") or 0) > (best[r["task"]].get("speedup_compile") or 0):
                best[r["task"]] = r
        rows += rrows
    return rows, best


def push_pruned(base_dir, new_model, keep: float, out_dir):
    """out = base + trim(delta): per tensor keep the `keep` share of delta entries with the largest magnitude."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    new_sd = new_model.state_dict()
    kept, total = 0, 0
    with torch.no_grad():
        for n, p in base.named_parameters():
            d = new_sd[n].detach().float().cpu() - p
            nz = int((d != 0).sum())
            if nz:
                m = max(1, int(keep * d.numel()))
                thr = d.abs().flatten().kthvalue(d.numel() - m + 1).values if m < d.numel() else 0.0
                d = torch.where(d.abs() >= thr, d, torch.zeros_like(d))
            p.add_(d)
            kept += int((d != 0).sum()); total += d.numel()
    base.to(torch.bfloat16).save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
    return round(kept / total, 4)


def push_blocks(base_dir, new_model, blocks: list[int], n_blocks: int, out_dir):
    """Idea 6 (per-block push): out = base + delta only inside the chosen blocks of decoder layers (block b = layers
    [b*L/n, (b+1)*L/n)); embeddings, final norm and head keep the base weights."""
    import re
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    L = base.config.num_hidden_layers
    new_sd = new_model.state_dict()
    with torch.no_grad():
        for n, p in base.named_parameters():
            m = re.search(r"layers\.(\d+)\.", n)
            if m and int(m.group(1)) * n_blocks // L in blocks:
                p.add_(new_sd[n].detach().float().cpu() - p)
    base.to(torch.bfloat16).save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--tasks", type=int, default=48, help="training tasks searched per round")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--refine", type=int, default=2)
    ap.add_argument("--keep", type=float, default=0.2, help="pruned candidate: share of the update kept")
    ap.add_argument("--sel-k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher", default=None, help="jsonl of verified GLM teacher rows (synthetic tasks only): adds "
                    "candidate 'teacher' = same round, trained on own best kernels + up to --teacher-max teacher rows")
    ap.add_argument("--teacher-max", type=int, default=300)
    ap.add_argument("--sel-extra", type=int, default=0,
                    help="7 Dec: add this many held-out TRAINING-style tasks to the 20 selection tasks (never searched "
                         "or trained on in any round), so candidate decisions rest on a test big enough to trust")
    ap.add_argument("--sft-epochs", type=int, default=1,
                    help="7 Dec: with LoRA, 1 epoch on ~18 examples is so small that the bf16 merge rounds most of it "
                         "away (smoke test: every unit's contribution was exactly 0); use 3")
    ap.add_argument("--prune-grow", action="store_true",
                    help="user's idea 16, faithful (contrib.py): candidates 'pruned_c' (keep only update units whose "
                         "removal measurably hurts on held-out kernels) and 'grown' (retrain with more LoRA rank in the "
                         "top-contribution units); replaces the magnitude-pruning proxy")
    ap.add_argument("--layers-from", default=None,
                    help="layerscan.json (steer.py): choose the blocks for the layer candidate by where the model's "
                         "hidden states best separate correct from failed kernels, instead of scoring every block")
    ap.add_argument("--layer-push", type=int, default=0,
                    help="idea 6: > 0 = split the layers into this many blocks, score each block's update alone on "
                         "the selection tasks, and add a candidate that pushes only the blocks that beat the current model")
    a = ap.parse_args()
    _, sel, _, _ = rsi_loop.task_sets(1, 0)
    from kernel_agent.tasks import all_tasks
    pool = ([t for t in grpo.task_pool() if not t.name.startswith("L2_")]   # KernelBench L2/L3 = official TEST sets
            + all_tasks(7))                                              # L2-style training problems (make_l2_test.py)
    if a.sel_extra:                                     # fixed held-out decision tasks, removed from the search pool
        extra = random.Random(999).sample(pool, a.sel_extra)
        pool = [t for t in pool if t not in extra]
        sel = list(sel) + [t.tid for t in extra]

    def per_task(name):
        rows = [json.loads(l) for l in (RUNS / f"{name}.jsonl").read_text().splitlines() if l.strip()]
        by = {}
        for x in rows:
            if not x["result"].get("infra"):
                by.setdefault(x["tid"], []).append(bool(x["result"].get("correct")))
        return {t: sum(v) / len(v) for t, v in by.items()}

    def paired(new_name, old_name):
        """per-task comparison on the same tasks: tasks better / worse, two-sided sign test."""
        from math import comb
        n_, o_ = per_task(new_name), per_task(old_name)
        up = sum(n_[t] > o_[t] for t in n_ if t in o_); dn = sum(n_[t] < o_[t] for t in n_ if t in o_)
        n = up + dn; k = max(up, dn)
        p = min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0
        return {"tasks_better": up, "tasks_worse": dn, "sign_test_p": round(p, 4)}
    log = RUNS / f"expit_{a.name}.jsonl"
    done = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    cur = a.init
    for row in done:
        if row.get("accepted") and row.get("dir"):
            cur = row["dir"]
    if not done:                                        # round 0: the starting model's selection score
        r0 = {"round": 0, "accepted": True, "dir": cur, "sel": rsi_loop.score(cur, f"expit_{a.name}_r0_sel", sel, a.sel_k),
              "sel_run": f"expit_{a.name}_r0_sel", "sel_tasks": len(sel), "sel_samples": len(sel) * a.sel_k}
        with log.open("a") as f:
            f.write(json.dumps(r0) + "\n")
        done = [r0]
    for r in range(len(done), a.rounds + 1):
        t0 = time.time()
        tasks = random.Random(a.seed * 1000 + r).sample(pool, min(a.tasks, len(pool)))
        sfile, dfile = WORK / f"{a.name}_search_r{r}.jsonl", WORK / f"{a.name}_data_r{r}.jsonl"
        if sfile.exists() and dfile.exists():           # resume: this round's search finished before a crash
            rows = [json.loads(l) for l in sfile.read_text().splitlines() if l.strip()]
            data = [json.loads(l) for l in dfile.read_text().splitlines() if l.strip()]
            best = {}
            for x in rows:
                if x["correct"] and (x["task"] not in best or (x.get("speedup_compile") or 0) > (best[x["task"]].get("speedup_compile") or 0)):
                    best[x["task"]] = x
            print(f"resumed round {r} search: {len(rows)} samples, {len(data)} training examples", flush=True)
        else:
            model, tok = rsi_loop._load(cur)
            rows, best = search(model, tok, tasks, a.k, a.refine, WORK / f"{a.name}_search_r{r}", a.seed + r)
            del model; rsi_loop._free()
            sfile.write_text("\n".join(json.dumps({k: v for k, v in x.items() if k != "response"}) for x in rows) + "\n")
            data = [{"task": b["task"], "code": (ROOT / b["code_file"]).read_text(), "response": b["response"]}
                    for b in best.values()]
            dfile.write_text("\n".join(json.dumps(x) for x in data) + "\n")
        sp = [b.get("speedup_compile") for b in best.values() if b.get("speedup_compile")]
        new_model, new_tok = distill.train("B", str(cur), WORK / f"{a.name}_sft_r{r}", seed=a.seed + r,
                                           epochs_override=a.sft_epochs, data_file=str(dfile), save=False)
        cand = {"full": {"dir": WORK / f"{a.name}_r{r}_full"}}
        cand["full"]["changed"] = rsi_loop.push(cur, new_model, 1.0, cand["full"]["dir"])
        contrib_info = None
        if a.prune_grow:                                # user's idea 16, faithful version (contrib.py)
            import os
            from kernel_agent import contrib as C
            good, bad = C.val_kernels({t.name for t in tasks})
            full_m, cvals = C.contributions(cur, new_model, new_tok, good, bad)
            cand["pruned_c"] = {"dir": WORK / f"{a.name}_r{r}_pruned_c"}
            cand["pruned_c"]["changed"] = C.push_contrib(cur, new_model, cvals, cand["pruned_c"]["dir"])
            pat, top = C.grow_pattern(cvals)
            pfile = WORK / f"{a.name}_r{r}_grow_pattern.json"
            pfile.write_text(json.dumps(pat))
            contrib_info = {"val_good": len(good), "val_bad": len(bad), "margin_full": round(full_m, 5),
                            "contributions": cvals, "kept_units": len(cand["pruned_c"]["changed"]), "grown_units": top}
            (WORK / f"{a.name}_r{r}_contrib.json").write_text(json.dumps(contrib_info, indent=1))
        else:
            cand["pruned"] = {"dir": WORK / f"{a.name}_r{r}_pruned"}
            cand["pruned"]["changed"] = push_pruned(cur, new_model, a.keep, cand["pruned"]["dir"])
        block_sel = {}
        if a.layer_push and a.layers_from:              # user's idea: blocks chosen in representation space
            scan = json.loads(open(a.layers_from).read())
            n_l = len(scan["layers"]); per_block = {}
            for x in scan["layers"]:
                per_block.setdefault((x["layer"] - 1) * a.layer_push // n_l, []).append(x["probe_correctness"])
            ranked = sorted(per_block, key=lambda b: -sum(per_block[b]) / len(per_block[b]))
            good = ranked[:max(1, a.layer_push // 2)]
            block_sel = {b: round(sum(v) / len(v), 4) for b, v in per_block.items()}
            cand["layers"] = {"dir": WORK / f"{a.name}_r{r}_layers", "changed": good}
            push_blocks(cur, new_model, good, a.layer_push, cand["layers"]["dir"])
        elif a.layer_push:                              # idea 6: which blocks of layers actually drive the gain?
            prev_sel = next(x for x in reversed(done) if x.get("accepted"))["sel"]
            for b in range(a.layer_push):
                d = WORK / f"{a.name}_r{r}_block{b}"
                push_blocks(cur, new_model, [b], a.layer_push, d)
                block_sel[b] = rsi_loop.score(d, f"expit_{a.name}_r{r}_block{b}_sel", sel, a.sel_k)
                shutil.rmtree(d, ignore_errors=True)
            good = [b for b, v in block_sel.items() if v > prev_sel]
            if good:
                cand["layers"] = {"dir": WORK / f"{a.name}_r{r}_layers", "changed": good}
                push_blocks(cur, new_model, good, a.layer_push, cand["layers"]["dir"])
        del new_model; rsi_loop._free()
        if a.prune_grow:                                # grow: retrain with rank 64 where the update helped most
            os.environ["KA_LORA_PATTERN"] = str(pfile)
            g_model, _ = distill.train("B", str(cur), WORK / f"{a.name}_sft_r{r}_g", seed=a.seed + r,
                                       epochs_override=a.sft_epochs, data_file=str(dfile), save=False)
            del os.environ["KA_LORA_PATTERN"]
            cand["grown"] = {"dir": WORK / f"{a.name}_r{r}_grown"}
            cand["grown"]["changed"] = rsi_loop.push(cur, g_model, 1.0, cand["grown"]["dir"])
            del g_model; rsi_loop._free()
        if a.teacher:                                   # user's idea (6 Dec): does the GLM teacher data help the loop?
            from kernel_agent.tasks import get_task
            trows = []
            for l in open(a.teacher):                   # rows built on the HPC: keep tasks that exist here
                if l.strip():
                    x = json.loads(l)
                    try:
                        get_task(x["task"]); trows.append(x)
                    except KeyError:
                        pass
            trows = random.Random(a.seed * 1000 + r).sample(trows, min(a.teacher_max, len(trows)))
            tfile = WORK / f"{a.name}_data_r{r}_teacher.jsonl"
            tfile.write_text("\n".join(json.dumps(x) for x in data + trows) + "\n")
            t_model, _ = distill.train("B", str(cur), WORK / f"{a.name}_sft_r{r}_t", seed=a.seed + r,
                                       epochs_override=a.sft_epochs, data_file=str(tfile), save=False)
            cand["teacher"] = {"dir": WORK / f"{a.name}_r{r}_teacher"}
            cand["teacher"]["changed"] = rsi_loop.push(cur, t_model, 1.0, cand["teacher"]["dir"])
            del t_model; rsi_loop._free()
        for nm, c in cand.items():
            c["sel"] = rsi_loop.score(c["dir"], f"expit_{a.name}_r{r}_{nm}_sel", sel, a.sel_k)
        prev = next(x for x in reversed(done) if x.get("accepted"))
        if prev.get("sel_run"):
            for nm, c in cand.items():
                c["paired_vs_current"] = paired(f"expit_{a.name}_r{r}_{nm}_sel", prev["sel_run"])
        pick = max(cand, key=lambda nm: cand[nm]["sel"])
        accepted = cand[pick]["sel"] >= prev["sel"]
        pv = cand[pick].get("paired_vs_current")
        if pv is not None:                              # 7 Dec: the 80-sample gate accepted a model that was 11 points
            accepted = accepted and pv["tasks_better"] > pv["tasks_worse"]   # worse officially; also require more
            # decision tasks improved than worsened (task-level, same seed)
        row = {"round": r, "tasks": len(tasks), "samples": len(rows),
               "correct_share": round(sum(x["correct"] for x in rows) / len(rows), 4),
               "tasks_with_correct": len(best), "train_examples": len(data),
               "best_speedup_median": sorted(sp)[len(sp) // 2] if sp else None,
               "best_faster_than_compile": sum(x > 1 for x in sp),
               "refine_wins": sum(1 for b in best.values() if b["tag"].startswith("r")),
               "candidates": {nm: {"sel": c["sel"], "changed": c["changed"], "paired_vs_current": c.get("paired_vs_current")}
                              for nm, c in cand.items()},
               "sel_tasks": len(sel), "sel_samples": len(sel) * a.sel_k,
               "block_sel": block_sel, "prune_grow": {k: v for k, v in (contrib_info or {}).items() if k != "contributions"},
               "pick": pick, "accepted": accepted, "sel": cand[pick]["sel"] if accepted else prev["sel"]}
        if accepted:
            cur = str(cand[pick]["dir"])
            row["dir"] = cur
            row["sel_run"] = f"expit_{a.name}_r{r}_{pick}_sel"
            row["kernelbench"] = rsi_loop.official(cur, f"expit_{a.name}_r{r}", sel)
        for nm, c in cand.items():
            if str(c["dir"]) != cur:
                shutil.rmtree(c["dir"], ignore_errors=True)
        row["minutes"] = round((time.time() - t0) / 60, 1)
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        done.append(row)
        print("ROUND", json.dumps({k: v for k, v in row.items() if k != "kernelbench"}), flush=True)


if __name__ == "__main__":
    main()

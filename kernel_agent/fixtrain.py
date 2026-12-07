"""Bad -> correct, learned (7 Dec): after computed steering directions failed (steer.py v2/v3, p = 1.0, as in
Tahimic et al. 2025, where SAE steering fixed 4% of errors but broke 14.7%), test LEARNED interventions on the
model's own failures, judged on whether a fix try turns a failed kernel into a correct one.

Training data: verified repair pairs on synthetic training tasks (broken kernel + checker feedback -> fixed kernel;
GLM repairs filtered to the training pool, teacher_rows.jsonl src=glm_repair). No KernelBench problem.
Arms (same failures, same sampling seed):
  base   the round-0 model's fix try
  lora   LoRA r16 trained 3 epochs on the repair pairs (the fix turn: prev kernel + feedback -> fixed kernel)
  bipo   a steering VECTOR at layer 8 trained by bi-directional preference optimisation (Cao et al. 2024): raise the
         likelihood of the fixed kernel and lower the broken one; the model itself stays frozen (representation-level)
Test set: every failed kernel of steering v3's "none" arm (80 tasks never used for training), its checker feedback,
one fix try per arm. Primary: fixed share, paired per failure (McNemar exact test).
"""
from __future__ import annotations

import argparse
import json
import random
from math import comb

import torch

from kernel_agent import distill, expit, prompts, rsi_loop
from kernel_agent.loop import ROOT, RUNS, run_checker

OUT = RUNS / "fixtrain"


def failures(src_dir, limit=0):
    """failed kernels of a saved set + their checker feedback."""
    from kernel_agent.tasks import get_task
    cache = RUNS / "baseline_cache_unshared.json"
    from concurrent.futures import ThreadPoolExecutor

    def one(f):
        tid = f.name.split("__")[0]
        res = run_checker(tid, f, cache, timing=False)
        if res.get("correct") or res.get("infra"):
            return None
        return {"tid": tid, "task": get_task(tid).name, "file": str(f), "code": f.read_text(),
                "feedback": (res.get("feedback") or "")[:2000]}
    files = sorted(src_dir.glob("*.py"))
    with ThreadPoolExecutor(8) as ex:
        out = [x for x in ex.map(one, files) if x]
    return out[:limit] if limit else out


def fix_msgs(r):
    return distill._messages(r["task"]) + [{"role": "assistant", "content": f"```python\n{r['code'].strip()}\n```"},
                                            prompts.next_turn(r["feedback"])]


def train_bipo(model, tok, pairs, layer, epochs=3, lr=5e-4, beta=0.1, seed=0):
    """BiPO: v added at the layer output; loss = -log sigmoid(d * beta * [(lp_c(dv) - lp_c(0)) - (lp_r(dv) - lp_r(0))]),
    d = +1 (chosen = fixed) or, with probability 0.5, d = -1 with chosen / rejected swapped (bi-directional)."""
    torch.manual_seed(seed); rng = random.Random(seed)
    d_model = model.config.hidden_size
    v = torch.zeros(d_model, device="cuda", requires_grad=True)
    state = {"v": None}

    def hook(mod, inp, out):
        if state["v"] is None:
            return out
        return (out[0] + state["v"].to(out[0].dtype),) + tuple(out[1:]) if isinstance(out, tuple) else out + state["v"].to(out.dtype)
    h = model.model.layers[layer - 1].register_forward_hook(hook)
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(); model.config.use_cache = False
    model.enable_input_require_grads()

    def lp(ids, labels):
        logits = model(input_ids=ids[None].cuda()).logits[0, :-1].float()
        tgt = labels[1:].cuda(); m = tgt != -100
        return torch.log_softmax(logits[m], -1).gather(1, tgt[m][:, None]).sum()
    enc = []
    for p in pairs:
        c = distill._encode(tok, p["task"], p["code"], p["prev_code"], p["feedback"])
        r = distill._encode(tok, p["task"], p["prev_code"], p["prev_code"], p["feedback"])   # rejected: repeat the bug
        if c is not None and r is not None:
            enc.append((c, r))
    with torch.no_grad():
        state["v"] = None
        ref = [(lp(*c).item(), lp(*r).item()) for c, r in enc]
    opt = torch.optim.AdamW([v], lr=lr)
    log = []
    model.train()
    for ep in range(epochs):
        order = list(range(len(enc))); rng.shuffle(order); tot = 0.0
        for i in order:
            (c, r), (rc, rr) = enc[i], ref[i]
            d = 1 if rng.random() < 0.5 else -1
            state["v"] = d * v
            if d == 1:
                z = beta * ((lp(*c) - rc) - (lp(*r) - rr))
            else:
                z = beta * ((lp(*r) - rr) - (lp(*c) - rc))
            loss = -torch.nn.functional.logsigmoid(z)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        log.append({"epoch": ep, "loss": round(tot / max(1, len(enc)), 4), "v_norm": round(float(v.norm()), 3)})
        print("BIPO", json.dumps(log[-1]), flush=True)
    model.eval(); model.config.use_cache = True; model.gradient_checkpointing_disable()
    state["v"] = None
    return v.detach(), state, h, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", required=True, help="dir of saved kernels whose failures are the test set")
    ap.add_argument("--pairs", required=True, help="teacher_rows.jsonl (rows with src=glm_repair)")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(l) for l in open(a.pairs) if '"glm_repair"' in l]
    fails = failures(__import__("pathlib").Path(a.src))
    print("FIXTRAIN", json.dumps({"repair_pairs": len(pairs), "test_failures": len(fails)}), flush=True)
    results = {}

    def evaluate(model, tok, arm, state=None, vec=None):
        if state is not None:
            state["v"] = vec
        jobs = []
        for i, r in enumerate(fails):
            from kernel_agent.tasks import get_task
            t = get_task(r["tid"])
            txt = expit._gen(model, tok, [fix_msgs(r)], 1, seed=a.seed + i)[0]
            jobs.append((t, f"fix{i}", txt))
        if state is not None:
            state["v"] = None
        d = OUT / f"fix_{arm}"; d.mkdir(parents=True, exist_ok=True)
        rows = expit._check_all(jobs, d, RUNS / "baseline_cache_unshared.json")
        results[arm] = [bool(x["correct"]) for x in rows]
        row = {"arm": arm, "fixed": sum(results[arm]), "of": len(rows), "share": round(sum(results[arm]) / len(rows), 4)}
        if arm != "base":
            b, c = results["base"], results[arm]
            gain = sum(x and not y for x, y in zip(c, b)); loss = sum(y and not x for x, y in zip(c, b)); n = gain + loss
            row.update(fixed_only_by_arm=gain, fixed_only_by_base=loss,
                       mcnemar_p=round(min(1.0, 2 * sum(comb(n, i) for i in range(max(gain, loss), n + 1)) / 2 ** n), 4) if n else 1.0)
        with (OUT / "results.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print("FIXRESULT", json.dumps(row), flush=True)

    model, tok = rsi_loop._load(a.model)
    evaluate(model, tok, "base")
    v, state, h, log = train_bipo(model, tok, pairs, a.layer)
    evaluate(model, tok, "bipo", state, v)
    h.remove(); del model; rsi_loop._free()
    data = OUT / "repair_pairs.jsonl"
    data.write_text("\n".join(json.dumps({"task": p["task"], "code": p["code"], "prev_code": p["prev_code"],
                                          "feedback": p["feedback"]}) for p in pairs) + "\n")
    m2, tok2 = distill.train("B", a.model, OUT / "lora_train", seed=0, epochs_override=3, data_file=str(data), save=False)
    tok2.padding_side = "left"
    evaluate(m2, tok2, "lora")
    print("FIXTRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()

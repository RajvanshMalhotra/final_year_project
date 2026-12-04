"""Preference training on the student's own mistakes: DPO (Rafailov et al. 2023) with LoRA, after SFT.

Why (5 Dec): verified kernels are scarce, but failed ones are plentiful and free. A pair (same task: a correct kernel
= chosen, a broken one = rejected) teaches what NOT to write, which SFT on correct kernels never shows.

Pairs (`build`), all on training tasks (no level 1, no validation ops):
  - repair: the student's broken kernel (rejected) vs the teacher's checker-verified fix of it (chosen)
    (kernel_agent/repair.py): the closest possible pair, same task, same mistake removed
  - own: the student's own correct vs own failed samples on the same task (STaR round 1), i.e. on-policy pairs
Training (`train_dpo`): the SFT model is the frozen reference; LoRA adapters (r16) are trained on
  -log sigmoid(beta * ((logp_c - ref_c) - (logp_r - ref_r))) + NLL_W * (mean NLL of the chosen answer)
The NLL term (RPO, Pang et al. 2024) keeps DPO from lowering the chosen answer's likelihood along with the rejected
one, a known DPO failure on code and reasoning. Settings fixed before any run: beta 0.1, lr 5e-5, 1 epoch,
NLL_W 1.0. The model is merged back and returned in bf16 for testing.

  python -m kernel_agent.dpo build                      # runs/dpo_pairs.jsonl
  KA_DPO=1 python -m kernel_agent.distill train-eval ...   # SFT, then DPO, then the usual validation scoring
"""
from __future__ import annotations

import json
import random
import time
from collections import defaultdict

import torch

from kernel_agent import distill
from kernel_agent.loop import ROOT, RUNS

PAIRS = RUNS / "dpo_pairs.jsonl"
BETA, LR, EPOCHS, NLL_W, OWN_PER_TASK = 0.1, 5e-5, 1, 1.0, 2   # LoRA lr: at 1e-5 the smoke test changed only
# 1.5% of weights after the bf16 merge (small deltas round away in bf16, as in the 4 Dec trainer bug)


def build(seed: int = 0):
    rng = random.Random(seed)
    pairs = []
    for r in map(json.loads, (RUNS / "repair_r1.jsonl").read_text().splitlines()):
        if r.get("result", {}).get("correct"):
            pairs.append(dict(task=r["task"], chosen=(ROOT / r["code_file"]).read_text(),
                              rejected=(ROOT / r["prev_code_file"]).read_text(), kind="repair"))
    by_task = defaultdict(lambda: ([], []))
    for r in map(json.loads, (RUNS / "star_r1_samples.jsonl").read_text().splitlines()):
        if r.get("code_file") and r["result"].get("stage") in ("correct", "compile_error", "runtime_error", "wrong_output"):
            by_task[r["task"]][0 if r["result"].get("correct") else 1].append((ROOT / r["code_file"]).read_text())
    for task, (good, bad) in sorted(by_task.items()):
        rng.shuffle(good); rng.shuffle(bad)
        pairs += [dict(task=task, chosen=g, rejected=b, kind="own") for g, b in list(zip(good, bad))[:OWN_PER_TASK]]
    PAIRS.write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    kinds = defaultdict(int)
    for p in pairs:
        kinds[p["kind"]] += 1
    print(json.dumps({"pairs": len(pairs), **kinds, "tasks": len({p["task"] for p in pairs})}))


def _logp(model, ids, labels):
    """sum and count of log-probs of the answer tokens (labels != -100)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids[None].cuda()).logits[0, :-1]
    tgt = labels[1:].cuda()
    m = tgt != -100
    lp = torch.log_softmax(logits[m].float(), -1).gather(1, tgt[m][:, None]).squeeze(1)
    return lp.sum(), m.sum()


def train_dpo(model, tok, seed: int = 0):
    import peft
    torch.manual_seed(seed); random.seed(seed)
    pairs = [json.loads(l) for l in PAIRS.read_text().splitlines() if l.strip()]
    enc = []
    for p in pairs:
        c, r = distill._encode(tok, p["task"], p["chosen"]), distill._encode(tok, p["task"], p["rejected"])
        if c is not None and r is not None:
            enc.append((c, r))
    probe = {n: w.detach().to("cpu", copy=True) for n, w in model.named_parameters() if n.endswith("layers.10.mlp.down_proj.weight")
             or n.endswith("layers.10.self_attn.q_proj.weight")}   # to measure what survives the bf16 merge
    model = model.float()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = peft.get_peft_model(model, peft.LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.train()   # gradient checkpointing only runs in train mode; Qwen2 has no dropout and LoRA dropout is 0
    ref = []
    with torch.no_grad(), model.disable_adapter():      # reference = the SFT model (adapters off), computed once
        for (ci, cl), (ri, rl) in enc:
            ref.append((_logp(model, ci, cl)[0].item(), _logp(model, ri, rl)[0].item()))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    accum, t0, log = 8, time.time(), []
    order = list(range(len(enc)))
    for ep in range(EPOCHS):
        random.shuffle(order)
        acc = marg = n = 0.0
        for j, i in enumerate(order):
            (ci, cl), (ri, rl) = enc[i]
            pc, nc = _logp(model, ci, cl)
            pr, _ = _logp(model, ri, rl)
            z = BETA * ((pc - ref[i][0]) - (pr - ref[i][1]))
            loss = (-torch.nn.functional.logsigmoid(z) + NLL_W * (-pc / nc)) / accum
            loss.backward()
            acc += float(z.item() > 0); marg += z.item(); n += 1
            if (j + 1) % accum == 0 or j + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad()
        log.append({"epoch": ep, "pairs": len(enc), "reward_acc": round(acc / n, 3), "mean_margin": round(marg / n, 3),
                    "seconds": round(time.time() - t0, 1)})
        print(log[-1], flush=True)
    model = model.merge_and_unload().to(torch.bfloat16)
    model.config.use_cache = True
    params = dict(model.named_parameters())
    log.append({"changed_frac_after_bf16_merge": {n.split("layers.")[1]: round((params[n].detach().cpu() != w).float().mean().item(), 4)
                                                  for n, w in probe.items()}})
    print(log[-1], flush=True)
    return model.eval(), {"beta": BETA, "lr": LR, "epochs": EPOCHS, "nll_w": NLL_W,
                                              "pairs_file": str(PAIRS), "log": log}


if __name__ == "__main__":
    import sys
    {"build": build}[sys.argv[1]]()

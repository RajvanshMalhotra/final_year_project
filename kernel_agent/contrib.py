"""Faithful prune-and-grow for the RSI loop (user's idea 16, 7 Dec): the model prunes the parts of its own update that
do NOT help, measured, and grows capacity where learning helps.

Units: the weight update of one RSI round, split into 56 parts = 28 decoder layers x {attention, MLP}.
Contribution of a unit = how much the round's update, WITH that unit, makes the model prefer correct kernels over
failed kernels on tasks it did not train on this round:
    margin(model) = mean NLL(failed kernels) - mean NLL(correct kernels)      (teacher-forced, per token)
    contribution(u) = margin(theta + delta) - margin(theta + delta - delta_u)   (ablation: remove only unit u)
  prune : keep delta only in units with contribution > 0; units whose removal does not hurt are dropped
  grow  : retrain the round with LoRA rank 64 in the top-quarter units by contribution and rank 8 elsewhere
Validation kernels: the starting model's own correct and failed kernels on held-out training-style tasks (speed-DPO
search + held-out sets, no KernelBench), minus the tasks trained on in this round.
"""
from __future__ import annotations

import json
import random
import re

import torch

from kernel_agent import distill
from kernel_agent.loop import ROOT, RUNS

VAL_SETS = [RUNS / "sdpo/sdpo1_search.jsonl", RUNS / "sdpo/sdpo1_held_before.jsonl"]
ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def val_kernels(exclude_tasks: set, per_class: int = 100, seed: int = 0):
    good, bad = [], []
    for f in VAL_SETS:
        if not f.exists():
            continue
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r["task"] in exclude_tasks or not r.get("code_file") or not (ROOT / r["code_file"]).exists():
                continue
            if r.get("correct"):
                good.append((r["task"], (ROOT / r["code_file"]).read_text()))
            elif r.get("stage") in ("wrong_output", "runtime_error", "compile_error"):
                bad.append((r["task"], (ROOT / r["code_file"]).read_text()))
    rng = random.Random(seed)
    rng.shuffle(good); rng.shuffle(bad)
    return good[:per_class], bad[:per_class]


def _nll(model, tok, items):
    tot = n = 0.0
    with torch.no_grad():
        for task, code in items:
            enc = distill._encode(tok, task, code)
            if enc is None:
                continue
            ids, labels = enc
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids[None].cuda()).logits[0, :-1].float()
            tgt = labels[1:].cuda(); m = tgt != -100
            tot += float(torch.nn.functional.cross_entropy(logits[m], tgt[m], reduction="sum")); n += int(m.sum())
    return tot / max(n, 1)


def margin(model, tok, good, bad):
    return _nll(model, tok, bad) - _nll(model, tok, good)


def units(n_layers):
    return [(L, kind) for L in range(n_layers) for kind in ("attn", "mlp")]


def _params(model, L, kind):
    sub = "self_attn" if kind == "attn" else "mlp"
    names = ATTN if kind == "attn" else MLP
    return {f"model.layers.{L}.{sub}.{p}.weight": dict(model.named_parameters())[f"model.layers.{L}.{sub}.{p}.weight"]
            for p in names}


def contributions(base_dir, new_model, tok, good, bad):
    """Ablate each unit of the update in place (new_model on the GPU), measure the margin, restore."""
    from safetensors.torch import load_file
    import glob
    base = {}
    for f in glob.glob(f"{base_dir}/*.safetensors"):
        base.update(load_file(f))
    new_model.eval()
    full = margin(new_model, tok, good, bad)
    out = {}
    for L, kind in units(new_model.config.num_hidden_layers):
        ps = _params(new_model, L, kind)
        saved = {k: p.detach().clone() for k, p in ps.items()}
        with torch.no_grad():
            for k, p in ps.items():
                p.copy_(base[k].to(p.device, p.dtype))
            m = margin(new_model, tok, good, bad)
            for k, p in ps.items():
                p.copy_(saved[k])
        out[f"{L}.{kind}"] = round(full - m, 6)
        print("CONTRIB", L, kind, out[f"{L}.{kind}"], flush=True)
    return full, out


def push_contrib(base_dir, new_model, contrib, out_dir):
    """theta + delta restricted to the units with a positive measured contribution."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    new_sd = new_model.state_dict()
    keep = {u for u, c in contrib.items() if c > 0}
    with torch.no_grad():
        for n, p in base.named_parameters():
            m = re.match(r"model\.layers\.(\d+)\.(self_attn|mlp)\.", n)
            if m and f"{m.group(1)}.{'attn' if m.group(2) == 'self_attn' else 'mlp'}" in keep:
                p.copy_(new_sd[n].detach().float().cpu())
    base.to(torch.bfloat16).save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(base_dir).save_pretrained(out_dir)
    return sorted(keep, key=lambda u: (int(u.split(".")[0]), u))


def grow_pattern(contrib, top_frac=0.25, hi=64, lo=8):
    """PEFT rank_pattern: rank `hi` in the top-contribution units, `lo` elsewhere."""
    ranked = sorted(contrib, key=lambda u: -contrib[u])
    top = set(ranked[:max(1, int(len(ranked) * top_frac))])
    pat = {}
    for u in contrib:
        L, kind = u.split(".")
        sub, names = ("self_attn", ATTN) if kind == "attn" else ("mlp", MLP)
        for p in names:
            pat[f"layers.{L}.{sub}.{p}"] = hi if u in top else lo
    return pat, sorted(top, key=lambda u: (int(u.split(".")[0]), u))

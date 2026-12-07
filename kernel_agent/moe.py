"""Mixture of LoRA experts with a representation router (user's idea, 7 Dec: "MoE without building it: small fast
tiles of matrices spread through the network that capture different tasks, trained to good code").

Why: one shared update overwrites old skill (v1: L2 1 -> 16/25 but L1 42% -> 8%). Separate experts keep skills apart and
a router inside the model picks per problem (LoRAMoE / MixLoRA / Mixture-of-LoRAs / SLIM in the literature).
  experts  LoRA rank 32 each, in ALL decoder layers (v1 of this design used rank 8 in layers 6-11: too small):
           A single-op: the starting model's own correct kernels on synthetic single-op training tasks
           B fusion:    the best checked fused solution of every L2-style training problem (sft_rows_v3)
           C fix:       verified repair pairs (broken kernel + feedback -> fixed kernel); used only for fix turns
  router   logistic probe on the starting model's hidden state (layer 8, last prompt token) of the OFFICIAL prompt of
           each training problem, label = which expert's data it belongs to (A or B); top-1 at test time
  control  one shared LoRA (rank 96 = same total rank) trained on A + B + C together
Official tests (KernelBench prompt, greedy, official eval): L1 (100) and L2 (1-25) for base, shared, moe.
No KernelBench problem in any training data or router label.

  python -m kernel_agent.moe build --model <dir> --work <dir>
  python -m kernel_agent.moe generate --model <dir> --work <dir> --level 1 --name moe_l1 [--problems 1-25]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random

import torch

from kernel_agent import distill, rsi_loop
from kernel_agent.loop import ROOT, RUNS

KB = pathlib.Path(os.environ.get("KA_KB", "/workspace/KernelBench"))
LAYER = 8


def data_files(out: pathlib.Path):
    """A, B, C training files (task, code[, prev_code, feedback]); B from sft_rows_v3, C from teacher rows."""
    out.mkdir(parents=True, exist_ok=True)
    a = []
    for f in (RUNS / "sdpo/sdpo1_search.jsonl", RUNS / "sdpo/sdpo1_held_before.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r.get("correct") and r["task"].startswith("L0_") and (ROOT / r["code_file"]).exists():
                code = (ROOT / r["code_file"]).read_text().strip()   # native reply format (no format shift)
                a.append({"task": r["task"], "code": code, "response": f"<think>\n\n</think>\n\n```python\n{code}\n```"})
    b = [{"task": r["task"], "code": r["code"], "response": r["response"]} for r in map(json.loads, (ROOT / "kernel_agent/l2s_solutions/sft_rows_v3.jsonl").read_text().splitlines())]
    c = [{"task": r["task"], "code": r["code"], "prev_code": r["prev_code"], "feedback": r["feedback"]}
         for r in map(json.loads, open(os.environ.get("KA_REPAIRS", "/dev/shm/scooby/teacher_rows.jsonl"))) if r.get("src") == "glm_repair"]
    for name, rows in (("A", a), ("B", b), ("C", c), ("ALL", a + b + c)):
        random.Random(0).shuffle(rows)
        (out / f"data_{name}.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    return {"A": len(a), "B": len(b), "C": len(c)}


def official_prompt(src: str) -> str:
    from kernelbench.prompt_constructor_toml import get_prompt_for_backend
    return get_prompt_for_backend(src, backend="triton", option="one_shot", precision="fp32")


def prompt_state(model, tok, src: str):
    kw = {"enable_thinking": False}
    txt = tok.apply_chat_template([{"role": "user", "content": official_prompt(src)}], tokenize=False,
                                  add_generation_prompt=True, **kw)
    ids = tok(txt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    with torch.no_grad():
        return model(input_ids=ids, output_hidden_states=True).hidden_states[LAYER][0, -1].float().cpu()


def build(model_dir: str, work: pathlib.Path):
    from kernel_agent.tasks import get_task
    counts = data_files(work)
    print("MOE_DATA", json.dumps(counts), flush=True)
    # 7 Dec: rank 32 per expert across ALL layers ("spread throughout the network"); rank 8 in layers 6-11 was too small
    # (fusion needs capacity: full FT 16/25 vs LoRA r16 6/25), and routing removes the forgetting risk of big experts.
    # Control: one shared LoRA with the same total rank (96).
    os.environ.pop("KA_LORA_LAYERS", None)
    for name, rank in (("A", 32), ("B", 32), ("C", 32), ("ALL", 96)):
        os.environ["KA_LORA"] = str(rank)
        distill.LORA_R = rank
        m, tok = distill.train("B", model_dir, work / f"train_{name}", seed=0, epochs_override=3,
                               data_file=str(work / f"data_{name}.jsonl"), save=False)
        m.save_pretrained(work / f"expert_{name}"); tok.save_pretrained(work / f"expert_{name}")
        del m; rsi_loop._free()
        print("MOE_EXPERT", name, flush=True)
    # router: states of the official-format prompts of the A / B training problems (base model)
    base, tok = rsi_loop._load(model_dir)
    X, y = [], []
    for lab, f in ((0, "data_A.jsonl"), (1, "data_B.jsonl")):
        tasks = sorted({json.loads(l)["task"] for l in (work / f).read_text().splitlines() if l.strip()})
        for t in tasks:
            try:
                X.append(prompt_state(base, tok, get_task(t).source)); y.append(lab)
            except Exception:
                pass
    X = torch.stack(X); y = torch.tensor(y)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    W = torch.zeros(X.shape[1], 2, requires_grad=True); bb = torch.zeros(2, requires_grad=True)
    opt = torch.optim.Adam([W, bb], lr=1e-2)
    idx = list(range(len(y))); random.Random(0).shuffle(idx); cut = int(0.8 * len(idx))
    tr, va = idx[:cut], idx[cut:]
    for _ in range(300):
        loss = torch.nn.functional.cross_entropy(((X[tr] - mu) / sd) @ W + bb, y[tr]) + 1e-2 * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    acc = float(((((X[va] - mu) / sd) @ W + bb).argmax(1) == y[va]).float().mean())
    torch.save({"W": W.detach(), "b": bb.detach(), "mu": mu, "sd": sd, "layer": LAYER}, work / "router.pt")
    print("MOE_ROUTER", json.dumps({"problems": len(y), "held_out_acc": round(acc, 3)}), flush=True)


def generate(model_dir: str, work: pathlib.Path, level: int, name: str, problems: str | None):
    """Official KernelBench generation (prompt, greedy, extraction as kb_generate) with top-1 routing to expert A or B."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kernelbench.utils import extract_first_code
    R = torch.load(work / "router.pt")
    base, tok = rsi_loop._load(model_dir)
    experts = {k: AutoModelForCausalLM.from_pretrained(work / f"expert_{k}", dtype=torch.bfloat16).cuda().eval() for k in ("A", "B")}
    probs = sorted((KB / "KernelBench" / f"level{level}").glob("*.py"), key=lambda p: int(p.name.split("_")[0]))
    if problems:
        lo, hi = map(int, problems.split("-"))
        probs = [p for p in probs if lo <= int(p.name.split("_")[0]) <= hi]
    out = KB / "runs" / name; out.mkdir(parents=True, exist_ok=True)
    routes = {}
    for p in probs:
        src = p.read_text()
        h = prompt_state(base, tok, src)
        k = "AB"[int((((h - R["mu"]) / R["sd"]) @ R["W"] + R["b"]).argmax())]
        routes[p.name] = k
        txt = tok.apply_chat_template([{"role": "user", "content": official_prompt(src)}], tokenize=False,
                                      add_generation_prompt=True, enable_thinking=False)
        enc = tok(txt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = experts[k].generate(**enc, max_new_tokens=4096, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        code = extract_first_code(tok.decode(g[0, enc.input_ids.shape[1]:], skip_special_tokens=True), ["python", "cpp"])
        if code:
            (out / f"level_{level}_problem_{int(p.name.split('_')[0])}_sample_0_kernel.py").write_text(code)
    (out / "routes.json").write_text(json.dumps(routes, indent=1))
    print("MOE_ROUTES", json.dumps({"A": sum(v == "A" for v in routes.values()), "B": sum(v == "B" for v in routes.values())}), flush=True)


def score(name: str, problems: str | None) -> dict:
    """official correctness from KernelBench's eval_results.json (fast_0 over the problems asked for)."""
    R = json.loads((KB / "runs" / name / "eval_results.json").read_text())
    ok = {}
    for pid, v in R.items():
        v = v[0] if isinstance(v, list) else v.get("0", v)
        ok[int(pid)] = bool(v.get("correctness"))
    if problems:
        lo, hi = map(int, problems.split("-"))
        ok = {p: c for p, c in ok.items() if lo <= p <= hi}
    n = (int(problems.split("-")[1]) - int(problems.split("-")[0]) + 1) if problems else 100
    return {"run": name, "correct": sum(ok.values()), "of": n, "problems": sorted(p for p, c in ok.items() if c)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "generate", "score"])
    ap.add_argument("--model")
    ap.add_argument("--work", default=str(RUNS / "moe"))
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--name")
    ap.add_argument("--problems", default=None)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.model, pathlib.Path(a.work))
    elif a.cmd == "generate":
        generate(a.model, pathlib.Path(a.work), a.level, a.name, a.problems)
    else:
        print("MOE_SCORE", json.dumps(score(a.name, a.problems)), flush=True)

"""Part 1: can a small model learn to write kernels from a big model's CHECKED answers?

  teacher  gpt-oss-20b wrote kernels for the 79 training tasks (runs/distill_teacher.jsonl);
           only kernels the checker accepted become training data (rejection sampling, as in ReST-EM)
  2x2 design:                answers only   answers + improvement steps
    tiny, from scratch           A                    D
    0.5B pretrained coder        B                    C
  (tiny = Qwen2-style, 6 layers, random weights; 0.5B = Qwen2.5-Coder-0.5B-Instruct)
Both are tested on the 20 held-out tasks with the same checker, 1 try, k samples per task.

Decision rule (written before the results): if A gets ~0% correct while B gets >0%, training
from scratch is not viable at this data/compute budget, and B is "our own model" going forward.

  python -m kernel_agent.distill data
  python -m kernel_agent.distill train --student B --base /path/Qwen2.5-Coder-0.5B-Instruct
  python -m kernel_agent.distill train --student A --base /path/Qwen2.5-Coder-0.5B-Instruct   # tokenizer only
  python -m kernel_agent.distill eval  --student B
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

import torch

from kernel_agent import prompts
from kernel_agent.loop import RUNS, _log, run_checker
from kernel_agent.tasks import EVAL_TASKS, get_task

DATA = RUNS / "distill_data.jsonl"
STEPS = RUNS / "distill_steps.jsonl"
MAX_PER_TASK = 3
MAX_LEN = int(__import__("os").environ.get("KA_MAX_LEN", "3072"))   # L2/L3 runs use 8192 (longer tasks)
# LoRA (5 Dec): train only small low-rank adapters (~1.7% of the 0.5B's weights) instead of every weight. Added after
# the fixed trainer memorised the training set (train loss 0.07, held-out loss best after 1-2 epochs, test score flat).
LORA_R = int(__import__("os").environ.get("KA_LORA", "0"))
LR = __import__("os").environ.get("KA_LR")             # learning-rate override (e.g. a lower one against overfitting)
QLORA = __import__("os").environ.get("KA_QLORA") == "1"   # QLoRA: LoRA on a 4-bit (NF4) frozen base (Dettmers 2023)
DORA = __import__("os").environ.get("KA_DORA") == "1"     # DoRA: weight-decomposed LoRA (Liu et al. 2024)
NEFT = float(__import__("os").environ.get("KA_NEFT", "0"))  # NEFTune noise alpha (Jain et al. 2023), training only


def _lora_config():
    import os
    import peft
    pat = json.loads(open(os.environ["KA_LORA_PATTERN"]).read()) if os.environ.get("KA_LORA_PATTERN") else {}
    # KA_LORA_PATTERN (7 Dec, prune-and-grow): per-module ranks {"layers.5.mlp.up_proj": 64, ...}, alpha = 2 x rank
    return peft.LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.05, task_type="CAUSAL_LM", use_dora=DORA,
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                           rank_pattern=pat, alpha_pattern={k: 2 * v for k, v in pat.items()},
                           # KA_LORA_LAYERS="6-11" (7 Dec, LoRA experts): adapters only in these decoder layers
                           layers_to_transform=(list(range(*[int(x) + i for i, x in enumerate(os.environ["KA_LORA_LAYERS"].split("-"))]))
                                                if os.environ.get("KA_LORA_LAYERS") else None))


def build_data(sources: list[str] | None = None) -> list[dict]:
    """sources: run names under runs/ (default: distill_teacher). Kernels from every teacher are pooled;
    each example records which run it came from."""
    rows = []
    for name in sources or ["distill_teacher"]:
        f = RUNS / f"{name}.jsonl"
        if f.exists():
            rows += [dict(json.loads(l), _source=name) for l in f.read_text().splitlines() if l.strip()]
    by_task: dict[str, list[str]] = {}
    for r in rows:
        if r.get("result", {}).get("correct") and r.get("code_file"):
            code = (RUNS.parent.parent / r["code_file"]).read_text()
            lst = by_task.setdefault(r["task"], [])
            if code not in lst and len(lst) < MAX_PER_TASK:
                lst.append(code)
    out = []
    for task, codes in sorted(by_task.items()):
        for c in codes:
            out.append({"task": task, "code": c})
    DATA.write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(f"{len(out)} examples from {len(by_task)} of 79 training tasks -> {DATA}")
    return out


def build_steps(sources: list[str] | None = None) -> list[dict]:
    """Improvement steps for student C, taken from the teachers' own episodes:
    try t (failed, or correct but slower) + the checker's feedback  ->  try t+1 (correct, and faster if t was correct).
    Only REAL improvements count: the next try must pass every hidden test."""
    eps: dict[tuple, list[dict]] = {}
    for name in sources or ["distill_teacher"]:
        f = RUNS / f"{name}.jsonl"
        if f.exists():
            for l in f.read_text().splitlines():
                r = json.loads(l)
                if r.get("episode"):
                    eps.setdefault((name, r["episode"]), []).append(r)
    out = []
    for turns in eps.values():
        turns.sort(key=lambda r: r["turn"])
        for a, b in zip(turns, turns[1:]):
            ra, rb = a.get("result", {}), b.get("result", {})
            if not (a.get("code_file") and b.get("code_file") and rb.get("correct")):
                continue
            if ra.get("correct") and (rb.get("speedup_eager") or 0) <= (ra.get("speedup_eager") or 0):
                continue                                    # correct -> correct only counts if it got faster
            root = RUNS.parent.parent
            out.append({"task": a["task"], "prev_code": (root / a["code_file"]).read_text(),
                        "feedback": ra.get("feedback", ""), "code": (root / b["code_file"]).read_text(),
                        "kind": "speedup" if ra.get("correct") else "fix"})
    STEPS.write_text("\n".join(json.dumps(x) for x in out) + "\n")
    print(f"{len(out)} improvement steps ({sum(x['kind'] == 'fix' for x in out)} fixes, "
          f"{sum(x['kind'] == 'speedup' for x in out)} speed-ups) -> {STEPS}")
    return out


def _messages(task_name: str) -> list[dict]:
    t = get_task(task_name)                             # full name works for every level
    return [prompts.system_prompt("NVIDIA GPU (strict FP32)"), prompts.first_turn(t.prompt_source())]


def _encode(tok, task: str, code: str, prev_code: str | None = None, feedback: str | None = None,
            plan: str | None = None, response: str | None = None):
    msgs = _messages(task)
    if prev_code is not None:                           # an improvement step: same format the agent loop uses
        msgs += [{"role": "assistant", "content": f"```python\n{prev_code.strip()}\n```"},
                 prompts.next_turn(feedback or "")]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    a = (f"Plan:\n{plan.strip()}\n\n" if plan else "") + f"```python\n{code.strip()}\n```" + tok.eos_token   # plan: reason.py
    if response is not None:                            # self-training: the model's own full reply, unchanged
        a = response + tok.eos_token                    # (rsi_loop; stripping it to code shifted the format)
    pi, ai = tok(p, add_special_tokens=False)["input_ids"], tok(a, add_special_tokens=False)["input_ids"]
    if len(pi) + len(ai) > MAX_LEN:                     # never train on a cut-off answer (half a kernel; an
        return None                                     # answer cut to nothing even gives a NaN loss)
    return torch.tensor(pi + ai), torch.tensor([-100] * len(pi) + ai)


def _merged(model, base: str | None = None):
    """a plain model with the LoRA adapters added into its weights (the training model is left as it is).
    QLoRA: the adapters are merged into the full-precision base, as QLoRA models are deployed."""
    import copy
    if not LORA_R:
        return model
    if not QLORA:
        return copy.deepcopy(model).merge_and_unload()
    import peft
    from transformers import AutoModelForCausalLM
    full = AutoModelForCausalLM.from_pretrained(base or model.peft_config["default"].base_model_name_or_path,
                                                dtype=torch.bfloat16)
    full = peft.get_peft_model(full, _lora_config())
    full.load_state_dict({k: v for k, v in model.state_dict().items() if "lora_" in k}, strict=False)
    return full.merge_and_unload().cuda()


def _save(model, tok, out, base: str | None = None):
    """weights saved in bf16 (half the disk); training itself keeps fp32 master weights"""
    model = _merged(model, base)
    model.save_pretrained(out, state_dict={k: v.to(torch.bfloat16) for k, v in model.state_dict().items()})
    tok.save_pretrained(out)


def _val_loss(model, enc_val) -> float:
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ls = [model(input_ids=i[None].cuda(), labels=l[None].cuda()).loss.item() for i, l in enc_val]
    model.train()
    return sum(ls) / len(ls)


def train(student: str, base: str, out: pathlib.Path, seed: int = 0, init: str | None = None,
          extra: list[str] | None = None, epochs_override: int | None = None,
          data_file: str | None = None, steps_file: str | None = None, val_file: str | None = None,
          save: bool = True):
    """init: continue from an existing student folder (a new version is saved to `out`, the old one is kept).
    extra: more example files (e.g. runs/correct_r1_steps.jsonl), added to the student's usual data.
    data_file / steps_file: use these instead of the default DATA / STEPS (e.g. a dataset.py build).
    val_file: held-out examples; their loss is measured every epoch and the BEST epoch is the one saved.
    save=False: the best epoch is kept in CPU memory instead of on disk and (model, tokenizer) is returned
    (the shared /home disk cannot hold a trained 1.5B model; only the logs are written)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed); random.seed(seed)
    tok = AutoTokenizer.from_pretrained(base)
    if init:                                            # continue an existing student (rounds)
        model = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32)
        lr, epochs = (2e-5, 2) if student in ("B", "C") else (5e-4, 10)
    elif student in ("B", "C") and QLORA:
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(base, device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
        lr, epochs = 2e-5, 3
    elif student in ("B", "C"):                        # C = B's recipe + improvement steps
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
        lr, epochs = 2e-5, 3
    else:  # A and D: same family, tiny, random weights: knows nothing about code or English
        base_cfg = AutoConfig.from_pretrained(base)
        small = dict(hidden_size=384, intermediate_size=1536, num_hidden_layers=6, num_attention_heads=6,
                     num_key_value_heads=2, tie_word_embeddings=True)
        if getattr(base_cfg, "layer_types", None):      # newer transformers validate one entry per layer,
            small["layer_types"] = base_cfg.layer_types[:6]   # so every size field is set in ONE call
        if hasattr(base_cfg, "max_window_layers"):
            small["max_window_layers"] = min(base_cfg.max_window_layers, 6)
        cfg = AutoConfig.from_pretrained(base, **small)
        model = AutoModelForCausalLM.from_config(cfg)
        lr, epochs = 5e-4, 30
    model.gradient_checkpointing_enable()             # trade compute for memory on the shared GPU
    model.config.use_cache = False
    if not QLORA:
        model.cuda()
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    if LORA_R:
        import peft
        if QLORA:
            model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.enable_input_require_grads()             # needed with gradient checkpointing + frozen weights
        model = peft.get_peft_model(model, _lora_config())
        lr = 2e-4                                      # usual LoRA learning rate (adapters start at zero)
    if NEFT:                                           # uniform noise on input embeddings, scaled alpha/sqrt(L*d)
        def _neft(mod, inp, out):
            if mod.training:
                return out + torch.zeros_like(out).uniform_(-1, 1) * NEFT / (out.shape[1] * out.shape[2]) ** 0.5
            return out
        model.get_input_embeddings().register_forward_hook(_neft)
    if LR:
        lr = float(LR)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    data = [json.loads(l) for l in pathlib.Path(data_file or DATA).read_text().splitlines() if l.strip()]
    if student in ("C", "D"):                          # C = B + steps, D = A + steps (2x2 design)
        sf = pathlib.Path(steps_file or STEPS)
        data = data + [json.loads(l) for l in sf.read_text().splitlines() if l.strip()]
    for f in extra or []:
        data = data + [json.loads(l) for l in pathlib.Path(f).read_text().splitlines() if l.strip()]
    if epochs_override:
        epochs = epochs_override
    enc = [_encode(tok, d["task"], d["code"], d.get("prev_code"), d.get("feedback"), d.get("plan"), d.get("response")) for d in data]
    skipped = sum(e is None for e in enc)
    enc = [e for e in enc if e is not None]
    print(f"{len(enc)} examples fit in {MAX_LEN} tokens, {skipped} longer ones skipped", flush=True)
    enc_val = []
    if val_file:
        vd = [json.loads(l) for l in pathlib.Path(val_file).read_text().splitlines() if l.strip()]
        enc_val = [e for e in (_encode(tok, d["task"], d["code"], d.get("prev_code"), d.get("feedback"), d.get("plan"))
                               for d in vd) if e is not None]
    best = float("inf")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    accum, step, t0, log = 8, 0, time.time(), []
    total = epochs * len(enc) // accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 10)))
    for ep in range(epochs):
        random.shuffle(enc)
        run = 0.0
        for i, (ids, labels) in enumerate(enc):
            # bf16 maths, fp32 master weights: with bf16 weights an AdamW step of ~lr=2e-5 is below half a bf16 step
            # for most weights (abs ~0.01) and is rounded away; the v2 student had only 18% of weights changed.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss =model(input_ids=ids[None].cuda(), labels=labels[None].cuda()).loss / accum
            loss.backward()
            run += loss.item() * accum
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
        log.append({"epoch": ep, "loss": run / len(enc), "seconds": round(time.time() - t0, 1)})
        if enc_val:
            log[-1]["val_loss"] = _val_loss(model, enc_val)
            if log[-1]["val_loss"] < best:              # early stopping: keep only the best epoch on disk
                best = log[-1]["val_loss"]; log[-1]["saved"] = True
                out.mkdir(parents=True, exist_ok=True)
                if save:
                    _save(model, tok, out, base)
                else:
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                                  if not LORA_R or "lora_" in k}
        print(log[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    if not enc_val and save:
        _save(model, tok, out, base)
    (out / "train_log.json").write_text(json.dumps({"student": student, "params": n_params, "trainable": n_trainable, "lora_r": LORA_R,
                                                     "qlora": QLORA, "dora": DORA, "neftune_alpha": NEFT, "examples": len(enc), "skipped_too_long": skipped, "max_len": MAX_LEN,
                                                     "data_file": str(data_file or DATA), "val_examples": len(enc_val),
                                                     "best_val_loss": best if enc_val else None, "seed": seed,
                                                     "lr": lr, "epochs": epochs, "log": log}, indent=1))
    print(f"student {student}: {n_params/1e6:.1f}M params, {'saved to ' + str(out) if save else 'kept in memory'}")
    if not save:
        if enc_val:
            model.load_state_dict(best_state, strict=not LORA_R)
        model = _merged(model, base) if QLORA else (model.merge_and_unload() if LORA_R else model)
        model.config.use_cache = True
        return model.to(torch.bfloat16).eval(), tok


def evaluate(student: str, model_dir: pathlib.Path, k: int = 2):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16).cuda().eval()
    exp = f"distill_eval_{student}"
    log_path, code_dir, cache = RUNS / f"{exp}.jsonl", RUNS / exp, RUNS / "baseline_cache.json"
    code_dir.mkdir(parents=True, exist_ok=True)
    for tid in EVAL_TASKS:
        task = get_task(tid)
        p = tok.apply_chat_template(_messages(task.name), tokenize=False, add_generation_prompt=True)
        ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        for s in range(k):
            torch.manual_seed(1000 + s)
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=2048, do_sample=True, temperature=0.7, top_p=0.95,
                                     pad_token_id=tok.eos_token_id)
            text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            code = prompts.extract_code(text)
            path = code_dir / f"{task.name}__{student}__s{s}.py"
            if code is None:
                res = {"stage": "no_code", "correct": False}
            else:
                path.write_text(code)
                res = run_checker(tid, path, cache)
            _log(log_path, dict(experiment=exp, task=task.name, arm=student, seed=s, turn=1,
                                code_file=str(path.relative_to(RUNS.parent.parent)) if code else None,
                                result=res, time=time.time()))
            print(task.name, student, s, res.get("stage"), res.get("speedup_eager"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "steps", "train", "eval", "train-eval"])
    ap.add_argument("--student", choices=["A", "B", "C", "D"])
    ap.add_argument("--base", default="")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--sources", default="distill_teacher", help="comma list of teacher run names")
    ap.add_argument("--init", default=None, help="continue from this student folder")
    ap.add_argument("--extra", default="", help="comma list of extra example .jsonl files")
    ap.add_argument("--name", default=None, help="output folder name under runs/ (default student_<S>)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--data", default=None, help="training examples file (default runs/distill_data.jsonl)")
    ap.add_argument("--steps-file", default=None)
    ap.add_argument("--val", default=None, help="held-out examples for early stopping")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = RUNS / (a.name or f"student_{a.student}")
    if a.cmd == "data":
        build_data(a.sources.split(","))
    elif a.cmd == "steps":
        build_steps(a.sources.split(","))
    elif a.cmd == "train":
        train(a.student, a.base, out, seed=a.seed, init=a.init, extra=[x for x in a.extra.split(",") if x],
              epochs_override=a.epochs, data_file=a.data, steps_file=a.steps_file, val_file=a.val)
    elif a.cmd == "train-eval":                        # train, score with the validation protocol, keep no weights
        from kernel_agent import pgates
        m = train(a.student, a.base, out, seed=a.seed, init=a.init, extra=[x for x in a.extra.split(",") if x],
                  epochs_override=a.epochs, data_file=a.data, steps_file=a.steps_file, val_file=a.val, save=False)
        if __import__("os").environ.get("KA_DPO") == "1":            # preference step on failed vs fixed kernels (dpo.py)
            from kernel_agent import dpo
            model, info = dpo.train_dpo(*m, seed=a.seed)
            (out / "dpo_log.json").write_text(json.dumps(info, indent=1))
            m = (model, m[1])
        if __import__("os").environ.get("KA_GRPO"):      # RL from the checker's reward (grpo.py): correct | speed
            from kernel_agent import grpo
            model, info = grpo.train_grpo(*m, seed=a.seed, phase=__import__("os").environ["KA_GRPO"],
                                          name=out.name.replace("student_", "") + "_grpo")
            (out / "grpo_log.json").write_text(json.dumps(info, indent=1))
            m = (model, m[1])
        pgates.evaluate(m, out.name.replace("student_", ""), a.k)
        if __import__("os").environ.get("KA_RETRY"):     # also: tries with checker feedback (model + tool), in memory
            n = int(__import__("os").environ["KA_RETRY"]); name = out.name.replace("student_", "") + "_retry"
            pgates.evaluate_retry(m, name, a.k, n); pgates.score_retry(name, n)
        pgates.score(out.name.replace("student_", ""), a.k)   # last line printed = the one-try score (read by job logs)
    else:
        evaluate(a.student, out, a.k)


if __name__ == "__main__":
    main()

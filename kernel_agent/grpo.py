"""GRPO: the student learns from many of its OWN tries per task, rewarded by the checker (correct first, then speed).

Why (5 Dec, user's design): verified kernels are scarce, but RL needs only TASKS and a checker, not solution kernels.
Per step, B training tasks x G samples each; every sample is checked; inside each task's group, samples better
than the group mean are made more likely and worse ones less likely (Shao et al. 2024, DeepSeekMath). Evidence for
kernels: TritonRL (arXiv 2510.17891) raised correctness after SFT from 44% to 56% (8B, KernelBench L1, pass@10)
with a hierarchical correctness/speed reward.

Reward (fixed before any run; partial credit is small so "runs but wrong" cannot pay off much):
  no code / not Triton / banned / compile error / crash     0.0
  runs, wrong output                                         0.1
  correct                                                    1.0
  correct + speed (phase "speed" only, needs an unshared GPU for timing):
      1.0 + 0.5 * clip(log2(speedup vs torch.compile), -1, 1)
Reward hacking is the known failure of RL on kernels (TritonRL: calling PyTorch instead of writing a kernel); our
checker already rejects that (hidden values on two shapes, Triton coverage, banned-code scan), and the stage mix is
logged every step so a drift towards "runs but wrong" is visible.

Loss: Dr. GRPO (Liu et al. 2025): advantage = reward - group mean (no division by the std, which over-weights
near-uniform groups) and the sum of token log-probs divided by a constant (no length bias). One update per batch
(on-policy), no KL term (as in DAPO, Yu et al. 2025). Groups with all-equal rewards carry no signal and are
skipped (DAPO dynamic sampling); tasks the student never or always solves are sampled less (curriculum).
LoRA r16 on the SFT student (adapters merged for testing, like dpo.py).

  KA_GRPO=correct KA_GRPO_STEPS=150 python -m kernel_agent.distill train-eval ...   # SFT, then GRPO, then scoring
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch

from kernel_agent import distill, prompts
from kernel_agent.dataset import _op
from kernel_agent.loop import ROOT, RUNS, run_checker
from kernel_agent.star import _val_ops
from kernel_agent.tasks import all_tasks

G = int(os.environ.get("KA_GRPO_G", "8"))               # samples per task
B = int(os.environ.get("KA_GRPO_B", "8"))               # tasks per step
STEPS = int(os.environ.get("KA_GRPO_STEPS", "150"))
LR = float(os.environ.get("KA_GRPO_LR", "2e-5"))
TEMP, CHECK_WORKERS = 1.0, 8                  # 16 parallel checks beside the model ran out of memory
MAX_NEW = int(os.environ.get("KA_GRPO_MAX_NEW", "2048"))   # the 1.7B writes a plan first: 3072


def reward(res: dict, phase: str) -> float:
    if res.get("correct"):
        if phase == "speed" and res.get("speedup_compile"):
            return 1.0 + 0.5 * max(-1.0, min(1.0, math.log2(res["speedup_compile"])))
        return 1.0
    return 0.1 if res.get("stage") == "wrong_output" else 0.0


def task_pool():
    """Training tasks only: synthetic (minus validation ops and near-copies of level-1 problems). KernelBench level 2
    was in this pool until 6 Dec; it is an official TEST set now (user), so it is gone. KA_GRPO_TASKS=<file with one
    task name per line> restricts the pool (e.g. the GRPO half of the L2-style training problems, fuse_sft.py)."""
    from kernel_agent.rsi_loop import l1_clean
    if os.environ.get("KA_GRPO_TASKS"):
        from kernel_agent.tasks import get_task
        return [get_task(n) for n in pathlib.Path(os.environ["KA_GRPO_TASKS"]).read_text().split()]
    val = _val_ops()
    return l1_clean([t for t in all_tasks(0) if _op(t.name) not in val])


def _sample_tasks(pool, stats, rng):
    """Curriculum: weight 1 for tasks with mixed or unknown results, 0.2 for tasks solved always or never (>= 16 tries)."""
    w = []
    for t in pool:
        n, k = stats[t.name]
        w.append(0.2 if n >= 16 and (k == 0 or k == n) else 1.0)
    return rng.choices(pool, weights=w, k=B)


def train_grpo(model, tok, seed: int = 0, phase: str = "correct", name: str = "grpo"):
    import peft
    torch.manual_seed(seed); rng = random.Random(seed)
    log_path, code_dir, cache = RUNS / f"{name}_steps.jsonl", RUNS / name, RUNS / "baseline_cache.json"
    code_dir.mkdir(parents=True, exist_ok=True); log_path.unlink(missing_ok=True)
    model = model.float()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = peft.get_peft_model(model, peft.LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    pool, stats = task_pool(), defaultdict(lambda: [0, 0])
    tok.padding_side = "left"
    t0 = time.time()
    for step in range(STEPS):
        tasks = _sample_tasks(pool, stats, rng)
        prompts_txt = [tok.apply_chat_template(distill._messages(t.name), tokenize=False, add_generation_prompt=True)
                       for t in tasks]
        t_gen = time.time()
        model.eval(); model.config.use_cache = True
        enc = tok(prompts_txt, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=TEMP, top_p=1.0,
                                 num_return_sequences=G, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        model.train(); model.config.use_cache = False
        plen = enc.input_ids.shape[1]
        texts = tok.batch_decode(out[:, plen:], skip_special_tokens=True)

        def check(j):
            t, text = tasks[j // G], texts[j]
            code = prompts.extract_code(text)
            if code is None:
                return {"stage": "no_code", "correct": False}
            path = code_dir / f"s{step}_{t.name}__{j % G}.py"
            path.write_text(code)
            res = run_checker(t.tid, path, cache, timing=False)     # correctness: parallel (shared GPU lock)
            if phase == "speed" and res.get("correct"):             # timing: only correct kernels, one at a time
                res = run_checker(t.tid, path, cache, timing=True)
            path.unlink(missing_ok=True)                  # keep disk use flat; results are in the step log
            return res

        t_check = time.time()
        with ThreadPoolExecutor(CHECK_WORKERS) as ex:
            results = list(ex.map(check, range(len(texts))))
        t_train = time.time()
        rewards = torch.tensor([reward(r, phase) for r in results])
        with (RUNS / f"{name}_texts.jsonl").open("a") as f:   # best and worst reply of each group: read the reasoning
            for b, t in enumerate(tasks):
                rs = rewards[b * G:(b + 1) * G]
                for i in {int(rs.argmax()), int(rs.argmin())}:
                    r = results[b * G + i]
                    f.write(json.dumps({"step": step, "task": t.name, "reward": round(rs[i].item(), 3),
                                        "stage": r.get("stage"), "speedup_compile": r.get("speedup_compile"),
                                        "text": texts[b * G + i]}) + "\n")
        used, loss_sum = 0, 0.0
        opt.zero_grad()
        for b, t in enumerate(tasks):
            rs = rewards[b * G:(b + 1) * G]
            stats[t.name][0] += G; stats[t.name][1] += sum(1 for r in results[b * G:(b + 1) * G] if r.get("correct"))
            ok = torch.tensor([not r.get("infra") for r in results[b * G:(b + 1) * G]])
            if ok.sum() < 2 or rs[ok].max() == rs[ok].min():   # all equal: no signal in this group
                continue
            used += 1
            adv = torch.where(ok, rs - rs[ok].mean(), torch.zeros_like(rs))   # out-of-memory samples: no update
            p_ids = tok(prompts_txt[b], add_special_tokens=False).input_ids     # this prompt, unpadded
            for i in range(G):
                if adv[i] == 0:
                    continue
                ans = out[b * G + i, plen:].tolist()
                if tok.eos_token_id in ans:                   # answer = tokens up to and including the first EOS
                    ans = ans[:ans.index(tok.eos_token_id) + 1]
                elif tok.pad_token_id is not None and tok.pad_token_id in ans:
                    ans = ans[:ans.index(tok.pad_token_id)]
                ids = torch.tensor(p_ids + ans, device="cuda")
                labels = torch.tensor([-100] * len(p_ids) + ans, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids[None]).logits[0, :-1]
                tgt = labels[1:]; m = tgt != -100
                lp = torch.log_softmax(logits[m].float(), -1).gather(1, tgt[m][:, None]).squeeze(1).sum()
                loss = -(adv[i].item() * lp) / (MAX_NEW * B * G)    # Dr. GRPO: constant normaliser
                loss.backward(); loss_sum += loss.item()
        if used:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        st = Counter(r.get("stage") for r in results)
        sp = [r["speedup_compile"] for r in results if r.get("correct") and r.get("speedup_compile")]
        row = {"step": step, "mean_reward": round(rewards.mean().item(), 4),
               "median_speedup_compile_of_correct": round(sorted(sp)[len(sp) // 2], 3) if sp else None,
               "correct_rate": round(sum(r.get("correct", False) for r in results) / len(results), 4),
               "infra_oom": sum(1 for r in results if r.get("infra")),
               "groups_used": used, "stages": dict(st), "loss": loss_sum, "seconds": round(time.time() - t0, 1),
               "gen_s": round(t_check - t_gen), "check_s": round(t_train - t_check), "train_s": round(time.time() - t_train)}
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)
        if (step + 1) % 25 == 0:                          # adapter checkpoints are small (~70 MB)
            model.save_pretrained(str(RUNS / f"{name}_adapter_step{step + 1}"))
    model = model.merge_and_unload().to(torch.bfloat16)
    model.config.use_cache = True
    tok.padding_side = "right"
    return model.eval(), {"phase": phase, "G": G, "B": B, "steps": STEPS, "lr": LR, "log": str(log_path)}

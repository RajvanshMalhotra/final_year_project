"""D4: token-level on-policy distillation (GKD, Agarwal et al. 2024; MiniLLM, Gu et al. 2024;
"on-policy distillation", Thinking Machines 2025).

The student writes its own answer; the teacher scores EVERY token of it. Loss = reverse KL(student || teacher)
over the full vocabulary at each position of the student's own sample. Dense feedback (one signal per token)
instead of one right/wrong per answer.

Teacher = Qwen2.5-Coder-3B-Instruct, run locally: same tokenizer as the 0.5B student, so token scores line up
exactly (GLM via the API uses a different tokenizer).
Before training, `teacher-check` measures the teacher on the 20 validation tasks with the same scoring as
pgates: if the teacher does not beat the student there, D4 cannot help and that is reported.

  python -m kernel_agent.opd teacher-check --teacher <3B dir> --k 8
  python -m kernel_agent.opd train --student runs/student_C_L23 --teacher <3B dir> --steps 300 --name student_C_L23_opd
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

from kernel_agent import distill
from kernel_agent.loop import RUNS
from kernel_agent.tasks import all_tasks


def train(student: str, teacher: str, out, steps: int, seed: int = 0, lr: float = 1e-5, max_new: int = 1024,
          batch: int = 4):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed); rng = random.Random(seed)
    tok = AutoTokenizer.from_pretrained(student)
    s_model = AutoModelForCausalLM.from_pretrained(student, dtype=torch.bfloat16).cuda()
    t_model = AutoModelForCausalLM.from_pretrained(teacher, dtype=torch.bfloat16).cuda().eval()
    s_model.gradient_checkpointing_enable(); s_model.config.use_cache = False
    tasks = [t.name for L in (2, 3) for t in all_tasks(L)]          # training levels only
    opt = torch.optim.AdamW(s_model.parameters(), lr=lr)
    log, t0 = [], time.time()
    for step in range(steps):
        opt.zero_grad()
        tot = 0.0
        for _ in range(batch):
            msgs = distill._messages(rng.choice(tasks))
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            if ids.shape[1] > distill.MAX_LEN - max_new:
                continue
            s_model.eval(); s_model.config.use_cache = True
            with torch.no_grad():                                   # 1. the student writes its own answer
                gen = s_model.generate(ids, max_new_tokens=max_new, do_sample=True, temperature=1.0,
                                       top_p=1.0, pad_token_id=tok.eos_token_id)
            s_model.train(); s_model.config.use_cache = False
            n = ids.shape[1]
            with torch.no_grad():                                   # 2. the teacher scores every token
                t_logits = t_model(gen).logits[0, n - 1:-1].float()
            s_logits = s_model(gen).logits[0, n - 1:-1].float()
            V = min(s_logits.shape[-1], t_logits.shape[-1])         # same tokenizer; vocab padding may differ
            ls, lt = F.log_softmax(s_logits[:, :V], -1), F.log_softmax(t_logits[:, :V], -1)
            loss = (ls.exp() * (ls - lt)).sum(-1).mean() / batch    # 3. reverse KL(student || teacher)
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(s_model.parameters(), 1.0)
        opt.step()
        log.append({"step": step, "reverse_kl": tot, "seconds": round(time.time() - t0, 1)})
        if step % 10 == 0:
            print(log[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    s_model.save_pretrained(out); tok.save_pretrained(out)
    (out / "train_log.json").write_text(json.dumps({"method": "on-policy distillation (reverse KL, full vocab)",
                                                     "student": str(student), "teacher": str(teacher),
                                                     "steps": steps, "batch": batch, "lr": lr, "log": log}, indent=1))
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["teacher-check", "train"])
    ap.add_argument("--student", default=str(RUNS / "student_C_L23"))
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--name", default="student_C_L23_opd")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "teacher-check":
        from kernel_agent.pgates import evaluate
        evaluate(a.teacher, "opd_teacher_check", a.k)               # same scoring as the principle-gates pilot
    else:
        train(a.student, a.teacher, RUNS / a.name, a.steps, seed=a.seed)


if __name__ == "__main__":
    main()

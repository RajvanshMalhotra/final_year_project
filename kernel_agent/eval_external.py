"""Score an outside model (e.g. a published Triton model from Hugging Face) with OUR protocol: the 20 validation
tasks, k samples each, the strict correctness checker, logged in the same format as pgates.evaluate so that
pgates.score gives directly comparable numbers.

Two prompt modes, both reported:
  ours  the prompt and sampling our students are tested with (distill._messages; temperature 0.7, top-p 0.95,
        2048 new tokens)
  card  the prompt and sampling a model card describes, for models trained on their own format. For
        cgpadwick2020/qwen3-*-triton-*: user message "Here is the reference PyTorch module. ..." + the module +
        "Write `ModelNew` as specified."; chat template with thinking off (empty think block); temperature 0.6,
        top-k 20, top-p 0.95; 4096 new tokens (their training length). Their system prompt is not published, so
        this mode is only an approximation of their setup.

  python -m kernel_agent.eval_external --model /workspace/models/qwen3-1.7b-triton-grpo-run10 --name ext_grpo10_card --mode card
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import torch

from kernel_agent import distill, pgates, prompts
from kernel_agent.loop import ROOT, RUNS, _log, run_checker
from kernel_agent.tasks import EVAL_TASKS, all_tasks, get_task

CARD_HEAD = ("Here is the reference PyTorch module. `get_inputs()` and `get_init_inputs()` show how it will be "
             "constructed and called.")
CARD_TAIL = "Write `ModelNew` as specified."


def _prompt(tok, task, mode: str) -> str:
    if mode == "ours":
        return tok.apply_chat_template(distill._messages(task.name), tokenize=False, add_generation_prompt=True)
    msg = [{"role": "user", "content": f"{CARD_HEAD}\n\n```python\n{task.prompt_source().strip()}\n```\n\n{CARD_TAIL}"}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def run(model_dir: str, name: str, mode: str, k: int, tasks: str = "val"):
    ids = EVAL_TASKS if tasks == "val" else [t.tid for t in all_tasks(6)]   # real: kernel_agent/real_tasks.py
    from transformers import AutoModelForCausalLM, AutoTokenizer
    log_path = RUNS / f"{name}.jsonl"
    log_path.unlink(missing_ok=True)
    code_dir = RUNS / name; code_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    cache = RUNS / "baseline_cache.json"
    gen_kw = (dict(max_new_tokens=2048, temperature=0.7, top_p=0.95) if mode == "ours"
              else dict(max_new_tokens=4096, temperature=0.6, top_k=20, top_p=0.95))

    def check(tid, task, i, text):
        code = prompts.extract_code(text)
        path = code_dir / f"{task.name}__k{i}.py"
        if code is None:
            res = {"stage": "no_code", "correct": False}
        else:
            path.write_text(code)
            res = run_checker(tid, path, cache, timing=False)
        _log(log_path, dict(experiment=name, task=task.name, tid=tid, sample=i, result=res, mode=mode,
                            code_file=str(path.relative_to(ROOT)) if code else None))

    with ThreadPoolExecutor(8) as pool:
        futs = []
        for j, tid in enumerate(ids):
            task = get_task(tid)
            ids = tok(_prompt(tok, task, mode), return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            torch.manual_seed(1000 + j)                    # same seeds as pgates.evaluate
            with torch.no_grad():
                gen = model.generate(ids, do_sample=True, num_return_sequences=k, pad_token_id=tok.eos_token_id,
                                     **gen_kw)
            for i in range(k):
                futs.append(pool.submit(check, tid, task, i, tok.decode(gen[i, ids.shape[1]:], skip_special_tokens=True)))
        for f in futs:
            f.result()
    pgates.score(name, k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", choices=["ours", "card"], default="ours")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tasks", choices=["val", "real"], default="val")
    a = ap.parse_args()
    run(a.model, a.name, a.mode, a.k, a.tasks)

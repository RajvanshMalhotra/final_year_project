"""Self-training (STaR / ReST-EM expert iteration): the student learns from its OWN checker-verified kernels.

One round:
  1. sample: the student writes k kernels per training task (synthetic level 0 + KernelBench level 2; never level 1,
     never the synthetic ops held out for validation)
  2. check: the strict checker (correctness only) tests every kernel
  3. build: its correct kernels join the teacher data under the same filters as dataset.py; the student's own kernels
     come first, so on a task it solves its own style replaces the teacher's (max 3 per task)
  4. train a new student from the base model on that set (same recipe, validation set and seeds as v2), then score
     it with the same protocol (pgates eval-one)
Zero API cost. References: STaR (Zelikman et al. 2022), ReST-EM (Singh et al. 2023).

  python -m kernel_agent.star sample --model runs/student_v2_s0 --round 1 --k 8
  python -m kernel_agent.star build  --round 1
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from kernel_agent import dataset, distill, prompts
from kernel_agent.loop import ROOT, RUNS, _log, run_checker
from kernel_agent.tasks import all_tasks

TEACHER_SOURCES = ["teacher_glm_synth", "teacher_glm_l2", "teacher_glm_l3"]


def _val_ops() -> set[str]:
    return set(json.loads((RUNS / "ds_v2_card.json").read_text())["val_ops"])


def round_tasks():
    val = _val_ops()
    return [t for t in all_tasks(0) if dataset._op(t.name) not in val] + all_tasks(2)


def _generate(model_dir: str, texts: list[str], k: int, seed: int) -> list[list[str]]:
    """k samples per prompt. vLLM when it loads (much faster), else transformers; which one ran is logged."""
    try:
        from vllm import LLM, SamplingParams
        llm = LLM(model=model_dir, dtype="bfloat16", gpu_memory_utilization=0.25, max_model_len=8192, seed=seed, enforce_eager=True)
        sp = SamplingParams(n=k, temperature=0.8, top_p=0.95, max_tokens=2048, seed=seed)
        outs = llm.generate(texts, sp)
        print("sampler: vllm", flush=True)
        return [[c.text for c in o.outputs] for o in outs]
    except Exception as e:                                # noqa: BLE001 - fall back, but say why
        print(f"sampler: transformers (vllm failed: {type(e).__name__}: {str(e)[:200]})", flush=True)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    res = []
    for j, t in enumerate(texts):
        ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        torch.manual_seed(seed + j)
        with torch.no_grad():
            g = model.generate(ids, max_new_tokens=2048, do_sample=True, temperature=0.8, top_p=0.95,
                               num_return_sequences=k, pad_token_id=tok.eos_token_id)
        res.append([tok.decode(g[i, ids.shape[1]:], skip_special_tokens=True) for i in range(k)])
    del model; torch.cuda.empty_cache()
    return res


def sample(model_dir: str, rnd: int, k: int):
    from transformers import AutoTokenizer
    name = f"star_r{rnd}_samples"
    log_path, code_dir, cache = RUNS / f"{name}.jsonl", RUNS / name, RUNS / "baseline_cache.json"
    code_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if log_path.exists():                                 # resume after a stop
        done = {(r["task"], r["sample"]) for r in map(json.loads, log_path.read_text().splitlines()) if r}
    tasks = [t for t in round_tasks() if any((t.name, i) not in done for i in range(k))]
    print(f"round {rnd}: {len(tasks)} tasks to sample, k={k}", flush=True)
    if not tasks:
        return
    tok = AutoTokenizer.from_pretrained(model_dir)
    texts = [tok.apply_chat_template(distill._messages(t.name), tokenize=False, add_generation_prompt=True)
             for t in tasks]
    gens = _generate(model_dir, texts, k, seed=rnd)

    def check(t, i, text):
        if (t.name, i) in done:
            return
        code = prompts.extract_code(text)
        path = code_dir / f"{t.name}__k{i}.py"
        if code is None:
            res = {"stage": "no_code", "correct": False}
        else:
            path.write_text(code)
            res = run_checker(t.tid, path, cache, timing=False)
        _log(log_path, dict(experiment=name, task=t.name, tid=t.tid, sample=i, result=res,
                            code_file=str(path.relative_to(ROOT)) if code else None))

    with ThreadPoolExecutor(4) as ex:
        for f in [ex.submit(check, t, i, g) for t, gs in zip(tasks, gens) for i, g in enumerate(gs)]:
            f.result()
    rows = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    ok = [r for r in rows if r["result"].get("correct")]
    print(json.dumps({"round": rnd, "samples": len(rows), "correct": len(ok),
                      "tasks_with_correct": len({r["task"] for r in ok}),
                      "level0_tasks_with_correct": len({r["task"] for r in ok if r["task"].startswith("L0_")})}))


def build(rnd: int):
    """Student's own verified kernels first, then the teacher's; validation ops fixed to v2's (same val set)."""
    return dataset.build(f"star{rnd}", [f"star_r{rnd}_samples"] + TEACHER_SOURCES, max_l23=0.3,
                         val_ops=_val_ops())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "build"])
    ap.add_argument("--model")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--k", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "sample":
        sample(a.model, a.round, a.k)
    else:
        build(a.round)

"""The SCOOBY kernel agent on OFFICIAL KernelBench: several verified tries per problem, then "make it faster".

The product setting (6 Dec): a model alone writes one kernel; the agent writes several, runs KernelBench's own
evaluation on each (correctness on random inputs, then timing), keeps the fastest correct one, and then asks the
model for a faster version (or, when nothing is correct yet, a fix, showing KernelBench's error message). Published
kernel agents report this setting separately from one-shot generation; so do we:
  one-shot  official protocol (kb_generate: official prompt, greedy, one sample)  -> its own row
  agent     this file: N sampled tries + R refine tries per problem, every try verified by execution
Final numbers: the chosen kernel of every problem is written as sample 0 of run <name> and scored by KernelBench's
own eval_from_generations (fp32, tolerance 1e-4, 5 correctness and 100 timing trials), so the agent's speed claims
come from the official evaluation, not from the agent's own timings. Reported for all 100 problems and for the 80
outside our 20 selection tasks.

  python -m kernel_agent.kb_agent --model /workspace/models/qwen3-1.7b-triton-grpo-run10 --name agent_grpo10 \
      --n 4 --refine 4
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
KB = pathlib.Path(os.environ.get("KA_KB", "/workspace/KernelBench"))
ENV = dict(os.environ, PYTHONPATH=f"{KB / 'src'}:{ROOT}:{os.environ.get('PYTHONPATH', '')}")

REFINE = ("\n\nHere is a CORRECT Triton implementation (verified on random inputs):\n```python\n{code}\n```\n"
          "It runs in {ms:.4f} ms. PyTorch eager runs in {eager:.4f} ms and torch.compile in {comp:.4f} ms. Write a "
          "FASTER version that stays correct: cut memory traffic, fuse operations into one kernel, choose block sizes "
          "and warps for an H100. Reply with the full ModelNew code.")
FIX = ("\n\nHere is an earlier attempt:\n```python\n{code}\n```\nKernelBench rejected it: {err}\n"
       "Write a corrected version. Reply with the full ModelNew code.")


def eval_one(ref: str, cand: str) -> dict:
    """KernelBench's eval_kernel_against_ref in THIS process (called in a child process: CUDA errors are sticky)."""
    import torch
    from kernelbench.eval import eval_kernel_against_ref
    r = eval_kernel_against_ref(pathlib.Path(ref).read_text(), pathlib.Path(cand).read_text(), num_correct_trials=5,
                                num_perf_trials=30, measure_performance=True, backend="triton",
                                precision=torch.float32, device=torch.device("cuda:0"))
    if r is None:
        return {"compiled": False, "correct": False, "err": "evaluation returned nothing (lock or build failure)"}
    m = r.metadata or {}
    err = next((str(m[k])[:600] for k in ("compilation_error", "runtime_error", "cuda_error", "other_error",
                                           "correctness_issue") if k in m), "")
    if m.get("max_difference"):
        err += f" (max difference {m['max_difference'][:2]})"
    return {"compiled": r.compiled, "correct": r.correctness, "ms": r.runtime if r.correctness else None, "err": err}


def run_eval(ref: pathlib.Path, cand: pathlib.Path) -> dict:
    from kernel_agent.loop import _GpuLock
    with _GpuLock(shared=False):                       # one timed evaluation at a time on this GPU
        try:
            p = subprocess.run([sys.executable, "-m", "kernel_agent.kb_agent", "--eval-one", str(ref), str(cand)],
                               capture_output=True, text=True, timeout=300, env=ENV, cwd=KB)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            return json.loads(line[7:]) if line else {"compiled": False, "correct": False,
                                                      "err": (p.stderr or "no result")[-600:]}
        except subprocess.TimeoutExpired:
            return {"compiled": False, "correct": False, "err": "timed out after 300 s"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-one", nargs=2, default=None)
    ap.add_argument("--model")
    ap.add_argument("--name")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--refine", type=int, default=4)
    ap.add_argument("--problems", default="1-100")
    ap.add_argument("--no-official", action="store_true", help="smoke test: skip the official evaluation")
    a = ap.parse_args()
    if a.eval_one:
        try:
            res = eval_one(*a.eval_one)
        except Exception as e:                         # noqa: BLE001 - reported to the parent
            res = {"compiled": False, "correct": False, "err": f"{type(e).__name__}: {str(e)[:500]}"}
        print("RESULT " + json.dumps(res), flush=True)
        return

    import torch
    sys.path.insert(0, str(KB / "src"))
    from kernelbench.prompt_constructor_toml import get_prompt_for_backend
    from kernelbench.utils import extract_first_code
    from transformers import AutoModelForCausalLM, AutoTokenizer
    lo, hi = map(int, a.problems.split("-"))
    probs = {int(p.name.split("_")[0]): p for p in (KB / "KernelBench/level1").glob("*.py")}
    probs = {k: v for k, v in sorted(probs.items()) if lo <= k <= hi}
    base = {}
    for f, key in (("baseline_time_torch", "eager"), ("baseline_time_torch_compile_inductor_default", "comp")):
        for k, v in json.loads((KB / "results/timing/H100_SXM_vast" / f"{f}.json").read_text())["level1"].items():
            base.setdefault(int(k.split("_")[0]), {})[key] = (v or {}).get("mean")
    out = KB / "runs" / a.name; work = out / "tries"; work.mkdir(parents=True, exist_ok=True)
    log = out / "agent_log.jsonl"
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    qwen3 = "qwen3" in (model.config.model_type or "")

    def gen(user_msgs: list[str], n: int, greedy_first: bool = False) -> list[list[str]]:
        kw = {"enable_thinking": False} if qwen3 else {}
        txt = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True,
                                       **kw) for u in user_msgs]
        outs = [[] for _ in txt]
        for i in range(0, len(txt), 4):
            enc = tok(txt[i:i + 4], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=4096, do_sample=True, temperature=0.7, top_p=0.95,
                                   num_return_sequences=n, pad_token_id=tok.pad_token_id or tok.eos_token_id)
                if greedy_first:
                    gg = model.generate(**enc, max_new_tokens=4096, do_sample=False,
                                        pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for j in range(len(txt[i:i + 4])):
                texts = [tok.decode(x, skip_special_tokens=True) for x in g[j * n:(j + 1) * n, enc.input_ids.shape[1]:]]
                if greedy_first:
                    texts = [tok.decode(gg[j, enc.input_ids.shape[1]:], skip_special_tokens=True)] + texts
                outs[i + j] = [extract_first_code(t, ["python", "cpp"]) or "" for t in texts]
        return outs

    t0 = time.time()
    prompts = {pid: get_prompt_for_backend(p.read_text(), backend="triton", option="one_shot", precision="fp32")
               for pid, p in probs.items()}
    best, last_bad = {}, {}

    def try_all(stage: str, pid: int, codes: list[str]):
        for i, code in enumerate(codes):
            f = work / f"{pid}_{stage}_{i}.py"
            f.write_text(code)
            res = run_eval(probs[pid], f) if code.strip() else {"compiled": False, "correct": False, "err": "no code"}
            with log.open("a") as fh:
                fh.write(json.dumps({"pid": pid, "stage": stage, "try": i, **res}) + "\n")
            if res.get("correct") and res.get("ms") and (pid not in best or res["ms"] < best[pid]["ms"]):
                best[pid] = {"ms": res["ms"], "code": code, "stage": stage}
            elif not res.get("correct") and code.strip():
                last_bad[pid] = (code, res.get("err", ""))

    first = gen([prompts[pid] for pid in probs], a.n, greedy_first=True)   # try 0 = the one-shot greedy kernel
    for pid, codes in zip(probs, first):
        try_all("sample", pid, codes)
    print(f"stage 1: {len(best)}/{len(probs)} problems with a correct kernel, {time.time() - t0:.0f}s", flush=True)
    if a.refine:
        todo = list(probs)
        msgs = []
        for pid in todo:
            b = base.get(pid, {})
            if pid in best and b.get("eager") and b.get("comp"):
                msgs.append(prompts[pid] + REFINE.format(code=best[pid]["code"].strip(), ms=best[pid]["ms"],
                                                         eager=b["eager"], comp=b["comp"]))
            elif pid in last_bad:
                msgs.append(prompts[pid] + FIX.format(code=last_bad[pid][0].strip(), err=last_bad[pid][1][:600]))
            else:
                msgs.append(prompts[pid])
        for pid, codes in zip(todo, gen(msgs, a.refine)):
            try_all("refine", pid, codes)
        print(f"stage 2: {len(best)}/{len(probs)} problems with a correct kernel, {time.time() - t0:.0f}s", flush=True)
    del model; torch.cuda.empty_cache()
    for pid in probs:                                   # the agent's answer per problem -> official evaluation
        f = out / f"level_1_problem_{pid}_sample_0_kernel.py"
        if pid in best:
            f.write_text(best[pid]["code"])
        elif pid in last_bad:
            f.write_text(last_bad[pid][0])
    summary = {"problems": len(probs), "correct_by_agent": len(best), "n": a.n, "refine": a.refine,
               "improved_by_refine": sum(1 for b in best.values() if b["stage"] == "refine"),
               "seconds": round(time.time() - t0)}
    (out / "agent_summary.json").write_text(json.dumps(summary, indent=1))
    print("AGENT", json.dumps(summary), flush=True)
    if a.no_official:
        return
    subprocess.run([sys.executable, "scripts/eval_from_generations.py", f"run_name={a.name}", "dataset_src=local",
                    "level=1", "backend=triton", "precision=fp32", "gpu=H100", 'gpu_arch=["Hopper"]',
                    "num_gpu_devices=1", "timeout=300"], check=True, env=ENV, cwd=KB)
    from kernel_agent.rsi_loop import official_score
    from kernel_agent.tasks import EVAL_TASKS
    o = official_score(a.name, list(EVAL_TASKS)); o.pop("per_problem")
    (out / "official_score.json").write_text(json.dumps(o, indent=1))
    print("OFFICIAL", json.dumps(o), flush=True)


if __name__ == "__main__":
    main()

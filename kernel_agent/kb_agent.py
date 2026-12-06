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

# --prompt detailed (6 Dec, user's idea: "make it faster" is too vague): measured facts about THIS kernel (time vs
# eager and torch.compile, minimum bytes moved, % of the H100 bandwidth limit) plus a concrete H100 checklist.
H100_GBS = 3350.0                                       # H100 SXM HBM3 peak, GB/s
GUIDE = """H100 optimisation checklist (apply what fits this problem):
1. Memory-bound ops (elementwise, reductions, norms, softmax, losses): read each input once, write each output once.
   Fuse every operation into ONE kernel; never write intermediates to global memory; drop copies you do not need
   (.contiguous(), .clone(), extra torch ops in forward). Elementwise: BLOCK_SIZE 1024-8192, num_warps 4-8.
   Row reductions: one program per row, BLOCK = triton.next_power_of_2(row length) if it is <= 16384, else loop over
   chunks keeping accumulators in registers; one pass where possible (online max+sum for softmax, Welford for var).
2. Compute-bound ops (matmul, bmm, conv): tile with tl.dot over BLOCK_M x BLOCK_N x BLOCK_K (e.g. 128x128x32,
   num_warps 8, num_stages 3-4), group program ids along M (GROUP_M = 8) for L2 reuse, accumulate in fp32, and pass
   input_precision="ieee" to tl.dot: the default TF32 rounding breaks the 1e-4 fp32 tolerance.
3. Wrap the kernel in @triton.autotune with 3-6 configs (block sizes, num_warps, num_stages), key = the sizes.
4. Small problems (under ~1M elements): launch overhead dominates; one kernel launch, nothing else in forward.
5. Contiguous vectorised access: offs = pid * BLOCK + tl.arange(0, BLOCK); mask only the tail; use int64 offsets
   when the tensor has more than 2**31 elements.
6. The Triton kernel must do the main computation; do not call PyTorch for it."""
REFINE_DETAILED = ("\n\nHere is a CORRECT Triton implementation (verified on random inputs):\n```python\n{code}\n```\n"
                   "Measured on an H100: it runs in {ms:.4f} ms; PyTorch eager {eager:.4f} ms; torch.compile {comp:.4f} ms. "
                   "Target: faster than {target:.4f} ms.\n"
                   "Data movement: the problem reads and writes at least {mb:.1f} MB, which takes at least {floor:.4f} ms "
                   "at the H100's 3.35 TB/s; your kernel reaches {pct:.0f}% of that bandwidth limit. {diag}\n\n"
                   + GUIDE + "\n\nFirst write a short plan (which checklist items you apply, expected time), then "
                   "the full ModelNew code.")
FIX_DETAILED = ("\n\nHere is an earlier attempt:\n```python\n{code}\n```\nKernelBench rejected it: {err}\n"
                "Common causes: wrong output shape or dtype, a missing mask on the last block, int32 index overflow, "
                "TF32 rounding in tl.dot (use input_precision=\"ieee\"), a reduction over the wrong axis. Find the cause, "
                "then write a corrected version. Reply with the full ModelNew code.")


def diagnose(pct: float, name: str) -> str:
    if any(k in name.lower() for k in ("matmul", "matrix", "conv", "bmm", "gemm")):
        return "This is compute-bound: the bandwidth figure is only a floor; use checklist item 2."
    if pct < 50:
        return "Far below the bandwidth limit: the kernel moves extra data, launches too many kernels, or uses blocks that are too small."
    return "Already near the bandwidth limit: only less data movement (fusion, no copies) or less launch overhead can help."


def io_bytes(ref: str) -> dict:
    """Minimum data movement of a problem: its inputs, parameters and outputs (each read or written once)."""
    import torch
    ns: dict = {}
    exec(compile(pathlib.Path(ref).read_text(), ref, "exec"), ns)
    m = ns["Model"](*ns["get_init_inputs"]()).cuda().eval()
    xs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ns["get_inputs"]()]
    with torch.no_grad():
        out = m(*xs)
    outs = out if isinstance(out, (tuple, list)) else [out]
    t = [x for x in xs if isinstance(x, torch.Tensor)] + list(m.parameters()) + [o for o in outs if isinstance(o, torch.Tensor)]
    return {"bytes": sum(x.numel() * x.element_size() for x in t)}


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


def run_eval(ref: pathlib.Path, cand: pathlib.Path | None = None) -> dict:
    from kernel_agent.loop import _GpuLock
    args = ["--eval-one", str(ref), str(cand)] if cand else ["--io-bytes", str(ref)]
    with _GpuLock(shared=False):                       # one timed evaluation at a time on this GPU
        try:
            p = subprocess.run([sys.executable, "-m", "kernel_agent.kb_agent", *args],
                               capture_output=True, text=True, timeout=300, env=ENV, cwd=KB)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            return json.loads(line[7:]) if line else {"compiled": False, "correct": False,
                                                      "err": (p.stderr or "no result")[-600:]}
        except subprocess.TimeoutExpired:
            return {"compiled": False, "correct": False, "err": "timed out after 300 s"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-one", nargs=2, default=None)
    ap.add_argument("--io-bytes", default=None)
    ap.add_argument("--prompt", choices=["basic", "detailed"], default="basic", help="refine / fix prompt")
    ap.add_argument("--system", choices=["none", "expert", "principles"], default="none",
                    help="expert: hardware principles + 3 verified worked examples as the system prompt of EVERY try; "
                         "principles: the principles only, no examples")
    ap.add_argument("--system-stage", choices=["all", "refine"], default="all",
                    help="refine: the system prompt only for the make-it-faster tries (first tries use the plain prompt)")
    ap.add_argument("--numerics", action="store_true",
                    help="add expert_prompt.NUMERICS (match PyTorch's TF32 conv / exact fp32 matmul) to EVERY try")
    ap.add_argument("--l2-fuse", action="store_true",
                    help="add expert_prompt.L2_FUSE (keep conv/GEMM on cuDNN/cuBLAS, fuse the rest) to EVERY try")
    ap.add_argument("--resume-from", default=None,
                    help="reuse stage 1 (the sampled tries) of an earlier agent run: an A/B test of the refine prompt")
    ap.add_argument("--model")
    ap.add_argument("--name")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--refine", type=int, default=4)
    ap.add_argument("--problems", default="1-100")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--only-correct", action="store_true",
                    help="refine only problems that already have a correct kernel (search where wins are possible)")
    ap.add_argument("--no-official", action="store_true", help="smoke test: skip the official evaluation")
    a = ap.parse_args()
    if a.eval_one or a.io_bytes:
        try:
            res = eval_one(*a.eval_one) if a.eval_one else io_bytes(a.io_bytes)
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
    probs = {int(p.name.split("_")[0]): p for p in (KB / f"KernelBench/level{a.level}").glob("*.py")}
    probs = {k: v for k, v in sorted(probs.items()) if lo <= k <= hi}
    base = {}
    for f, key in (("baseline_time_torch", "eager"), ("baseline_time_torch_compile_inductor_default", "comp")):
        for k, v in json.loads((KB / "results/timing/H100_SXM_vast" / f"{f}.json").read_text()).get(f"level{a.level}", {}).items():
            base.setdefault(int(k.split("_")[0]), {})[key] = (v or {}).get("mean")
    out = KB / "runs" / a.name; work = out / "tries"; work.mkdir(parents=True, exist_ok=True)
    log = out / "agent_log.jsonl"
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    qwen3 = "qwen3" in (model.config.model_type or "")
    if a.system != "none":
        from kernel_agent.expert_prompt import system_prompt
        system_text = system_prompt(examples=a.system == "expert")
        (out / "system_prompt.txt").write_text(system_text)
    else:
        system_text = ""
    refine_system = system_text
    if a.system_stage == "refine":                      # first tries: the plain prompt the model was trained on
        system_text = ""
    if a.numerics:                                      # one rule for every try, first tries included
        from kernel_agent.expert_prompt import NUMERICS
        system_text = (system_text + "\n\n" + NUMERICS).strip()
        refine_system = (refine_system + "\n\n" + NUMERICS).strip()
        (out / "numerics.txt").write_text(NUMERICS)
    if a.l2_fuse:
        from kernel_agent.expert_prompt import L2_FUSE
        system_text = (system_text + "\n\n" + L2_FUSE).strip()
        refine_system = (refine_system + "\n\n" + L2_FUSE).strip()
        (out / "l2_fuse.txt").write_text(L2_FUSE)

    def gen(user_msgs: list[str], n: int, greedy_first: bool = False, system: str | None = None) -> list[list[str]]:
        kw = {"enable_thinking": False} if qwen3 else {}
        st = system_text if system is None else system
        sys_msg = [{"role": "system", "content": st}] if st else []
        txt = [tok.apply_chat_template(sys_msg + [{"role": "user", "content": u}], tokenize=False,
                                       add_generation_prompt=True, **kw) for u in user_msgs]
        outs = [[] for _ in txt]
        for i in range(0, len(txt), 4):
            enc = tok(txt[i:i + 4], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=4096, do_sample=True, temperature=0.7, top_p=0.95,
                                   num_return_sequences=n, pad_token_id=tok.pad_token_id or tok.eos_token_id) if n else None
                if greedy_first:
                    gg = model.generate(**enc, max_new_tokens=4096, do_sample=False,
                                        pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for j in range(len(txt[i:i + 4])):
                texts = [tok.decode(x, skip_special_tokens=True)
                         for x in g[j * n:(j + 1) * n, enc.input_ids.shape[1]:]] if n else []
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

    if a.resume_from:                                   # same stage 1 as the earlier run, so only the prompt differs
        src = KB / "runs" / a.resume_from
        for r in map(json.loads, (src / "agent_log.jsonl").read_text().splitlines()):
            if r["stage"] not in ("sample", "refine") or r["pid"] not in probs:
                continue
            code = (src / "tries" / f"{r['pid']}_{r['stage']}_{r['try']}.py").read_text()
            with log.open("a") as fh:
                fh.write(json.dumps({**r, "reused_from": a.resume_from}) + "\n")
            if r.get("correct") and r.get("ms") and (r["pid"] not in best or r["ms"] < best[r["pid"]]["ms"]):
                best[r["pid"]] = {"ms": r["ms"], "code": code, "stage": "reused_" + r["stage"]}
            elif not r.get("correct") and code.strip():
                last_bad[r["pid"]] = (code, r.get("err", ""))
    else:
        first = gen([prompts[pid] for pid in probs], a.n, greedy_first=True)   # try 0 = the one-shot greedy kernel
        for pid, codes in zip(probs, first):
            try_all("sample", pid, codes)
    print(f"stage 1: {len(best)}/{len(probs)} problems with a correct kernel, {time.time() - t0:.0f}s", flush=True)
    if a.refine:
        todo = [p for p in probs if p in best] if a.only_correct else list(probs)
        msgs = []
        for pid in todo:
            b = base.get(pid, {})
            if pid in best and b.get("eager") and b.get("comp") and a.prompt == "detailed":
                ms = best[pid]["ms"]
                mb = run_eval(probs[pid]).get("bytes", 0) / 1e6
                floor = mb / 1e3 / H100_GBS * 1e3          # MB -> GB, / (GB/s) -> s, -> ms
                pct = 100 * floor / ms if ms else 0
                msgs.append(prompts[pid] + REFINE_DETAILED.format(
                    code=best[pid]["code"].strip(), ms=ms, eager=b["eager"], comp=b["comp"],
                    target=min(b["eager"], b["comp"]), mb=mb, floor=floor, pct=pct,
                    diag=diagnose(pct, probs[pid].name)))
                with log.open("a") as fh:
                    fh.write(json.dumps({"pid": pid, "stage": "roofline", "mb": mb, "floor_ms": floor, "pct": pct}) + "\n")
            elif pid in best and b.get("eager") and b.get("comp"):
                msgs.append(prompts[pid] + REFINE.format(code=best[pid]["code"].strip(), ms=best[pid]["ms"],
                                                         eager=b["eager"], comp=b["comp"]))
            elif pid in last_bad:
                fix = FIX_DETAILED if a.prompt == "detailed" else FIX
                msgs.append(prompts[pid] + fix.format(code=last_bad[pid][0].strip(), err=last_bad[pid][1][:600]))
            else:
                msgs.append(prompts[pid])
        for pid, codes in zip(todo, gen(msgs, a.refine, system=refine_system)):
            try_all("refine", pid, codes)
        print(f"stage 2: {len(best)}/{len(probs)} problems with a correct kernel, {time.time() - t0:.0f}s", flush=True)
    del model; torch.cuda.empty_cache()
    for pid in probs:                                   # the agent's answer per problem -> official evaluation
        f = out / f"level_{a.level}_problem_{pid}_sample_0_kernel.py"
        if pid in best:
            f.write_text(best[pid]["code"])
        elif pid in last_bad:
            f.write_text(last_bad[pid][0])
    summary = {"problems": len(probs), "correct_by_agent": len(best), "n": a.n, "refine": a.refine,
               "prompt": a.prompt, "system": a.system, "system_stage": a.system_stage, "numerics": a.numerics, "l2_fuse": a.l2_fuse, "resume_from": a.resume_from,
               "improved_by_refine": sum(1 for b in best.values() if b["stage"] == "refine"),
               "only_correct": a.only_correct,
               "seconds": round(time.time() - t0)}
    (out / "agent_summary.json").write_text(json.dumps(summary, indent=1))
    print("AGENT", json.dumps(summary), flush=True)
    if a.no_official:
        return
    subprocess.run([sys.executable, "scripts/eval_from_generations.py", f"run_name={a.name}", "dataset_src=local",
                    f"level={a.level}", "backend=triton", "precision=fp32", "gpu=H100", 'gpu_arch=["Hopper"]',
                    "num_gpu_devices=1", "timeout=300"], check=True, env=ENV, cwd=KB)
    if a.level == 1:
        from kernel_agent.rsi_loop import official_score
        from kernel_agent.tasks import EVAL_TASKS
        o = official_score(a.name, list(EVAL_TASKS)); o.pop("per_problem")
    else:                                               # fast_p from the official eval results and our baselines
        res = json.loads((out / "eval_results.json").read_text())
        rt = {}
        for k, v in res.items():
            v = v[0] if isinstance(v, list) else v
            if v and v.get("correctness") and (v.get("runtime") or -1) > 0:
                rt[int(k)] = v["runtime"]
        n = len(probs)
        o = {"problems": n, "fast_0": len(rt) / n}
        for key in ("eager", "comp"):
            sp = [base[p][key] / t for p, t in rt.items() if base.get(p, {}).get(key)]
            o[f"fast_1_{key}"] = sum(x > 1 for x in sp) / n
            o[f"fast_1.5_{key}"] = sum(x > 1.5 for x in sp) / n
            o[f"median_speedup_{key}_of_correct"] = sorted(sp)[len(sp) // 2] if sp else None
    (out / "official_score.json").write_text(json.dumps(o, indent=1))
    print("OFFICIAL", json.dumps(o), flush=True)


if __name__ == "__main__":
    main()

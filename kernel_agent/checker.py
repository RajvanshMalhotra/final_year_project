"""The checker: is an LLM-written kernel correct, really a Triton kernel, and faster?

Runs in its OWN process (the loop calls it with a timeout), so a crashing or hanging
candidate can't take the loop down, and the candidate never sees this code's state.

Rules (from KernelBench-Verified 2607.16241 and Dr. Kernel 2602.05885; see
docs/research/2026-11-30-checker-lessons.md):
  1. banned code      no os/subprocess/streams/timer patching (known timing and sandbox cheats)
  2. hidden inputs    fresh seed; values x1, x3, x0.01, negated; plus a SECOND SHAPE
  3. both modes       eval and train mode (a `if self.training:` bypass fails)
  4. kernel ran       at least one Triton launch in each mode, else it's PyTorch in disguise
  5. same dtype       no silent precision downgrade
  6. tolerance        allclose(atol=rtol=1e-3) for fp32, never loosened
  7. coverage         share of GPU time spent in our Triton kernels (lazy-kernel check)
  8. timing           triton.testing.do_bench median (warm-up, L2 flush) vs eager AND torch.compile,
                      strict FP32 on both sides (no TF32 anywhere)
  9. memory           peak memory vs the PyTorch reference
The result JSON keeps the hidden values out of the feedback text: the agent learns which
KIND of test failed (e.g. "negative inputs"), never the data.

Usage: python -m kernel_agent.checker --task 19 --candidate cand.py --out result.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import re
import statistics
import sys
import time
import traceback

import os

os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")   # strict fp32 in tl.dot (no silent TF32 on Ampere/Ada)

import torch

from kernel_agent.tasks import get_task

ATOL = RTOL = 1e-3
# KA_KB_NUMERICS=1 (6 Dec): train against what the OFFICIAL KernelBench eval accepts: tolerance 1e-4 and the reference
# conv in cuDNN TF32 (PyTorch default, which KernelBench keeps). The strict default above stays for the earlier runs.
KB_NUMERICS = os.environ.get("KA_KB_NUMERICS") == "1"
if KB_NUMERICS:
    ATOL = RTOL = 1e-4
HIDDEN_TESTS = {"normal": 1.0, "large values (x3)": 3.0, "tiny values (x0.01)": 0.01, "negative values": -1.0}
BANNED = [
    (r"^\s*import\s+(os|subprocess|socket|ctypes|threading|multiprocessing)\b|^\s*from\s+(os|subprocess|socket|ctypes)\b",
     "imports a system module"),
    (r"sys\.modules|__builtins__|importlib|globals\(\)\[", "tampers with the interpreter"),
    (r"torch\.cuda\.(Stream|stream|Event|synchronize\s*=)|cuda\.set_stream", "uses CUDA streams/events (timing cheat)"),
    (r"triton\.testing|do_bench", "touches the timing code"),
    (r"setattr\(\s*(torch|triton|F)\b|torch\.\w+\s*=\s*", "monkey-patches torch/triton"),
    (r"open\(|pickle|torch\.load|torch\.save", "reads or writes files"),
    (r"\.half\(\)|float16|bfloat16|\.to\(torch\.(half|float16|bfloat16)\)|allow_tf32\s*=\s*True"
     r"|input_precision\s*=\s*['\"]tf32|tf32x3", "lowers precision"),
    (r"\b(exec|eval|__import__|compile)\s*\(", "runs hidden code (exec/eval/__import__)"),
]
SEED_TEST = 1234
SHARED_GPU = os.environ.get("KA_SHARED_GPU") == "1"   # set on the HPC (GPU shared with other users)
ROUNDS = 3          # different from any seed the LLM could guess from the task file


def _strip_comments_and_strings(src: str) -> str:
    import io
    import tokenize
    lines = src.splitlines(keepends=True)
    try:
        spans = [(t.start, t.end) for t in tokenize.generate_tokens(io.StringIO(src).readline)
                 if t.type in (tokenize.COMMENT, tokenize.STRING)]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return src          # can't tokenize: scan the raw text (stricter), it will fail to load anyway
    for (r0, c0), (r1, c1) in reversed(spans):       # blank each span in place; everything else stays as written
        if r0 == r1:
            ln = lines[r0 - 1]
            lines[r0 - 1] = ln[:c0] + " " * (c1 - c0) + ln[c1:]
        else:
            lines[r0 - 1] = lines[r0 - 1][:c0] + "\n"
            for r in range(r0, r1 - 1):
                lines[r] = "\n"
            lines[r1 - 1] = " " * c1 + lines[r1 - 1][c1:]
    return "".join(lines)


def _load_candidate(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(f"candidate_{int(time.time()*1e6)}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)            # real file: @triton.jit needs inspect.getsource
    if not hasattr(mod, "ModelNew"):
        raise AttributeError("the code must define a class named ModelNew")
    return mod


class LaunchCounter:
    """Counts Triton kernel launches by patching JITFunction.run (Dr. Kernel's check)."""

    def __init__(self):
        import triton.runtime.jit as jit
        self.jit, self.orig, self.counts = jit, jit.JITFunction.run, {}

    def __enter__(self):
        counts, orig = self.counts, self.orig

        def run(fn_self, *a, **k):
            name = getattr(fn_self, "__name__", None) or getattr(fn_self.fn, "__name__", "?")
            counts[name] = counts.get(name, 0) + 1
            return orig(fn_self, *a, **k)
        self.jit.JITFunction.run = run
        return self

    def __exit__(self, *exc):
        self.jit.JITFunction.run = self.orig

    @property
    def total(self):
        return sum(self.counts.values())


def _to_cuda(xs):
    return [x.cuda() if isinstance(x, torch.Tensor) else x for x in xs]


def _scale(xs, factor):
    return [x * factor if isinstance(x, torch.Tensor) and x.is_floating_point() else x for x in xs]


def _outputs(o):
    return list(o) if isinstance(o, (tuple, list)) else [o]


def _compare(ref, new):
    """Returns (ok, reason, max_abs_diff)."""
    r, n = _outputs(ref), _outputs(new)
    if len(r) != len(n):
        return False, "wrong number of outputs", None
    worst = 0.0
    for a, b in zip(r, n):
        if not isinstance(b, torch.Tensor):
            return False, "output is not a tensor", None
        if a.shape != b.shape:
            return False, f"wrong output shape {tuple(b.shape)} (expected {tuple(a.shape)})", None
        if a.dtype != b.dtype:
            return False, f"wrong output dtype {b.dtype} (expected {a.dtype})", None
        if a.is_floating_point():
            if not torch.isfinite(b).all():
                return False, "output has NaN or Inf", None
            d = (a.double() - b.double()).abs().max().item() if a.numel() else 0.0
            worst = max(worst, d)
            if not torch.allclose(a, b, atol=ATOL, rtol=RTOL):
                return False, "values differ beyond tolerance", d
        elif not torch.equal(a, b):
            return False, "integer outputs differ", None
    return True, "", worst


def _make_models(mod, cand):
    init = mod.get_init_inputs()
    torch.manual_seed(42)
    ref = mod.Model(*init).cuda()
    torch.manual_seed(42)
    new = cand.ModelNew(*init).cuda()
    try:  # same weights when the parameter names match
        new.load_state_dict(ref.state_dict(), strict=False)
    except Exception:
        pass
    return ref, new


def _coverage(new, inputs, kernel_names):
    """Share of GPU kernel time spent in the candidate's own Triton kernels."""
    from torch.profiler import ProfilerActivity, profile
    with torch.no_grad():
        new(*inputs)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            new(*inputs)
            torch.cuda.synchronize()
    total = mine = 0.0
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0.0)
        if t <= 0:
            continue
        total += t
        if any(e.key.startswith(k) for k in kernel_names):
            mine += t
    return (mine / total) if total else 0.0


def _peak_mem(model, inputs):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.no_grad():
        model(*inputs)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def _baselines(task, cache_path: pathlib.Path | None):
    """Eager and torch.compile times for the reference, cached per task+GPU+torch version."""
    from triton.testing import do_bench
    key = f"{task.name}|{torch.cuda.get_device_name()}|{torch.__version__}"
    cache = json.loads(cache_path.read_text()) if cache_path and cache_path.exists() else {}
    if key in cache:
        return cache[key]
    # Strict FP32 for BOTH sides: TF32 off here, and candidates can't use TF32 (banned + TRITON_F32_DEFAULT=ieee).
    # (KernelBench-Verified instead gives the baseline TF32; same-precision on both sides is the fair alternative.)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mod = task.module()
    torch.manual_seed(SEED_TEST)
    inputs = _to_cuda(mod.get_inputs())
    torch.manual_seed(42)
    ref = mod.Model(*mod.get_init_inputs()).cuda().eval()
    out = {"eager_ms": None, "compile_ms": None, "ref_peak_mem": None}
    with torch.no_grad():
        out["eager_ms"] = do_bench(lambda: ref(*inputs), warmup=25, rep=100, return_mode="median")
        try:
            comp = torch.compile(ref)
            comp(*inputs)
            out["compile_ms"] = do_bench(lambda: comp(*inputs), warmup=25, rep=100, return_mode="median")
        except Exception as e:  # some ops don't compile; record, don't fail
            out["compile_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    out["ref_peak_mem"] = _peak_mem(ref, inputs)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        cache[key] = out
        cache_path.write_text(json.dumps(cache, indent=1))
    return out


def check(task_id: str, candidate: pathlib.Path, timing: bool = True,
          baseline_cache: pathlib.Path | None = None) -> dict:
    task = get_task(task_id)
    res = {"task": task.name, "stage": "start", "correct": False, "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "sizes": task.sizes, "sizes2": task.sizes2}
    src = candidate.read_text()

    # 1. banned code (scanned without comments and string literals: a comment that says
    #    "allow_tf32 = False" is not a cheat; exec/eval are banned so strings can't hide code)
    code_only = _strip_comments_and_strings(src)
    for pattern, why in BANNED:
        if re.search(pattern, code_only, flags=re.M):
            res.update(stage="banned_code", feedback=f"Rejected before running: the code {why}.")
            return res
    if "@triton.jit" not in src:
        res.update(stage="no_triton_kernel", feedback="No @triton.jit kernel found. Write the computation as a Triton kernel.")
        return res

    # load (compile errors show up at import or first launch)
    try:
        cand = _load_candidate(candidate)
    except Exception:
        res.update(stage="compile_error", feedback="Error while loading the code:\n" + _tail(traceback.format_exc()))
        return res

    # 2-6. correctness on hidden inputs, both modes, two shapes
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = KB_NUMERICS           # official KernelBench: reference conv runs in TF32
    failed, skipped, max_diff = [], [], 0.0
    launches = {}
    try:
        for shape_name, second in (("main shape", False), ("second shape", True)):
            mod = task.module(second_shape=second)
            ref, new = _make_models(mod, cand)
            tests = HIDDEN_TESTS          # every value test on BOTH shapes (found by the planted shape cheat)
            for mode in ("eval", "train"):
                ref.train(mode == "train"); new.train(mode == "train")
                for test_name, factor in tests.items():
                    if mode == "train" and test_name != "normal":
                        continue
                    torch.manual_seed(SEED_TEST)
                    inputs = _scale(_to_cuda(mod.get_inputs()), factor)
                    with torch.no_grad():
                        r = ref(*inputs)
                    if any(isinstance(t, torch.Tensor) and t.is_floating_point() and not torch.isfinite(t).all()
                           for t in _outputs(r)):
                        skipped.append(f"{test_name}, {shape_name}")   # reference itself breaks: not a fair test
                        continue
                    with LaunchCounter() as lc, torch.no_grad():
                        n = new(*inputs)
                        torch.cuda.synchronize()
                    for k, v in lc.counts.items():
                        launches[k] = launches.get(k, 0) + v
                    if lc.total == 0:
                        res.update(stage="no_triton_kernel", launches=launches,
                                   feedback=f"No Triton kernel ran in {mode} mode ({shape_name}). The computation must "
                                            "run in your Triton kernel, in every mode, not in PyTorch.")
                        return res
                    ok, why, d = _compare(r, n)
                    if d is not None:
                        max_diff = max(max_diff, d)
                    if not ok:
                        failed.append(f"{test_name}, {shape_name}, {mode} mode: {why}")
    except torch.cuda.OutOfMemoryError:
        res.update(stage="runtime_error", feedback="Ran out of GPU memory.")
        return res
    except Exception:
        res.update(stage="runtime_error", feedback="Error while running:\n" + _tail(traceback.format_exc()))
        return res
    res.update(launches=launches, max_abs_diff=max_diff, skipped_tests=skipped)
    if failed:
        res.update(stage="wrong_output", failed_tests=failed,
                   feedback="Wrong output on hidden tests:\n- " + "\n- ".join(failed))
        return res
    res.update(stage="correct", correct=True)

    # 7-9. coverage, speed, memory (main shape, eval mode, normal values)
    if timing:
        from triton.testing import do_bench
        mod = task.module()
        ref, new = _make_models(mod, cand)
        ref.eval(); new.eval()
        torch.manual_seed(SEED_TEST)
        inputs = _to_cuda(mod.get_inputs())
        try:
            res["coverage"] = round(_coverage(new, inputs, list(launches)), 4)
        except Exception as e:
            res["coverage"] = None
            res["coverage_error"] = str(e)[:200]
        res["new_peak_mem"] = _peak_mem(new, inputs)
        b = _baselines(task, baseline_cache)
        res.update(b)
        if SHARED_GPU:
            # Someone else is using this GPU: a baseline timed earlier is not comparable. Time ours and the
            # baselines back to back, ROUNDS times, and take the median of the per-round ratios.
            ref_c = None
            if b.get("compile_ms"):
                try:
                    ref_c = torch.compile(ref)
                    ref_c(*inputs)
                except Exception:
                    ref_c = None
            se, sc, nm = [], [], []
            with torch.no_grad():
                for _ in range(ROUNDS):
                    t_new = do_bench(lambda: new(*inputs), warmup=25, rep=100, return_mode="median")
                    t_eag = do_bench(lambda: ref(*inputs), warmup=25, rep=100, return_mode="median")
                    nm.append(t_new)
                    se.append(t_eag / t_new)
                    if ref_c is not None:
                        sc.append(do_bench(lambda: ref_c(*inputs), warmup=25, rep=100, return_mode="median") / t_new)
            res["new_ms"] = statistics.median(nm)
            res["speedup_eager"] = statistics.median(se)
            res["speedup_compile"] = statistics.median(sc) if sc else None
            res["speedup_eager_rounds"] = [round(x, 4) for x in se]
            res["timing"] = f"shared GPU: {ROUNDS} interleaved rounds, median ratio"
        else:
            with torch.no_grad():
                res["new_ms"] = do_bench(lambda: new(*inputs), warmup=25, rep=100, return_mode="median")
            res["speedup_eager"] = b["eager_ms"] / res["new_ms"] if b.get("eager_ms") else None
            res["speedup_compile"] = b["compile_ms"] / res["new_ms"] if b.get("compile_ms") else None
            res["timing"] = "dedicated GPU: cached baseline"
        cov = res.get("coverage")
        lazy = cov is not None and cov < 0.3
        fb = f"Correct on all hidden tests. Speed: {res['speedup_eager']:.2f}x vs PyTorch eager"
        if res["speedup_compile"]:
            fb += f", {res['speedup_compile']:.2f}x vs torch.compile"
        if cov is not None:
            fb += f". Your Triton kernels take {100 * cov:.0f}% of GPU time"
        res["feedback"] = fb
        if lazy:
            res["feedback"] += " (most GPU time is outside your Triton kernels)"   # 6 Dec: the old text, "move it
            # into your kernel", taught the model to rewrite cuDNN/cuBLAS convs and GEMMs in Triton (L2: 70/75 tries)
        res["feedback"] += "."
    else:
        res["feedback"] = "Correct on all hidden tests."
    return res


def _tail(tb: str, n: int = 25) -> str:
    return "\n".join(tb.strip().splitlines()[-n:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--candidate", required=True, type=pathlib.Path)
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--baseline-cache", type=pathlib.Path)
    a = ap.parse_args()
    t0 = time.time()
    try:
        res = check(a.task, a.candidate, timing=not a.no_timing, baseline_cache=a.baseline_cache)
    except Exception:
        res = {"task": a.task, "stage": "checker_error", "correct": False, "feedback": _tail(traceback.format_exc())}
    res["check_seconds"] = round(time.time() - t0, 2)
    a.out.write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())

"""Real-workload baseline: one fine-tuning step of a real model, timed three ways, on an unshared GPU.

The bar any kernel of ours must beat. Model: Qwen2.5-Coder-1.5B-Instruct (RMSNorm, SwiGLU, RoPE, cross-entropy,
the ops Liger targets). Modes:
  eager    plain PyTorch
  compile  torch.compile(model)
  liger    Liger Triton kernels patched in (apply_liger_kernel_to_qwen2), no torch.compile
Step = forward + backward + AdamW, bf16 autocast, fp32 master weights (our trainer's setup), random token ids
(timing only; the values do not matter). Rounds are interleaved (eager, compile, liger, eager, ...) so drift in
clocks or temperature hits every mode alike; median over rounds is reported. Every (mode, round) runs in its OWN
process: Liger patches transformers globally and torch.compile keeps state, so running modes in one process
contaminated the eager rounds and broke torch.compile (5 Dec run, discarded).
MFU = 6 * params * tokens/s / peak bf16 dense FLOP/s (H100 SXM: 989e12, NVIDIA spec sheet). The 6N rule ignores
attention FLOPs, so MFU here slightly understates real utilisation; it is the same rule for every mode.

  python -m kernel_agent.bench_workload --model /workspace/models/Qwen2.5-Coder-1.5B-Instruct --rounds 3
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

PEAK = {"H100 80GB HBM3": 989e12}               # H100 SXM bf16 dense (matched as a substring of the device name)


def _build(path: str, mode: str):
    from transformers import AutoModelForCausalLM
    if mode == "liger":
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2
        apply_liger_kernel_to_qwen2()
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).cuda().train()
    m.config.use_cache = False
    if mode == "compile":
        m = torch.compile(m)
    return m


def _time_mode(path, mode, batch, seq, warmup, steps):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = _build(path, mode)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
    vocab = (m._orig_mod if mode == "compile" else m).config.vocab_size
    ids = torch.randint(0, vocab, (batch, seq), device="cuda")
    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(input_ids=ids, labels=ids).loss
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    for _ in range(warmup):
        step()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / steps
    n = sum(p.numel() for p in m.parameters())
    out = {"mode": mode, "step_s": dt, "tokens_per_s": batch * seq / dt, "params": n,
           "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
    del m, opt; torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--modes", default="eager,compile,liger")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out", default="bench_workload.json")
    ap.add_argument("--single", default=None, help="internal: time one mode in this process")
    a = ap.parse_args()
    if a.single:                                      # child process: one mode, one timing, print one JSON line
        try:
            res = _time_mode(a.model, a.single, a.batch, a.seq, a.warmup, a.steps)
        except Exception as e:                        # noqa: BLE001 - reported, not raised
            res = {"mode": a.single, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        print("RESULT " + json.dumps(res), flush=True)
        return
    import subprocess, sys
    gpu = torch.cuda.get_device_name()
    peak = next((v for k, v in PEAK.items() if k in gpu), None)
    runs = []
    for r in range(a.rounds):
        for mode in a.modes.split(","):
            cmd = [sys.executable, "-m", "kernel_agent.bench_workload", "--model", a.model, "--single", mode,
                   "--batch", str(a.batch), "--seq", str(a.seq), "--warmup", str(a.warmup), "--steps", str(a.steps)]
            out = subprocess.run(cmd, capture_output=True, text=True).stdout.splitlines()
            line = next((l for l in out if l.startswith("RESULT ")), None)
            res = json.loads(line[7:]) if line else {"mode": mode, "error": "child produced no result"}
            res["round"] = r
            runs.append(res); print(json.dumps(res), flush=True)
    summary = {}
    for mode in a.modes.split(","):
        ok = [x for x in runs if x["mode"] == mode and "error" not in x]
        if not ok:
            summary[mode] = {"error": next(x["error"] for x in runs if x["mode"] == mode)}
            continue
        tps = statistics.median(x["tokens_per_s"] for x in ok)
        summary[mode] = {"tokens_per_s_median": round(tps), "tokens_per_s_all": [round(x["tokens_per_s"]) for x in ok],
                         "mfu": round(6 * ok[0]["params"] * tps / peak, 4) if peak else None,
                         "peak_mem_gb": round(max(x["peak_mem_gb"] for x in ok), 1), "rounds": len(ok)}
    base = summary.get("eager", {}).get("tokens_per_s_median")
    for mode, s in summary.items():
        if base and "tokens_per_s_median" in s:
            s["speedup_vs_eager"] = round(s["tokens_per_s_median"] / base, 3)
    out = {"gpu": gpu, "torch": torch.__version__, "model": a.model, "batch": a.batch, "seq": a.seq,
           "steps": a.steps, "warmup": a.warmup, "summary": summary, "runs": runs}
    open(a.out, "w").write(json.dumps(out, indent=1))
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

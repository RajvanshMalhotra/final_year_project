"""Official KernelBench baseline times on OUR GPU, one level per call (default 1), fp32 (the protocol's precision).

Same loop and the same timing function as KernelBench's scripts/generate_baseline_time.py (record_baseline_times,
measure_ref_program_time). Two differences, both stated: only level 1 (the script loops levels 1-3, which this
protocol does not score) and fp32 (that script's __main__ hard-codes bf16 while the evaluation runs fp32; the
function's own default is fp32). Output format is unchanged, so benchmark_eval_analysis.py reads it as is.

  cd <KernelBench> && python -m kernel_agent.kb_baseline --hardware H100_SXM_vast   (with our repo on PYTHONPATH)
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hardware", required=True)
    ap.add_argument("--kb", default=".")
    ap.add_argument("--level", type=int, default=1, help="added to the existing file; other levels are kept")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.kb, "scripts")); sys.path.insert(0, os.path.join(a.kb, "src"))
    import torch
    from generate_baseline_time import TIMING_DIR, construct_kernelbench_dataset, fetch_ref_arch_from_dataset, \
        measure_ref_program_time
    from tqdm import tqdm
    for name, compile_ in (("baseline_time_torch", False), ("baseline_time_torch_compile_inductor_default", True)):
        out = os.path.join(TIMING_DIR, a.hardware, f"{name}.json")
        res = json.load(open(out)) if os.path.exists(out) else {}
        lv = f"level{a.level}"
        res[lv] = {}
        ds = construct_kernelbench_dataset(a.level)
        for pid in tqdm(ds.get_problem_ids()):
            path, arch_name, src = fetch_ref_arch_from_dataset(ds, pid)
            res[lv][arch_name] = measure_ref_program_time(
                ref_arch_name=arch_name, ref_arch_src=src, use_torch_compile=compile_,
                torch_compile_backend="inductor" if compile_ else None,
                torch_compile_options="default" if compile_ else None,
                device=torch.device("cuda:0"), verbose=False, precision="fp32")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(res, open(out, "w"))
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()

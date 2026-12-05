"""Generate official-KernelBench samples with a LOCAL model, using KernelBench's own prompt and extraction.

Headline protocol (docs/research/2026-12-02-kernelbench-protocol.md, fixed before results): KernelBench commit
423217d, the official problem files at ORIGINAL sizes, backend triton, fp32. Generation matches the official
scripts/generate_samples.py defaults: prompt = kernelbench.prompt_constructor_toml.get_prompt_for_backend(
ref, backend="triton", option="one_shot", precision="fp32") as the user message (no system prompt), greedy
decoding (temperature 0.0), code = kernelbench.utils.extract_first_code(output, ["python", "cpp"]).
Local-model details the official script does not fix (it calls API servers): the model's own chat template;
Qwen3-family models with thinking off (enable_thinking=False, as their model cards say); 4096 new tokens.
Output: <KernelBench>/runs/<name>/level_<L>_problem_<id>_sample_0_kernel.py (a missing file counts as a failure
in the official evaluation) and generation_meta.json.

  python -m kernel_agent.kb_generate --model /workspace/models/qwen3-1.7b-triton-grpo-run10 --name grpo10_l1 \
      --kb /workspace/KernelBench --level 1
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--kb", required=True)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=4096)
    a = ap.parse_args()
    kb = pathlib.Path(a.kb)
    sys.path.insert(0, str(kb / "src"))
    from kernelbench.prompt_constructor_toml import get_prompt_for_backend
    from kernelbench.utils import extract_first_code
    from transformers import AutoModelForCausalLM, AutoTokenizer

    probs = sorted((kb / "KernelBench" / f"level{a.level}").glob("*.py"), key=lambda p: int(p.name.split("_")[0]))
    out = kb / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda().eval()
    qwen3 = "qwen3" in (model.config.model_type or "")

    def chat(p):
        msgs = [{"role": "user", "content": get_prompt_for_backend(p.read_text(), backend="triton", option="one_shot",
                                                                  precision="fp32")}]
        kw = {"enable_thinking": False} if qwen3 else {}
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    meta = {"model": a.model, "level": a.level, "problems": len(probs), "greedy": True, "max_new_tokens": a.max_new,
            "prompt": "get_prompt_for_backend(triton, one_shot, fp32)", "extract": "extract_first_code(python,cpp)",
            "thinking_off": qwen3, "no_code": [], "truncated": []}
    t0 = time.time()
    for i in range(0, len(probs), a.batch):
        chunk = probs[i:i + a.batch]
        enc = tok([chat(p) for p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for p, g in zip(chunk, gen[:, enc.input_ids.shape[1]:]):
            pid = int(p.name.split("_")[0])
            if tok.eos_token_id not in g.tolist():
                meta["truncated"].append(pid)
            code = extract_first_code(tok.decode(g, skip_special_tokens=True), ["python", "cpp"])
            if code:
                (out / f"level_{a.level}_problem_{pid}_sample_0_kernel.py").write_text(code)
            else:
                meta["no_code"].append(pid)
        print(f"{i + len(chunk)}/{len(probs)} problems, {time.time() - t0:.0f}s", flush=True)
    meta["seconds"] = round(time.time() - t0)
    (out / "generation_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in meta.items()}))


if __name__ == "__main__":
    main()

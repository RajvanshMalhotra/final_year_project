---
license: apache-2.0
base_model: cgpadwick2020/qwen3-1.7b-triton-grpo-run10
tags: [triton, gpu-kernels, kernelbench, code-generation, qwen3]
---

# SCOOBY kernel models (Qwen3-1.7B, writes Triton GPU kernels)

Private research models from the SCOOBY final-year project (7 Dec 2026). Given a PyTorch module, the model writes a
drop-in `ModelNew` that runs the same computation with Triton kernels. Both folders are **complete models**
(weights + config + tokenizer): load them directly, no extra preparation.

| folder | what it is | official KernelBench L1 (1 try, greedy) | official L2 problems 1-25 | use it for |
|---|---|---|---|---|
| `r2_grpo` | base + 2 rounds of GRPO (reward: checker-verified correctness, + speed vs torch.compile) | **42%** correct, 10% faster than eager, 3% faster than torch.compile | 1/25 | **general use (default)** |
| `rsi_round1_full` | `r2_grpo` + one round of self-improvement (expert iteration, full fine-tuning on its own 18 best kernels) | **31%** (worse than r2: accepted by a too-small decision test) | — | research record only |
| `v1_fuse_fullft` | `r2_grpo` + full fine-tuning on 117 fused-epilogue solutions of L2-style training problems | 8% (forgot single-op skill) | **16/25** correct, 11/25 faster than eager | **only** problems that chain a conv / GEMM with follow-up ops |

With the agent harness below (several tries + a "make it faster" try), `r2_grpo` reaches **49%** correct, 14% faster
than eager, 9% faster than torch.compile on official L1.

## 1. Load (needs access to this private repo: `hf auth login` with a read token first)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
REPO, SUB = "raj0002/scooby-kernel-models", "r2_grpo"          # or "v1_fuse_fullft"
tok = AutoTokenizer.from_pretrained(REPO, subfolder=SUB)
model = AutoModelForCausalLM.from_pretrained(REPO, subfolder=SUB, dtype=torch.bfloat16).cuda().eval()
```

## 2. Prompt and generation (exactly what produced the numbers above)

The numbers use **KernelBench's own prompt and code extraction** (KernelBench commit `423217d`):

```python
from kernelbench.prompt_constructor_toml import get_prompt_for_backend
from kernelbench.utils import extract_first_code

ref_src = open("KernelBench/level1/19_ReLU.py").read()        # any PyTorch module with Model / get_inputs / get_init_inputs
user = get_prompt_for_backend(ref_src, backend="triton", option="one_shot", precision="fp32")
text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)   # Qwen3: thinking OFF, no system prompt
enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
out = model.generate(**enc, max_new_tokens=4096, do_sample=False)                  # greedy = the official 1-try number
reply = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
code = extract_first_code(reply, ["python", "cpp"])                                # the kernel file
```

- **Reply format**: an (empty) `<think></think>` block, a short `Plan:` paragraph, then one ```python block containing
  imports, `@triton.jit` kernels and `class ModelNew(nn.Module)` with the **same `__init__` arguments** as `Model`.
- Sampling for several tries: `do_sample=True, temperature=0.7, top_p=0.95`.
- Do not add a system prompt or rule text: tested on 6 Dec, the model ignores prompt rules (TF32 rule used in 14% of
  tries, "keep the conv in PyTorch" in 7%) and a long expert prompt with examples lowered L1 from 42% to 31%.

## 3. Check before trusting a kernel

The model is wrong about half the time on L1. Always verify:
- **Official**: KernelBench `scripts/eval_from_generations.py` (fp32, tolerance 1e-4, 5 correctness trials,
  100 timing trials), baselines timed on the same GPU (`kernel_agent/kb_baseline.py`).
- **Stricter (our checker)**: `python -m kernel_agent.checker --task <id> --candidate kernel.py --out res.json`
  (hidden input scales x1 / x3 / x0.01 / negative, two shapes, train + eval mode, Triton launch count, banned-code scan).
- Numerics: PyTorch runs **convolutions in TF32** by default (`torch.backends.cudnn.allow_tf32 = True`), matmul in
  exact fp32. Exact-fp32 conv kernels can fail the 1e-4 tolerance by ~5e-4 against a TF32 reference.

## 4. Agent mode (the 49% / 9% numbers)

```bash
# code: GitHub final_year_project, branch feat/kernel-agent; KernelBench at commit 423217d next to it
python -m kernel_agent.kb_agent --model <local dir of r2_grpo> --name my_run --n 2 --refine 2 \
    --prompt detailed --system principles --system-stage refine          # greedy + 2 samples, then 2 faster/fix tries
```
Writes the fastest correct kernel per problem and runs the official evaluation at the end.

## 5. Models that are NOT stored here (rebuild in about 1-2 minutes of training on one H100)

All from `r2_grpo`, fixed seed 0. The half-A split changed between versions, so check out the commit named per model:
```bash
git checkout 6762b77   # v1 (row-level split of sft_rows.jsonl)
python -m kernel_agent.fuse_sft sft --init <r2_grpo dir> --out v1 --epochs 2                         # = v1_fuse_fullft
git checkout 920c2b8   # v2
KA_LORA=16 python -m kernel_agent.fuse_sft sft --init <r2_grpo dir> --out v2 --replay --epochs 2     # v2: L1 40%, L2 6/25
git checkout dfba6f8   # v3a (task-level split, v3 rows)
python -m kernel_agent.fuse_sft sft --init <r2_grpo dir> --out v3a --rows sft_rows_v3.jsonl --replay --epochs 2   # L2 6/25
```
Replay rows come from `kernel_agent/runs/rsi_grpo2_grpo_r*_texts.jsonl` (GRPO logs, backed up in data_backup/).
(Exact repeatability also needs the same library versions: GPU nondeterminism can shift results by a little.)

## 6. Environment the numbers were measured in

NVIDIA H100 80GB HBM3 (SXM, Vast.ai), torch 2.14.1+cu132, triton 3.8.0, transformers 5.25.0, KernelBench `423217d`.
Code at GitHub commit `c11b348` (branch feat/kernel-agent) or later; full write-ups in `docs/research/`.

## 7. Limits and data hygiene

- Not faster than torch.compile on most problems (median correct kernel about 0.65x compile on L2).
- `v1_fuse_fullft` applies the L2 template to everything (calls the PyTorch op AND a fused kernel): do not use it on
  single-op problems. Route by problem type instead.
- Training never used KernelBench L1 or L3 problems. KernelBench L2: 35 problems were seen as prompts (with rewards,
  never solutions) during GRPO rounds 1-2 of `r2_grpo`; L2 results are also reported on the 65 unseen problems.
- Base model: `cgpadwick2020/qwen3-1.7b-triton-grpo-run10` (Apache-2.0; trained on KernelBook, which was not
  decontaminated against KernelBench by its authors).

# MLX vs PyTorch: what actually differs for LoRA/QLoRA training

Researched 2026-10-23 from library source code and official docs. Source files were read from GitHub `main` on that date, so re-check them when versions change.

## 1. Differences, verified

| # | Aspect | MLX (mlx-lm) | PyTorch (PEFT + bitsandbytes) | Translatable? | Evidence |
|---|---|---|---|---|---|
| 1 | Adapter names | `...q_proj.lora_a`, `...lora_b` (attributes of `LoRALinear`) | `...q_proj.lora_A.default.weight`, `lora_B.default.weight` | Yes, exactly (rename) | mlx-lm `tuner/lora.py`; PEFT `tuners/lora/layer.py` L263-264 |
| 2 | Adapter shapes | `lora_a`: (in, r), `lora_b`: (r, out); computes `x @ a @ b` | `lora_A.weight`: (r, in), `lora_B.weight`: (out, r); computes `B(A(x))`, PyTorch `nn.Linear` stores (out, in) | Yes, exactly (transpose) | same files |
| 3 | Adapter strength | `scale`, default **20.0**; config **rejects `alpha`** | `scaling = lora_alpha / r` (or `/ sqrt(r)` with rsLoRA); defaults r=8, alpha=8, so **1.0** | Yes: set `lora_alpha = scale * r` | mlx-lm `tuner/utils.py` L58-65; PEFT layer.py L278-281, config.py L699/L719 |
| 4 | Which layers get adapters | Default: **every linear layer in the last 16 blocks** (`num_layers: 16`) | Default for Llama: **only `q_proj`, `v_proj`, in every block** | Yes: configure both explicitly to the same set | mlx-lm `lora.py` CONFIG_DEFAULTS; PEFT `utils/constants.py` L85 |
| 5 | Starting values | `lora_a ~ Uniform(±1/sqrt(in))`, `lora_b = 0` | `lora_A`: kaiming_uniform(a=sqrt 5), which equals `Uniform(±1/sqrt(in))`; `lora_B = 0` | Same distribution, different random generators: initialize once, copy to all | mlx-lm `LoRALinear.__init__`; PEFT layer.py L341, L346 |
| 6 | Optimizer | `Adam`/`AdamW`: **`bias_correction=False` by default**; mlx-lm default optimizer `adam`, lr 1e-5 | `torch.optim.AdamW`: bias correction always on | Yes, if one shared optimizer is used for both | MLX `optimizers.py` (Adam L503, AdamW L585) |
| 7 | **Frozen 4-bit base model** | **Affine**: per group of 64, scale = (max−min)/15 + a bias; packed in uint32 | **NF4**: 16 "normal-float" levels, absmax per block, double-quantized statistics; packed in uint8 | **No. Lossy: the two frozen copies differ slightly.** Measure the gap | MLX `mx.quantize` docs; bitsandbytes Linear4bit docs |
| 8 | Execution model | Lazy: nothing runs until `mx.eval`; gradients come back as a dict from `value_and_grad` | Eager; gradients appear in `.grad` after `.backward()` | Plumbing (each backend plugin handles it) | MLX lazy-evaluation docs |
| 9 | Network communication | `mx.distributed`: ring (TCP), MPI, JACCL (Thunderbolt RDMA), NCCL | `torch.distributed`: gloo, NCCL | No documented cross-talk; the bridge needs its own exchange | MLX distributed docs |
| 10 | Memory | Unified memory (CPU and GPU share it) | Separate VRAM; data copied host↔device | Plumbing | — |

**Summary:** items 1–6 are *conventions* and can be translated exactly. Item 7 *cannot* be translated (it's lossy), so it has to be measured. Items 8–10 are plumbing.

## 2. A finding that changes the plan: MLX now runs on NVIDIA

- MLX has a **CUDA backend** (`pip install mlx[cuda12]` / `mlx[cuda13]`). Officially Linux: SM 7.5+, driver ≥ 550.54.14, CUDA ≥ 12.0, glibc ≥ 2.35 ([install docs](https://ml-explore.github.io/mlx/build/html/install.html), [PyPI](https://pypi.org/project/mlx/)).
- PyPI also hosts **Windows x86-64 wheels** for `mlx-cuda-12/13` 0.32.4, but the docs give no Windows instructions ([mlx-cuda-12](https://pypi.org/project/mlx-cuda-12/0.32.4/)).
- At launch (2025) the CUDA backend lacked quantized matmul. Since then the release notes show CUDA qmm kernels: `qmm_sm80` for Ampere+ and `qmm_naive` as a generic fallback ([v0.32.4](https://github.com/ml-explore/mlx/releases/tag/v0.32.4), [MLX on CUDA discussion](https://github.com/ml-explore/mlx/discussions/2422)).
- A third-party project reports **experimental Mac + NVIDIA MLX clusters over the ring (TCP) backend**, for inference ([oMLX docs](https://github.com/jundot/omlx/blob/main/docs/experimental/distributed-cluster.md)). No source on *training* across Metal and CUDA ranks was found.

**Consequence:** if MLX-CUDA runs on the Windows laptops (natively or in WSL2), **all three laptops could run MLX**. That means the same 4-bit format, the same LoRA code and the same optimizer, with MLX's ring backend for the all-reduce, so **no translator is needed**. If it doesn't run there, the translator is justified, with evidence.

## 3. Feasibility tests to run before building (≈1 day)

1. On one Windows laptop: install MLX-CUDA (native wheel; if that fails, WSL2 Ubuntu), then run `mlx_lm.lora` on `mlx-community/Llama-3.2-3B-Instruct-4bit` for 5 iterations. Record whether it works, its speed and its peak memory.
2. On the Mac: the same command. Record the same numbers.
3. Mac ↔ Windows: an `mx.distributed` ring `all_sum` of a small array. WSL2 may need mirrored networking to accept inbound connections.
4. Same-data check: the loss on one fixed batch, Mac (Metal) vs. NVIDIA (CUDA), same weights. This measures numeric drift between the backends.

## Sources
- mlx-lm `tuner/lora.py`, `tuner/utils.py`, `lora.py`: https://github.com/ml-explore/mlx-lm
- MLX `optimizers.py`: https://github.com/ml-explore/mlx
- PEFT `tuners/lora/layer.py`, `tuners/lora/config.py`, `utils/constants.py`: https://github.com/huggingface/peft
- MLX quantize: https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html
- bitsandbytes 4-bit: https://huggingface.co/docs/bitsandbytes/main/en/reference/nn/linear4bit
- MLX distributed: https://ml-explore.github.io/mlx/build/html/usage/distributed.html
- MLX lazy evaluation: https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html

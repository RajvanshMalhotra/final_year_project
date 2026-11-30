# M10 — Kernel Speed Test

**Status:** 🟡 Code written · not run yet (Colab was on CPU, needs a T4 GPU)
**File:** `spikes/kernel_test/bench_kernels.py` (205 lines)

## What it is
A quick check of the kernel-agent idea (V3): **can an LLM-written GPU kernel beat the built-in ones?** The "LLM" is Claude, writing each kernel in one go with no retries.

## What competes
| Op | LLM-written (Triton) | Built-in contestants |
|---|---|---|
| RMSNorm (memory-heavy) | `_rmsnorm_kernel` | plain PyTorch, torch.compile, Liger Kernel |
| Attention (math-heavy) | `_attn_kernel` (FlashAttention-style) | plain PyTorch, torch.compile, PyTorch SDPA (FlashAttention / memory-efficient) |

## Rules
1. First check the answer matches plain PyTorch. Wrong = **FAIL**.
2. Then time it. Report GB/s for RMSNorm and TFLOP/s for attention.
3. Forward pass only, fp16.

## Limits
- On a T4, real FlashAttention-2 can't run (it needs an RTX 3090 or newer). Rerun on a rented 3090 for that comparison.
- One try only. A real kernel agent would retry using the error messages.

## To run
Colab → Runtime → Change runtime type → **T4 GPU**, then `pip install triton liger-kernel` and run the script.

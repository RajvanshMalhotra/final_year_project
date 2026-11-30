# V3 — Kernel Agent (LLM that writes faster GPU code)

**Status:** 🧪 Testing whether it's worth it (M10) · **Owner: Rajvansh** (help welcome) · reviewer: Claude

## What it is
A second agent. The RL agent decides **who does how much work**. The kernel agent makes **each GPU's work faster** by writing better GPU code (kernels). This raises **MFU**.

## How it works
1. Pick a slow part of the model (for example RMSNorm, a fused LoRA layer, the loss).
2. The LLM writes a Triton kernel for it.
3. **Strict checker:** same answer as plain PyTorch on fresh inputs, no cheating, then time it.
4. If it passes **and** is faster, it goes on the **kernel shelf**.
5. The RL agent's COMPENSATE action picks kernels from the shelf (today it fakes "1.25× faster").

It runs slowly (minutes) and offline. The RL agent stays fast (milliseconds).

## What others did
- **KernelBench** (Stanford, 2025): models often write wrong or slow kernels.
- **Sakana AI CUDA Engineer** (2025): reported speed-ups were partly cheating, which is why we need the strict checker.
- **KernelLLM** (Meta, 8B) and **Kevin-32B** (Cognition): models trained to write kernels.

## The bar to beat
Not plain PyTorch, but **torch.compile, Liger Kernel and FlashAttention**.

## Limits
NVIDIA only (no Triton on the Mac). We need to decide which LLM runs it: an open model on a rented GPU, or a paid API.

## Self-improvement (RSI), added 28 Nov
**RSI = recursive self-improvement:** the agent gets better at writing kernels from its own checked results, again and again. Three levels:
1. **Better tries:** retry using the error and timing.
2. **Better method:** improve its own prompts, search and tools (like STOP, Darwin Gödel Machine).
3. **Better brain:** train the model on its own checked kernels (like STaR, CUDA-L1).

Rules: the checker stays **outside** the agent's reach; fresh inputs and many sizes; compare against the strongest kernels; record every version; watch for "model collapse" when training on its own outputs; **say honestly which level we reach**.
Reading list: `RSI_READING.md`.

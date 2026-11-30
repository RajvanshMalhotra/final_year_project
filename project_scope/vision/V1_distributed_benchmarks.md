# V1 — Distributed Training Benchmarks

**Status:** ⏳ Next · needs rented GPUs · **Owner: everyone** (Rajvansh, Sachin, Abhishek); pick parts P1–P4 in `TEAM_PLAN.md` · reviewer: Claude

**With 2 rented GPUs:** everything works except real HSDP, which needs at least 4 GPUs (2 groups of 2). On 2 GPUs it's a dummy version, and the results must say so.

## What it is
Learn each way of splitting training across GPUs, run each one on the **same model and data**, and compare them fairly.

## The ways we will try
| Name | Simple meaning | Good for |
|---|---|---|
| DDP | Every GPU has the full model, trains on different data, then they average | Model fits on one GPU |
| FSDP | Model cut into pieces; each GPU keeps one piece and borrows the rest when needed | Bigger models ⭐ main focus |
| ZeRO 1/2 | Cut only part of the memory (optimizer, gradients) | Middle ground |
| HSDP | FSDP inside a fast group, DDP between groups | Mixed fast/slow links ⭐ main focus |
| Pipeline | Layers split across GPUs like an assembly line | Big models, slower links |
| Tensor | Each layer's math split across GPUs | Very fast links only |
| Context | One long input split across GPUs | Long audio → voice model |
| Offload | One GPU, extra memory goes to CPU RAM | Baseline: do we even need more GPUs? |
| Mixes | e.g. FSDP + Tensor, DDP + Pipeline | Does combining win? |

## Hardware
- First test the code free on **Kaggle 2× T4**.
- Then rent **4 GPUs** (e.g. 4× RTX 3090/4090 on Vast.ai). We need 4 to fake HSDP as "2 groups of 2".
- Mac: single-machine and offload baselines, and DDP over gloo.

## What we record for each
Speed (tokens/s), GPU memory, time spent talking between GPUs, MFU, cost per hour. Fine-tuning first, inference if time allows.

## Output
One big table + plots: "which method wins, on what hardware, at what model size".

## How it connects
The winner becomes the setup for the voice fine-tune (V4). The numbers also calibrate the simulator (M6).

# V5 — Look Inside the Models (+ a small kernel model)

**Status:** 💭 Idea · side study, only if time allows

## Your idea in short
Like a JEE student learning from 3 teachers (small batch, Kota batch, Olympiad), we learn from 3 models of different sizes. We keep only the **core skill** of writing fast kernels, and put it into one small model (**≤500M parameters**).

## The problem
A model packs many ideas into the same weights (**superposition**). One weight helps with writing, thinking and other things all at once. So you can't just cut out "the good weights".

## Tools that do part of this today
| Tool | Simple meaning | Paper |
|---|---|---|
| Sparse autoencoder (SAE) | Splits mixed-up signals into clean single ideas | Anthropic 2023, 2024; Gemma Scope 2024 |
| Crosscoder | Compares 2+ models: shared ideas vs ideas only one model has (your "3 teachers" check) | Anthropic 2024 |
| Attribution graphs | Traces the path of thinking for one answer (your "threads") | Anthropic 2025 |
| Wanda / Minitron | Scores weights by use, cuts weak ones, retrains a bit | ICLR 2024 / NVIDIA 2024 |
| Distillation on reasoning | A small model learns from the teacher's step-by-step solutions | DeepSeek-R1 distill 2025 |

## What works and what doesn't
- ✅ Looking inside, finding shared vs unique ideas, shrinking **one** model.
- ✅ Training a small model on the checked tries of bigger models.
- ❌ Cutting weights out of 3 **different** models and gluing them into one. That doesn't work today.

## Realistic mini study
1. Qwen2.5-Coder 0.5B and 1.5B get the same kernel prompts.
2. Train a small crosscoder on their insides (should fit on the Mac; not tried yet).
3. Report which ideas are shared, which are model-only, and which fire when the kernel is right vs wrong.
4. Optional: fine-tune the 0.5B on checked kernels from bigger models.

# Cool Idea — a small, clean kernel-writing model from the "core skill" of bigger ones

Saved from our chat on 26–28 Nov 2026. This is an **active research area** (mechanistic interpretability + model compression). Nobody has fully solved it yet.

---

## 1. The idea (your words, short)

> Instead of one huge model, take a mixture of models (model 1, 2, 3, all different sizes). Give them the same prompts: "make this code fast, write good kernels." Some answers work, some error. Chain these episodes: what went right and what went wrong. That is a training set.
>
> Extract the weights from all three that contribute most to accurate code. Quantize them (not too much). Put them together into **one model with a cap of 500M parameters**. Test it.
>
> **Threads idea (like the movie Insidious):** the man going to the other realm carries a cup on a string, like the childhood string-telephone, so he can follow the thread back home. Attach a thread to every weight. The weights that get **pulled** are the ones that matter for code. Take those weights. Now the model isn't a black box, because we know what we put in. Link the nodes like a chain reaction. Run a **similarity search on the weights**: club similar ones together, push opposite ones apart into different layers, and project them into a whole new, smaller model.

## 2. Your follow-up: core skill, not data (the JEE analogy)

> A kid preparing for JEE learns from different sources and YouTube channels. What matters is the **core skill**, not the data. Teachers differ: one teaches a small batch, one teaches 100 students at Kota, one teaches only Olympiad rankers. The core knowledge is the same, but the **intuition and thinking** differ.
>
> First check: is the model **biased** toward one approach, or can it work **approach-agnostic**?
>
> Go into the model and see what it learns and how. If weight W1 does writing + thinking and adds no noise, but W2 does thinking and adds noise, that's a dilemma: thinking is critical, so we can't remove W2, but we should because of the noise. We need a way to **filter everything else out** so only the **pure knowledge** stays in the weights, and extract only those.

---

## 3. What research says

### ✅ What works (realistic)
**Learn from the checked tries of bigger models (distillation).**
- Big "teacher" models teach a small "student". Keep only answers that passed a test (rejection sampling / STaR).
- Already done for kernels: **Meta KernelLLM** (8B, trained on PyTorch→Triton pairs) and **Kevin-32B** (Cognition, learned from write → run → error/speed → retry).
- To pass on *how to think*, train on the teacher's **step-by-step reasoning**, not just final answers. That's how **DeepSeek-R1's small distilled models** (2025) got good at reasoning.
- **Qwen2.5-Coder-0.5B** is ~500M parameters, so it already fits your cap.

### ❌ What doesn't work (as described)
**Cutting weights out of 3 different models and gluing them into one.**
1. A weight only makes sense inside its own model, like a word in a sentence. Different-sized models don't line up.
2. Merging (Model Soups ICML 2022, TIES-merging NeurIPS 2023) only works for "siblings": same shape, same parent model.
3. **Superposition** (Anthropic, *Toy Models of Superposition*, 2022): a model packs many more ideas than it has weights, so each weight helps with many skills. Your W1/W2 dilemma is exactly this. W2's "noise" is really **other ideas sharing the same weights**.

### 🧵 Your "threads" already exist in research
| Your words | Research name | Paper |
|---|---|---|
| Thread on each weight, see which gets pulled | **Attribution / importance scoring** | Wanda (ICLR 2024): score each weight by how much it is used |
| Follow the thread back home | **Circuit discovery / attribution graphs** | ACDC (NeurIPS 2023); Anthropic attribution graphs (2025) |
| Keep the pulled weights, make it small | **Pruning + distillation** | NVIDIA Minitron (2024): score, cut weak parts, retrain a bit |
| Filter so only pure ideas remain | **Sparse autoencoders (SAEs)**: split mixed signals into clean single ideas | Anthropic *Towards Monosemanticity* (2023), *Scaling Monosemanticity* (2024); DeepMind Gemma Scope (2024) |
| 3 teachers: same core, different style | **Crosscoders**: compare models, find shared vs model-only ideas | Anthropic (2024) |
| Similarity search, club similar weights | **Feature matching / merging, weight clustering** | ZipIt! (ICLR 2024, same architecture only); Deep Compression (2016) |

**Key shift:** don't sort **weights**, sort **ideas** (directions inside the model). SAEs and crosscoders do that.

### The honest limit
- **Looking inside works today:** find ideas, label them, compare models, check bias.
- **Building a working model from only the extracted "pure knowledge" doesn't work yet.** SAEs don't capture the model perfectly and lose some ability, and transplanting features into a new model is unsolved. That's PhD-level open research.

---

## 4. A mini study that fits a BTech project
"Look inside before we extract":
1. Take Qwen2.5-Coder **0.5B** and **1.5B** (the "different teachers").
2. Give both the same kernel-writing prompts.
3. Train a small **crosscoder** on their insides (should fit on the M2 Mac; not tried yet).
4. Report: which ideas are **shared** (core skill), which are **model-only** (style/bias), and which fire when a kernel is **right vs wrong**.
5. Optional: fine-tune the 0.5B on checked kernels from bigger models (distillation), then use Wanda/Minitron "threads" to shrink it further, and compare.

**Status:** 💭 side study, only if time allows. See `project_scope/vision/V5_look_inside_models.md`.

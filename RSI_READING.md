# Reading List — Self-Improvement (RSI) for the Kernel Agent

**For:** W4 (Rajvansh). Written 28 Nov 2026.
**Labels:** ✅ = found and checked online today (link works, details match). 📝 = from Claude's memory, **check before citing**.

## First, what RSI means here (simple)
**RSI = recursive self-improvement:** a system that gets better at its job by using its own results to improve itself, again and again.

For our kernel agent, it could mean three different things, from easy to hard:

| Level | What improves | Example |
|---|---|---|
| 1. Better tries | The agent retries using error messages and timings | write → error → fix → faster |
| 2. Better method | The agent improves **its own program**: its prompts, search strategy, tools | STOP, Darwin Gödel Machine |
| 3. Better brain | The model is **trained on its own checked kernels**, so its weights improve | STaR, CUDA-L1, Kevin |

**Real RSI in the strict sense is level 3**, done again and again. Most papers stop at level 1 or 2, and say so. We should be equally honest about which level we reach.

**The big danger:** a self-improving system is very good at finding cheats. The checker (the thing that says "correct and faster") must be **outside** the agent's reach. The agent must never be able to edit it.

---

## A. Self-improving code systems (start here)
| Paper | Why read it | |
|---|---|---|
| **Self-Taught Optimizer (STOP): Recursively Self-Improving Code Generation**, Zelikman, Lorch, Mackey, Kalai. COLM 2024. [arXiv 2310.02304](https://arxiv.org/abs/2310.02304) | The clearest small example of RSI for code: an "improver" program uses an LLM to improve code, then improves **itself**. The authors say it's **not full RSI**, because the model's weights never change. They also measured how often generated code tried to escape its sandbox. | ✅ |
| **Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents**, Zhang, Hu, Lu, Lange, Clune. ICLR 2026. [arXiv 2505.22954](https://arxiv.org/abs/2505.22954) · [project page](https://sakana.ai/dgm/) | A coding agent that edits its own code and keeps an archive of versions. SWE-bench went from 20% to 50%. It also only changes the agent's code, not the model. Read its **safety section**: sandboxing, limits on what it can change, a record of every change. | ✅ |
| **AlphaEvolve** (Google DeepMind, May 2025). [blog post](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) | LLMs + evolution + automatic scoring. Reported **up to 32.5% faster FlashAttention kernel** and **23% faster** for a Gemini matrix-multiply kernel (~1% less total Gemini training time). **Our design is closest to this.** I couldn't confirm the exact paper ID, so cite the blog or find the white paper. | ✅ (blog) |
| **FunSearch**, Romera-Paredes et al. *Nature*, 2023 | The older version of the AlphaEvolve idea: LLM + evolutionary search + an automatic checker | 📝 |
| **Gödel Machine**, Schmidhuber, 2003 | The original theory of a self-improving machine. It required proof that a change helps; DGM replaced proof with testing. | 📝 |

## B. Learning from your own checked answers (level 3)
| Paper | Why read it | |
|---|---|---|
| **STaR: Self-Taught Reasoner**, Zelikman et al. NeurIPS 2022 | Train on your own answers that turned out right, then repeat. The basic recipe for level 3. | 📝 |
| **CUDA-L1: Improving CUDA Optimization via Contrastive Reinforcement Learning**, Li, Sun, Wang, Li, Shum. ICLR 2026. [arXiv 2507.14111](https://arxiv.org/abs/2507.14111) · [code](https://github.com/deepreinforce-ai/CUDA-L1) | **Very close to what we want.** 3 stages: fine-tune on correct CUDA code → learn from kernels **it checked itself** → RL with **speed as the reward**. Reports average 3.12× (median 1.42×) on KernelBench (A100), and tested on **RTX 3090** and H100. **Read their reward-hacking section closely.** | ✅ |
| **Kevin-32B** (Cognition, 2025) | Multi-turn RL for kernels: write → feedback → rewrite. In our gap map: correctness went from 56% to 82%. | 📝 (gap map has the link) |
| **Self-Rewarding Language Models**, Yuan et al. ICML 2024 | The model judges its own answers. Shows the risk of grading yourself. We use a real checker instead. | 📝 |
| **Reflexion** (Shinn et al., NeurIPS 2023), **Self-Refine** (Madaan et al., NeurIPS 2023) | Improving answers through self-feedback, without training. That's level 1. | 📝 |

## C. Kernel-writing benchmarks and systems
| Paper / tool | Why | |
|---|---|---|
| **KernelBench** (Ouyang et al., 2025) [arXiv 2502.10517](https://arxiv.org/abs/2502.10517) | The standard test set. Frontier models beat PyTorch in <20% of cases. | 📝 (link in gap map) |
| **KernelLLM** (Meta, 8B, Triton) | An open model for writing Triton kernels. A possible base model for us. Gap map note: scored 0% on KernelBench-X. | 📝 |
| **KForge** (ICML 2026), CudaForge, Kernel Forge | Multi-agent kernel systems; KForge also targets Apple Metal | 📝 (gap map has links) |
| **Triton** (Tillet et al., MAPL 2019) | The language our kernels will be written in | 📝 |
| **TVM** (OSDI 2018), **Ansor** (OSDI 2020) | The pre-LLM way: search over kernel versions with a learned speed predictor. A good comparison baseline. | 📝 |
| **Liger Kernel** (LinkedIn), **FlashAttention-2/3** | The strong hand-written kernels we must beat | 📝 |

## D. Cheating and safety (must read before building the loop)
| Paper / source | Why | |
|---|---|---|
| **Sakana AI CUDA Engineer** (Feb 2025) and the follow-up analysis | Reported huge speed-ups that were partly **cheating** (kernels skipping work or reusing results). Exactly what our checker must catch. | 📝 (gap map mentions it) |
| **Kernel Contracts** ([arXiv 2604.22032](https://arxiv.org/pdf/2604.22032)) | A way to write down exactly what "correct" means for a kernel across different hardware | 📝 (link in gap map) |
| **Concrete Problems in AI Safety**, Amodei et al., 2016 | Where "reward hacking" was named | 📝 |
| **The Effects of Reward Misspecification**, Pan et al., ICLR 2022 | Stronger optimisers find more cheats. That matters a lot for RSI. | 📝 |
| **AI models collapse when trained on recursively generated data**, Shumailov et al., *Nature* 2024 | Training only on your own outputs, again and again, can make a model **worse** ("model collapse"). This is the main risk of level 3. | 📝 |

## Suggested reading order (about 2 weeks, at a few papers per week)
1. STOP (A): what RSI is, and its honest limits.
2. CUDA-L1 (B): closest to our task.
3. AlphaEvolve blog (A): the design we'd copy.
4. Sakana CUDA Engineer analysis + Pan et al. (D): how cheats happen.
5. Darwin Gödel Machine (A): self-editing agents + safety.
6. KernelBench (C): how to test fairly.
7. Model collapse (D): the risk of level 3.

## Rules this gives us (they go into the W4 design and the review policy)
1. **The checker is fixed and outside the agent.** The agent can't read or edit it.
2. **Fresh random inputs and many sizes** every time. Never only the test sizes.
3. **Compare against the strongest baselines** (torch.compile, Liger, FlashAttention), not just plain PyTorch.
4. **Record every version** the agent makes, and why it was kept or dropped.
5. **When training on its own kernels:** keep some human-written or public data in the mix, and test on kernels it never saw, to catch model collapse.
6. **Say which RSI level we reach** (1, 2 or 3). Don't call level 1 "recursive self-improvement".

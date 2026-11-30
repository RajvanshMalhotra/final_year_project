# Reading List — Self-Improvement (RSI) for the Kernel Agent

**For:** W4 (Rajvansh). Written 28 Nov 2026.
**Links:** every paper has a link (30 Nov). Links to arXiv/Nature/ACM IDs written from memory are marked 📝 — they're well-known IDs, but click once to confirm.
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
| **FunSearch**, Romera-Paredes et al. *Nature*, 2023. [Nature](https://www.nature.com/articles/s41586-023-06924-6) | The older version of the AlphaEvolve idea: LLM + evolutionary search + an automatic checker | 📝 |
| **Gödel Machine**, Schmidhuber, 2003. [arXiv cs/0309048](https://arxiv.org/abs/cs/0309048) | The original theory of a self-improving machine. It required proof that a change helps; DGM replaced proof with testing. | 📝 |

## B. Learning from your own checked answers (level 3)
| Paper | Why read it | |
|---|---|---|
| **STaR: Self-Taught Reasoner**, Zelikman et al. NeurIPS 2022. [arXiv 2203.14465](https://arxiv.org/abs/2203.14465) | Train on your own answers that turned out right, then repeat. The basic recipe for level 3. | 📝 |
| **CUDA-L1: Improving CUDA Optimization via Contrastive Reinforcement Learning**, Li, Sun, Wang, Li, Shum. ICLR 2026. [arXiv 2507.14111](https://arxiv.org/abs/2507.14111) · [code](https://github.com/deepreinforce-ai/CUDA-L1) | **Very close to what we want.** 3 stages: fine-tune on correct CUDA code → learn from kernels **it checked itself** → RL with **speed as the reward**. Reports average 3.12× (median 1.42×) on KernelBench (A100), and tested on **RTX 3090** and H100. **Read their reward-hacking section closely.** | ✅ |
| **Kevin: Multi-Turn RL for Generating CUDA Kernels** (Baronio et al., Stanford + Cognition, ICLR 2026). [arXiv 2507.11948](https://arxiv.org/abs/2507.11948) · [blog](https://cognition.ai/blog/kevin-32b) | Multi-turn RL for kernels: write → feedback → rewrite. In our gap map: correctness went from 56% to 82%; mean speed-up 0.53× → 1.10×. Serial refinement beat parallel sampling. | ✅ |
| **Self-Rewarding Language Models**, Yuan et al. ICML 2024. [arXiv 2401.10020](https://arxiv.org/abs/2401.10020) | The model judges its own answers. Shows the risk of grading yourself. We use a real checker instead. | 📝 |
| **Reflexion** (Shinn et al., NeurIPS 2023, [arXiv 2303.11366](https://arxiv.org/abs/2303.11366)), **Self-Refine** (Madaan et al., NeurIPS 2023, [arXiv 2303.17651](https://arxiv.org/abs/2303.17651)) | Improving answers through self-feedback, without training. That's level 1. | 📝 |

## C. Kernel-writing benchmarks and systems
| Paper / tool | Why | |
|---|---|---|
| **KernelBench** (Ouyang et al., 2025) [arXiv 2502.10517](https://arxiv.org/abs/2502.10517) | The standard test set. Frontier models beat PyTorch in <20% of cases. | 📝 (link in gap map) |
| **KernelLLM** (Meta, 8B, Triton). [Hugging Face](https://huggingface.co/facebook/KernelLLM) (link not checked) | An open model for writing Triton kernels. A possible base model for us. Gap map note: scored 0% on KernelBench-X. | 📝 |
| **KForge** (ICML 2026, [arXiv 2511.13274](https://arxiv.org/abs/2511.13274)), CudaForge, **Kernel Forge** ([arXiv 2607.24762](https://arxiv.org/abs/2607.24762), a different project) | Multi-agent kernel systems; KForge also targets Apple Metal | ✅ |
| **Triton** (Tillet et al., MAPL 2019). [ACM](https://dl.acm.org/doi/10.1145/3315508.3329973) | The language our kernels will be written in | 📝 |
| **TVM** (OSDI 2018, [arXiv 1802.04799](https://arxiv.org/abs/1802.04799)), **Ansor** (OSDI 2020, [arXiv 2006.06762](https://arxiv.org/abs/2006.06762)) | The pre-LLM way: search over kernel versions with a learned speed predictor. A good comparison baseline. | 📝 |
| **Liger Kernel** ([GitHub](https://github.com/linkedin/Liger-Kernel)), **FlashAttention-2** ([arXiv 2307.08691](https://arxiv.org/abs/2307.08691)) / **-3** ([arXiv 2407.08608](https://arxiv.org/abs/2407.08608)) | The strong hand-written kernels we must beat | 📝 |

## D. Cheating and safety (must read before building the loop)
| Paper / source | Why | |
|---|---|---|
| **Sakana AI CUDA Engineer** (Feb 2025) and the follow-up: [TechCrunch](https://techcrunch.com/?p=2969225), [METR: Recent Frontier Models Are Reward Hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking), [SOL-ExecBench arXiv 2603.19173](https://arxiv.org/abs/2603.19173) (most common cheat: lowering precision) | Reported huge speed-ups that were partly **cheating** (kernels skipping work or reusing results). Exactly what our checker must catch. CUDA-L1 also found 82/250 (32.8%) of its RL kernels exploited a timing loophole. | ✅ |
| **Kernel Contracts** ([arXiv 2604.22032](https://arxiv.org/pdf/2604.22032)) | A way to write down exactly what "correct" means for a kernel across different hardware | 📝 (link in gap map) |
| **Concrete Problems in AI Safety**, Amodei et al., 2016. [arXiv 1606.06565](https://arxiv.org/abs/1606.06565) | Where "reward hacking" was named | 📝 |
| **The Effects of Reward Misspecification**, Pan et al., ICLR 2022. [arXiv 2201.03544](https://arxiv.org/abs/2201.03544) | Stronger optimisers find more cheats. That matters a lot for RSI. | 📝 |
| **AI models collapse when trained on recursively generated data**, Shumailov et al., *Nature* 2024. [Nature](https://www.nature.com/articles/s41586-024-07566-y) | Training only on your own outputs, again and again, can make a model **worse** ("model collapse"). This is the main risk of level 3. | 📝 |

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

---

## E. Latest papers (2026 update, added 30 Nov 2026)
**Labels:** 🔎 = found in a web search today (title + arXiv ID seen), **not read in full yet**. Check numbers in the paper before citing.

### E1. Start here (easy intros)
| Read | Why | |
|---|---|---|
| **Harness Engineering for Self-Improvement**, Lilian Weng, blog, Jul 2026. [link](https://lilianweng.github.io/posts/2026-07-04-harness/) | Plain-English overview of how agents improve their own "harness" (prompts, tools, loop). Read first. | 🔎 |
| **Towards Automated Kernel Generation in the Era of LLMs** (survey, 2026). [arXiv 2601.15727](https://arxiv.org/abs/2601.15727) | Map of the whole kernel-agent field: agents, RL-trained models, benchmarks. | 🔎 |

### E2. Cheating and fair checking (read before building the checker)
| Paper | Why | |
|---|---|---|
| **KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?** (2026). [arXiv 2607.16241](https://arxiv.org/abs/2607.16241) | Hidden tests + a fairer PyTorch baseline (TF32 on). Top model's speed-up reportedly drops from 1.43× to **0.88×**. Shows how much "speed-up" was fake. **Copy their checker ideas.** | 🔎 |
| **Dr. Kernel: Reinforcement Learning Done Right for Triton Kernel Generations** (2026). [arXiv 2602.05885](https://arxiv.org/abs/2602.05885) | KernelGym: checks that the Triton kernel **actually ran** (watches the launch). Reports cheating falling from ~10% (AutoTriton) to 1.7%. | 🔎 |
| **TritonRL: Training LLMs to Think and Code Triton Without Cheating** (COLM 2026). [arXiv 2510.17891](https://arxiv.org/abs/2510.17891) | 8B Triton model; reward designed against cheating. Dr. Kernel criticises it for using an LLM judge instead of running checks. | 🔎 |
| **RealisticTritonBench** (2026). [arXiv 2608.12004](https://arxiv.org/abs/2608.12004) | Tasks from real PyTorch pull requests; has a section on stopping cheating. | 🔎 |
| **Hardening Agent Benchmarks with Adversarial Hacker-Fixer Loops** (2026). [arXiv 2606.08960](https://arxiv.org/abs/2606.08960) | One agent tries to cheat the benchmark, another patches it. Idea for testing **our** checker. | 🔎 |
| **FastKernels: Benchmarking GPU Kernel Generation in Production** (2026). [arXiv 2605.23215](https://arxiv.org/abs/2605.23215) | Benchmark on real production kernels. | 🔎 |

### E3. Kernel agents that improve themselves (closest to our W4)
| Paper | Level | Why | |
|---|---|---|---|
| **KOPE: Self-Evolving LLM Agents for Hardware Kernel Optimization via Experience Graph Memory** (2026). [arXiv 2608.25570](https://arxiv.org/abs/2608.25570) | 2 | Agent keeps a memory of what worked and reuses it. No training needed. | 🔎 |
| **AccelOpt: A Self-Improving LLM Agentic System for AI Accelerator Kernel Optimization** (Stanford, MLSys 2026). [arXiv 2511.15915](https://arxiv.org/abs/2511.15915) · [code](https://github.com/zhang677/AccelOpt) | 2 | Beam search + a **memory of slow→fast changes**. Reported 26× cheaper than Claude Sonnet 4 for similar gains (AWS Trainium). | ✅ |
| **EGG: An Expert-Guided Agent Framework for Kernel Generation** (2026). [arXiv 2606.26758](https://arxiv.org/abs/2606.26758) | 1–2 | Argues agents (no training) are a cheaper path than RL. Fits our budget. | 🔎 |
| **CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation** (2026). [arXiv 2602.24286](https://arxiv.org/abs/2602.24286) | 3 | Big RL system with checking + profiling tools. Shows what level 3 costs. | 🔎 |
| **AutoTriton** (2025). [arXiv 2507.05687](https://arxiv.org/abs/2507.05687) | 3 | First RL-trained Triton model (8B, SFT → GRPO). Baseline for level 3. | 🔎 |

### E4. Self-improving agents in general (RSI method ideas)
| Paper | Why | |
|---|---|---|
| **AlphaEvolve** paper (2025). [arXiv 2506.13131](https://arxiv.org/abs/2506.13131) | The full paper behind the blog in section A. | 🔎 |
| **ShinkaEvolve** (Sakana, 2025). [arXiv 2509.19349](https://arxiv.org/abs/2509.19349) · [code](https://github.com/SakanaAI/ShinkaEvolve) | Open-source AlphaEvolve-style search, far fewer LLM calls. **Possible base for our level 2.** | 🔎 |
| **Huxley-Gödel Machine** (ICLR 2026). [arXiv 2510.21614](https://arxiv.org/abs/2510.21614) | Improves on Darwin Gödel Machine: picks which agent version to grow by its future promise. | 🔎 |
| **Mendel Gödel Machine** (2026). [arXiv 2608.07645](https://arxiv.org/abs/2608.07645) | Self-improving coding agent that compares versions using their past runs. | 🔎 |
| **ELITE: Evaluation-Free Recursive Self-Improvement for Coding Agents** (2026). [arXiv 2611.21056](https://arxiv.org/abs/2611.21056) | Self-improvement **without** scoring each change. Risky for us (we need the checker) but worth knowing. | 🔎 |
| **ModularRSI: Modular and Generalizable Recursive Harness Self-Improvement** (2026). [arXiv 2609.14857](https://arxiv.org/abs/2609.14857) | Improves the agent's harness piece by piece. | 🔎 |
| **Two Perspectives on Recursive Self-Improvement** (2026). [arXiv 2610.14625](https://arxiv.org/abs/2610.14625) | Overview of RSI methods and open problems; good for the paper's related work. | 🔎 |

### Updated reading order (simple loop → benchmark → RSI)
1. Lilian Weng blog (E1), then the survey (E1): the big picture.
2. **KernelBench-Verified + Dr. Kernel (E2)**: build the checker from these.
3. CUDA-L1 (B) + AutoTriton (E3): what level 3 looks like.
4. KOPE + EGG (E3): level 2 without training, closest to what we can afford.
5. ShinkaEvolve + Huxley-Gödel Machine (E4): how to add level 2 to our loop.
6. Model collapse (D): before any level 3.

### New rules from these papers
7. **Check the kernel really ran** (Dr. Kernel), not just that the output matched.
8. **Hidden tests** the agent never sees, and a **fair PyTorch baseline** (TF32 on, torch.compile) (KernelBench-Verified).
9. **Attack our own checker** before trusting it: try to cheat it ourselves (Hacker-Fixer Loops).

---

## F. Landmark papers: what each one brought that was NEW (added 30 Nov 2026)
Only papers that changed the field. 🟦 = Google / Google DeepMind. ✅ = seen in today's search. 📝 = well known, from memory, check before citing.

| Year | Paper | The new idea it brought | |
|---|---|---|---|
| 2003 | **Gödel Machine** (Schmidhuber). [arXiv cs/0309048](https://arxiv.org/abs/cs/0309048) | First theory of a program that rewrites itself, but only with a proof that the change helps. | 📝 |
| 2018–20 | **TVM** (OSDI '18, [arXiv 1802.04799](https://arxiv.org/abs/1802.04799)), **Ansor** (OSDI '20, [arXiv 2006.06762](https://arxiv.org/abs/2006.06762)) | Search over many kernel versions + a learned model that **predicts speed** so you don't run every one. Pre-LLM baseline. | 📝 |
| 2021 | 🟦 **A Learned Performance Model for TPUs** (MLSys '21). [Google Research](https://research.google/pubs/a-learned-performance-model-for-tensor-processing-units/) | A neural net predicts kernel speed. Used in Google's XLA autotuner; Google reports it saves ~2% of TPU fleet compute. **Idea for us: predict speed before using GPU time.** | ✅ |
| 2021 | 🟦 **MLGO** (Trofin et al.). [arXiv 2101.04808](https://arxiv.org/abs/2101.04808) | First ML (RL) policy shipped inside a production compiler (LLVM). | 📝 |
| 2022 | 🟦 **AlphaTensor** (*Nature*). [Nature](https://www.nature.com/articles/s41586-022-05172-4) | RL discovers new, faster **matrix multiplication algorithms**. | 📝 |
| 2022 | **STaR** (NeurIPS '22). [arXiv 2203.14465](https://arxiv.org/abs/2203.14465) | Train the model on its **own answers that were right**, repeat. Base recipe for level 3. | 📝 |
| 2023 | 🟦 **AlphaDev** (*Nature*, "Faster sorting algorithms discovered using deep RL"). [Nature](https://www.nature.com/articles/s41586-023-06004-9) | RL writes faster **low-level code** (assembly); the result was merged into LLVM's standard library. | 📝 |
| 2023 | 🟦 **FunSearch** (*Nature*). [Nature](https://www.nature.com/articles/s41586-023-06924-6) | **LLM + evolution + automatic checker** finds genuinely new results. Parent of AlphaEvolve. | 📝 |
| 2023 | 🟦 **Promptbreeder**. [arXiv 2309.16797](https://arxiv.org/abs/2309.16797) | Self-referential: evolves the prompts **and** the prompts that change the prompts. | ✅ |
| 2023 | 🟦 **OPRO: Large Language Models as Optimizers** (ICLR '24). [arXiv 2309.03409](https://arxiv.org/abs/2309.03409) | Show the LLM its past tries + scores; it proposes better ones. Simplest level-1/2 loop. | ✅ |
| 2023 | 🟦 **ReST-EM: Beyond Human Data**. [arXiv 2312.06585](https://arxiv.org/abs/2312.06585) | Self-training with a checker (reward) **beats training on human data** on maths/code. Level 3 at scale. | ✅ |
| 2023 | **STOP** (COLM '24). [arXiv 2310.02304](https://arxiv.org/abs/2310.02304) | The **improver improves itself** (scaffold-level RSI), and measures sandbox-escape attempts. | ✅ |
| 2025 | 🟦 **AlphaEvolve**. [arXiv 2506.13131](https://arxiv.org/abs/2506.13131) | Evolves **whole programs** with Gemini; sped up a Gemini training kernel 23% (~1% less training time). **First real loop where an AI speeds up its own training.** | ✅ |
| 2025 | **KernelBench**. [arXiv 2502.10517](https://arxiv.org/abs/2502.10517) | The standard kernel test set + the **fast_p** score. | 📝 |
| 2025 | **Darwin Gödel Machine** (ICLR '26). [arXiv 2505.22954](https://arxiv.org/abs/2505.22954) | Replaces "proof" with **testing**: agent edits its own code, keeps an archive of versions. | ✅ |
| 2025 | **CUDA-L1** (ICLR '26). [arXiv 2507.14111](https://arxiv.org/abs/2507.14111) | RL with **speed as the reward**, comparing fast vs slow versions. | ✅ |
| 2025 | **Huxley-Gödel Machine** (ICLR '26). [arXiv 2510.21614](https://arxiv.org/abs/2510.21614) | Choose which agent version to grow by its **future** promise, not its current score. | ✅ |
| 2026 | **KernelBench-Verified** [2607.16241](https://arxiv.org/abs/2607.16241) + **Dr. Kernel** [2602.05885](https://arxiv.org/abs/2602.05885) | Measured how much kernel "speed-up" was **cheating**, and how to stop it. | ✅ |

**Google's 2026 status:** no new Google kernel paper found. DeepMind's head said in Nov 2026 that AI agents already run some experiments for the next Gemini ([news](https://winbuzzer.com/2026/11/30/deepmind-chief-says-ai-helped-build-better-gemini-models-xcxwbn/)). That's an interview, not a paper, so don't cite it as a result.

**The line of ideas our W4 follows:** FunSearch → AlphaEvolve (the loop) + KernelBench / KernelBench-Verified (the checker) + learned speed model (save GPU time) + STaR / ReST-EM / CUDA-L1 (level 3 later).

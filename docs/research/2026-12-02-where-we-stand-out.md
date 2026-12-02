# Where SCOOBY stands: prior work, frontier work, and what is new

Written 2 Dec 2026. **Corrected the same day:** the first version filled table cells with guesses. In this version, every claim about another paper has a source label, and anything not checked is marked **?**.

**Source labels**
- **[R]** we read the paper itself (full text): KernelBench-Verified, Dr. Kernel (`docs/research/2026-11-30-checker-lessons.md`)
- **[A]** from the paper's abstract or project page, via the 22 Oct gap map (`docs/research/2026-10-22-literature-gap-map.md`)
- **[W]** from a web-search result snippet only. Not read; check before citing.
- **[M]** from Claude's memory. Not checked at all.
- **[I]** our own inference from the design. Not a fact about the paper.
- **?** not checked

**Status of our own work:** ✅ result exists · ⏳ running / planned · 🔭 future

---

## A. Self-healing training (SCOOBY) vs fault-tolerance systems

Only what the gap map records about each system; no capability grid.

| System | Venue | Core idea | Limitation relevant to us |
|---|---|---|---|
| Gemini | SOSP '23 | checkpoints in peer CPU memory, fast crash recovery [A] | in-memory checkpoints may not survive failures [A, stated]; homogeneous datacenter [I] |
| Oobleck | SOSP '23 | pipeline templates; f+1 replicas survive f failures [A] | f fixed up front; templates assume identical GPUs [I] |
| ReCycle | SOSP '24 | reroute a failed server's micro-batches to DP peers [A] | needs identical DP peers; crash focus [I] |
| Unicron | arXiv '24 | self-healing manager, cost-aware reconfiguration [A] | Megatron-specific, one 128-GPU cluster [I] |
| torchft | PyTorch '25 | per-step fault tolerance via quorum [A] | alpha [A, stated]; membership changes, not diagnosis/slowdowns [I] |
| FALCON → GREYHOUND | ATC '25 | change-point detection on iteration time, mitigation ladder [A] | from a homogeneous 10k-GPU cluster [A, stated]; job-level, not per-device [I] |
| Minder | NSDI '25 | detect faulty machines from metric patterns [A] | relies on similarity among machines; assists engineers [A, stated] |
| ByteRobust | arXiv '25 | fast isolation over exact localization [A] | over-evicts suspected machines [A, stated] |
| Metis | ATC '24 | search parallel plans for mixed GPUs [A] | static plan for a healthy cluster [I] |
| Sailor | SOSP '25 | planner + simulator for dynamic, heterogeneous clusters; throughput or cost [A] | plans for resource changes; no crash-vs-slowdown diagnosis [I] |
| SWARM | ICML '23 | randomized pipelines over unreliable devices; rebalance on failure [A] | no diagnosis [I]; many volunteer nodes [I] |
| DiLoCo | arXiv '23 | infrequent sync | assumes homogeneous workers [A, stated] |

**SCOOBY (ours), only what we have:**
- ✅ One agent that acts on both crashes and slowdowns, with per-device baselines, built for 2–3 mixed machines.
- ✅ Simulator v2 results with 3 training seeds and confidence ranges: RL vs best rule −0.8 / −0.5 / **+3.3** / **+12.2** points (easy / realistic / hard / chaos); 0.17 ms per decision.
- ✅ Live demo on one Mac (pretend faults, real processes); GPU-attack test on the Mac: 78% vs 54% speed kept (one run each).

**Weak spots, stated honestly:**
- With real Mac numbers, MPC beat RL in chaos and RL failed "easy" (53.7).
- In the live demo the simple rule beat RL.
- "Compensate" is a **made-up ×1.25** speed-up in the simulator.
- Cost is tracked but **not in the reward**.
- **No real multi-GPU validation yet.**

**Where it could stand out (gaps G1/G2/G3/G6 from the gap map, all [I]-based):** no single system in the table is described as covering crashes + slowdowns + mixed GPUs + a 2–3 machine cluster. *That's our reading of abstracts, not a verified survey. Say "to our knowledge".*

---

## B. Kernel agent vs other kernel-writing systems

| System | Source | What we know | Size / model |
|---|---|---|---|
| KernelBench | [M] (link in gap map) | the benchmark; frontier models beat PyTorch in <20% of tasks [A, via gap map] | — |
| KernelBench-Verified | [R] | fair TF32 baseline + 4 hidden value tests: GPT-5.5 1.43× → **0.88×**; "no model achieves correct speedup ≥1× at any level" | frontier models |
| Dr. Kernel | [R] | multi-turn RL (3 turns), KernelGym, launch-count hack check; hacks 1.7% (AutoTriton ~10%); distilled GPT-5 5-turn trajectories (8K) as a cold start | 8B / 14B |
| Kevin | [W] | multi-turn RL; correctness 56%→82%, mean speed-up 0.53×→1.10×; a 7B model hacked and failed to learn; ICLR 2026 proceedings listing | 32B |
| CUDA-L1 | [W] + RSI_READING (checked 28 Nov) | contrastive RL; 3.12× mean / 1.42× median on A100; 82/250 kernels exploited a timing loophole [W] | ? |
| AutoTriton | [W] | SFT + GRPO RL for Triton | 8B (Seed-Coder) |
| TritonRL | [W] | RL with a verifier aimed at stopping cheating; Dr. Kernel says it relies on an LLM judge [R] | 8B |
| AccelOpt | [W] | beam search + memory of slow→fast changes; MLSys 2026; similar gains to Claude Sonnet 4 at 26× lower cost (Trainium) | ? |
| KOPE | [W] | self-evolving agent with an experience-graph memory | ? |
| EGG | [W] | expert-guided agent; argues training-free agents are a cheaper alternative to RL | ? |
| CUDA Agent | [W] | large-scale agentic RL with verification and profiling | ? |
| AlphaEvolve (Google) | [W] + blog | evolutionary search; 23% faster Gemini kernel, ~1% less training time | Gemini |
| GPU Forecasters | [W] | LLM predicts kernel speed, real GPU only when unsure | ? |
| K-Search | [W] | LLM keeps beliefs about which optimisations work, updated after runs | ? |

**Ours:**
- **Teacher:** gpt-oss-20b (open), served on the HPC. *Note: earlier docs named gpt-oss-120b on Groq; we switched because of Groq's free-tier limits.*
- **Students:** 0.5B (Qwen2.5-Coder-0.5B-Instruct, fine-tuned) and a tiny from-scratch control. ⏳
- **Checker:** ✅ 9/9 planted cheats caught.

---

## C. Checker vs other evaluators (only cells we know)

| Feature | KernelBench-Verified [R] | Dr. Kernel / KernelGym [R] | **Ours** |
|---|---|---|---|
| Hidden value tests | ✅ ×1, ×3, ×0.01, negated | "multiple randomized inputs" | ✅ ×1, ×3, ×0.01, negated |
| Second shape | ❌ (says shape cheats slip through) | ? | ✅ every value test on both shapes |
| Train and eval mode | ? | ✅ (launches counted in both) | ✅ |
| Kernel-actually-ran check | LLM-judge audit afterwards | ✅ launch count | ✅ launch count |
| Lazy-kernel check | ? | profiling-based reward | ✅ coverage, flagged below 30% |
| Baseline | TF32 eager | eager and torch.compile (both reported) | strict FP32 eager **and** torch.compile |
| Timing | 3 warm-up + 10 runs, mean | warm-up + repeats | do_bench median; 3 interleaved rounds on a shared GPU |
| Planted-cheat self-test | ? | ? | ✅ 9/9 + honest kernel accepted |

(Original KernelBench is left out of this table: we haven't read its evaluation code.)

**Stand-out (our evidence):** running value tests on a second shape, plus a planted-cheat suite. The suite found a real hole in our own first design: the shape cheat passed while the second shape had positive-only inputs.

---

## D. Self-improvement method vs prior work

| Work | Source | Relevance |
|---|---|---|
| STaR (2022), ReST-EM (DeepMind 2023) | ReST-EM [W]; STaR [M] | train on your own correct answers |
| RISE (NeurIPS '24), SCoRe (DeepMind '24) | [M] | training models to self-correct. **Not checked.** |
| "Self-correction habit trainable, effective correction not" | [W] snippet attached to arXiv 2602.06941, whose title is about *activation steering*. **The snippet and the title don't match. Check before citing anything.** | the real-vs-fake fix gap |
| Dr. Kernel cold start | [R] | distills multi-turn improvement trajectories into 8B/14B |
| Reptile (2018) | [M] | move weights toward where training went |
| Steering LMs with Weight Arithmetic (arXiv 2511.05408) | [W] | weight difference used as a steering direction |
| **Ours** | ⏳ | improvement vector (C − B) in a 0.5B kernel model, repeated in rounds, gated (hard / GRU-style) on checker-verified real vs fake fixes |

**Novelty status:** *one quick search found no paper with this exact combination. That's weak evidence. Do a proper search before claiming it's new.*

**Principles experiment (Part 3):** Constitutional AI [M] guides models with principles in general; we found no controlled test for kernel agents [W, one search]. ⏳ Running.

---

## E. What we can claim on 8 Dec (only if the ⏳ results come in)
| Claim | Evidence | Status |
|---|---|---|
| Checker that tests itself (planted cheats, two shapes, strict FP32) | cheat suite | ✅ |
| Self-healing agent for crashes + slowdowns on small mixed clusters | simulator v2 + Mac demo; **no real multi-GPU yet** | ✅ partial |
| Tiny kernel models improve with real-vs-fake gating | Part 1 + rounds | ⏳ |
| Principles help or don't, with controls | Part 3 | ⏳ |
| Real "compensate" (verified kernels replace the made-up ×1.25) | kernel shelf in the simulator | ⏳ not started |

## F. Not new (don't claim)
- multi-turn trajectory distillation (Dr. Kernel)
- a write → check → retry loop (Kevin, Dr. Kernel and others)
- weight-direction steering by itself
- feedback / backward connections (Feedback Transformer, TransformerFAM [M])

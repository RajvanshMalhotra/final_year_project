# Where SCOOBY stands: prior work, frontier work, and what is actually new

Written 2 Dec 2026, for the final PPT and the paper's related-work section.

**Labels**
- ✅ = we have the result now
- ⏳ = experiment running or planned before 8 Dec
- 🔭 = designed, future work
- [S] = the paper says so itself; [C] = a later paper says so; [I] = our reading of the design, so check the PDF before citing
- Sources: `docs/research/2026-10-22-literature-gap-map.md`, `docs/research/2026-11-30-checker-lessons.md`, `RSI_READING.md`

**One-line position:** *SCOOBY keeps training alive on small, mixed GPU clusters with one decision engine for crashes and slowdowns. Its kernel agent makes each GPU faster, using a small model that improves itself, and every speed-up is verified by a cheat-proof checker.*

---

## A. Self-healing training (SCOOBY's agent) vs fault-tolerance systems

| System | Venue | Crash | Slowdown | Mixed GPUs | Small cluster | Cost ($) aware | Decides by itself | What it lacks for our setting |
|---|---|---|---|---|---|---|---|---|
| Gemini | SOSP '23 | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ | crash-only; datacenter [I] |
| Oobleck | SOSP '23 | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ | identical-GPU templates; fixed tolerance f [I] |
| ReCycle | SOSP '24 | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ | needs identical DP peers [I] |
| Unicron | arXiv '24 | ✅ | partly | ❌ | ❌ | ✅ | ✅ | Megatron, one 128-GPU cluster [I] |
| torchft | PyTorch '25 | ✅ | ❌ | ❌ | ❌ | ❌ | membership only | no diagnosis, no slowdowns [I] |
| GREYHOUND | ATC '25 | ❌ | ✅ | ❌ | ❌ | ❌ | ✅ | job-level detection; homogeneous production data [S] |
| Minder | NSDI '25 | detects | detects | ❌ | ❌ | ❌ | ❌ (assists engineers) [S] | assumes machines look alike [S] |
| ByteRobust | arXiv '25 | ✅ | ✅ | ❌ | ❌ | ❌ | ✅ | over-evicts, fine with 9,600 GPUs, not with 3 [S] |
| Metis | ATC '24 | ❌ | ❌ | ✅ | ❌ | ❌ | static plan | plans for a healthy cluster [I] |
| Sailor (closest) | SOSP '25 | resource changes | ❌ | ✅ | ❌ | ✅ | ✅ | plans for changes, doesn't diagnose crash vs slowdown [I] |
| SWARM | ICML '23 | reroutes | reroutes | ✅ | ❌ (volunteers) | ❌ | ✅ | no diagnosis [I] |
| DiLoCo | arXiv '23 | ❌ | tolerant | ❌ (assumes homogeneous) [S] | — | ❌ | — | changes training dynamics [S] |
| **SCOOBY** | ours | ✅ | ✅ | ✅ | ✅ (2–3 machines) | ⚠️ cost tracked, **not yet in the reward** | ✅ (RL + MPC + rules, 0.17 ms/decision) | real multi-GPU validation ⏳ |

**Where SCOOBY stands out (the cross-cutting gaps from the 22 Oct gap map):**
- **G1 + G3: one decision for crashes AND slowdowns on mixed hardware.** No single system above covers all of crash, slowdown, mixed GPUs and a small cluster. ✅ built; validated in simulation and on one Mac.
- **G2: each device judged against its own baseline**, not its peers (Minder's stated weakness). ✅
- **G6: small consumer clusters** (gloo, Wi-Fi, 2–3 machines, where evicting one device loses ⅓ of capacity). ✅ simulator + live demo.
- **N1: "wait or act"**, a duration-aware choice for slowdowns. GREYHOUND reports production slowdowns lasting from <1 min to ~10 h, and that operators often treat them like crashes. ✅ in the agent.
- **G7 / N2: "compensate, don't evict"**, using a faster kernel on the slow device. Today this is a **fake ×1.25** speed-up. ⏳ It becomes real when the kernel agent's verified kernels plug in.

**Honest weak spots:**
- With real Mac numbers, MPC beats RL in chaos, and RL fails the "easy" level.
- The live demo rule beat RL (old model).
- The GPU attack test is one run each.
- Real multi-GPU validation is not done yet.
- Say all of this.

---

## B. The kernel agent vs frontier kernel-writing systems

| System | Year / venue | Model | Open | Multi-turn | Self-improvement level* | Checker strength | Reported result |
|---|---|---|---|---|---|---|---|
| KernelBench | 2025 | frontier LLMs | — | ❌ | 0 | output match, one shape | frontier models beat PyTorch in <20% of tasks |
| Kevin | ICLR '26 | 32B (QwQ) | ✅ | ✅ (RL) | 3 | bans PyTorch ops [S] | correctness 56→82%; **7B model hacked and failed to learn** [S] |
| CUDA-L1 | ICLR '26 | RL-trained | ✅ | — | 3 | found 32.8% of its kernels gamed the timer [S] | 3.12× mean / 1.42× median (A100) |
| AutoTriton | 2025 | 8B | ✅ | ❌ | 3 | rule-based; ~10% hacks remain [C, Dr. Kernel] | first RL Triton model |
| TritonRL | COLM '26 | 8B | ✅ | — | 3 | LLM judge, not execution [C] | SOTA among Triton models (own claim) |
| Dr. Kernel | 2026 | 8B / 14B | ✅ | ✅ (3 turns) | 3 | counts Triton launches; hacks 1.7% | Fast@1.2 L2 25.6% (47.8% with best-turn selection) |
| CUDA Agent | 2026 | large | — | ✅ | 3 | verification + profiling | large-scale agentic RL |
| AccelOpt | MLSys '26 | API LLMs | code ✅ | ✅ | 2 (memory) | — | 26× cheaper than Claude Sonnet 4 for similar gains (Trainium) |
| KOPE / EGG | 2026 | API LLMs | — | ✅ | 2 | — | training-free self-evolution |
| AlphaEvolve | 2025 (Google) | Gemini | ❌ | evolution | 2 | automatic evaluator | 23% faster Gemini kernel (~1% less training time) |
| GPU Forecasters / K-Search | 2026 | LLM as speed predictor | — | — | 2 | — | more candidates per GPU-hour |
| **Ours** | 2026 | **0.5B student (+ tiny from-scratch control)**, taught by open gpt-oss-20b | ✅ | ✅ | 1 → 3 (gated rounds) | **strict: hidden values × 2 shapes, both modes, launch count, coverage, banned-code scan, 9/9 planted cheats** | ⏳ |

*Levels: 1 = retry with feedback, 2 = improve its own method/memory, 3 = train on its own checked outputs.

---

## C. The checker vs other kernel evaluators

| Feature | KernelBench | KernelBench-Verified (2026) | Dr. Kernel KernelGym | **Ours** |
|---|---|---|---|---|
| Hidden value tests (×3, ×0.01, negative) | ❌ | ✅ 4 transforms | random inputs | ✅ 4 transforms |
| Second, different shape | ❌ | ❌ (admits shape cheats slip through) [S] | ❌ | ✅ **all value tests on both shapes** |
| Train AND eval mode | ❌ | ❌ | ✅ | ✅ |
| Kernel-really-ran check | ❌ | ❌ (LLM-judge audit after the fact) | ✅ launch count | ✅ launch count |
| Lazy-kernel check (coverage) | ❌ | ❌ | profiling reward | ✅ coverage < 30% flagged |
| Fair baseline | FP32 vs anything | TF32 baseline | eager | **strict FP32 on both sides** + torch.compile |
| Timing | mean | mean of 10 | warm-up + repeats | **median with L2 flush; 3 interleaved rounds on shared GPUs** |
| Self-test with planted cheats | ❌ | ❌ | ❌ | ✅ **9/9 caught, honest kernel accepted** |

**Stand-out:** checking all four value tests on a second shape, and testing the checker itself with planted cheats. Building that suite found a real hole in our own first design: shape cheats passed on positive-only inputs. That's a reusable result, and a good blog post.

---

## D. The self-improvement method vs prior self-training / self-correction work

| Method | What it does | Gap we target |
|---|---|---|
| STaR (2022), ReST-EM (DeepMind 2023) | train on your own correct answers, repeat | improves *answers*; doesn't separate real from fake self-correction |
| RISE (NeurIPS '24), SCoRe (DeepMind '24) | train models to correct themselves | general tasks; large models |
| Self-correction study (2026) | self-correction *habit* is trainable, *effective* correction was not [S] | **the exact gap: real vs fake fixes** |
| Dr. Kernel cold start | distills GPT-5's 5-turn trajectories into 8B/14B | no answers-vs-trajectories ablation that we know of; not tiny models |
| Reptile (2018), task arithmetic / weight steering (2025) | move weights along a direction found by training | no verification gate |
| **Ours** | improvement vector (C − B) in a **0.5B** kernel model, amplified over rounds, **gated (hard / GRU-style) on checker-verified REAL vs FAKE fixes**, with cheat rate and drift as brakes | ⏳ the novel combination, *to our knowledge* (one search; verify before claiming) |

**Principles experiment (Part 3):** written principles (Gita, Upanishads, Yoga Sutras) vs a random principle vs same-length engineering advice, with matches picked by the LLM's majority vote. Constitutional AI guides models with principles in general; a controlled test for kernel agents was not found. ⏳ Running.

---

## E. What is truly useful and new (claim only after the ⏳ results)

1. **One self-healing decision engine for crashes and slowdowns on small mixed clusters** (G1, G3, G6). Built ✅; real multi-GPU proof ⏳.
2. **Real "compensate": the agent swaps in checker-verified faster kernels instead of evicting a slow GPU.** It turns our fake ×1.25 into measured speed-ups, and connects the two halves of the project. ⏳
3. **A checker that tests itself:** a planted-cheat suite + value tests on two shapes + strict-FP32 fairness. ✅ 9/9.
4. **Tiny kernel models that improve themselves with real-vs-fake gating.** Directly attacks Kevin's finding that small models hack instead of learning, and the 2026 finding that self-correction training learns the habit, not the skill. ⏳
5. **Controlled test of principle-guided agents** with two controls. ⏳ (Even a negative result is a clean finding.)

## F. What is NOT new (don't claim)

- Distilling multi-turn improvement trajectories (Dr. Kernel did it, at 8–14B).
- A write → check → retry loop (Kevin, Dr. Kernel, many others).
- Weight-direction steering by itself (Reptile, task arithmetic).
- Backward / feedback connections (Feedback Transformer, TransformerFAM).
- RL for straggler scheduling in general.

## G. Evidence still needed before 8 Dec
| Claim | Needs | Status |
|---|---|---|
| E1 on real GPUs | multi-GPU run with faults; pre-SCOOBY vs SCOOBY | ⏳ needs 2 dedicated GPUs (not the shared HPC) |
| E2 | kernel shelf → COMPENSATE in the simulator | ⏳ half a day |
| E4 | students B, C; α sweep; gated rounds | ⏳ teacher data running on the HPC |
| E5 | Part 3 results | ⏳ running on the HPC |

# Research Summary — what others did, and what's left for us

Simple version of our research notes from 22–23 Oct 2026 (the originals are in `docs/research/`, more technical).
**Warning:** most "weak points" below come from paper abstracts and later papers, **not** from reading each full paper. Check a paper before citing its weak point.

## 1. What the top papers do
### A. When a GPU crashes
| Paper | What it does | Weak point for us |
|---|---|---|
| Gemini (SOSP 2023) | Saves progress into other machines' memory, so recovery is 13× faster | Big, identical datacenter machines; crashes only |
| Just-In-Time Checkpointing (EuroSys 2024) | Saves only when a crash happens, using healthy copies | Needs a healthy copy; crashes only |
| Oobleck (SOSP 2023) | Pre-plans backup layouts | Assumes identical GPUs |
| Bamboo (NSDI 2023) | Does extra work in idle gaps to survive lost machines | Extra cost and memory |
| ReCycle (SOSP 2024) | Sends a dead machine's work to its peers | Needs identical peers |
| Unicron (2024) | Self-healing manager that picks the cheapest fix | Big identical clusters |
| torchft (PyTorch, 2025) | Survives failures every step | Handles joining and leaving, not diagnosis or slowdowns |

### B. When a GPU gets slow
| Paper | What it does | Weak point for us |
|---|---|---|
| GREYHOUND (ATC 2025) | Detects slowdowns from step times and fixes them automatically. Also measured that **real slowdowns last from under a minute to ~10 hours**. | Built on identical GPUs |
| Minder (NSDI 2025) | Finds a bad machine by comparing it with the others | **Fails when machines are different on purpose**, like ours |
| ByteRobust (ByteDance, 2025) | Kicks suspected machines out fast | Kicking out is fine with 9,600 GPUs, not with 3 |
| Adaptra (NSDI 2026) | Adapts the schedule to slow network links | Needs special network cards |

### C. Mixed GPU types
| Paper | What it does | Weak point for us |
|---|---|---|
| Metis (ATC 2024) | Plans how to split work over mixed GPUs | Plans once, for a healthy cluster; no fault handling |
| **Sailor (SOSP 2025)** | Plans for changing, mixed, spread-out clusters; optimises speed or cost | **Our closest rival.** Plans for changes, but doesn't work out *what kind of fault* happened |
| SWARM (ICML 2023) | Training over weak, unreliable machines | Reroutes around failures, doesn't diagnose them |
| DiLoCo (DeepMind, 2023) | Machines train alone and sync rarely | Assumes identical machines |

### D. Goodput and speed
- **Pollux** (OSDI 2021): "goodput" = useful training speed, not raw speed.
- **FlashAttention-2/3:** much faster attention, but only on some NVIDIA GPUs, and **none on Apple**. So in a mixed cluster, a faster kernel speeds up only some machines, which **makes the imbalance worse**.

## 2. The 8 gaps (what nobody does)
| # | Gap in simple words |
|---|---|
| G1 | Crash handling and mixed-GPU planning are solved **separately** |
| G2 | Detectors assume machines look alike. Each machine needs its **own normal**. |
| G3 | Crashes and slowdowns are handled by **different systems**; nobody weighs "restart vs move work vs wait" in one decision |
| G4 | Recovery is tuned for time, **rarely for cost** |
| G5 | Few check that training is **still correct** after a change |
| G6 | Everything is built for **big datacenters**, not small clusters of different machines |
| G7 | Speed tricks (faster kernels) **ignore** that machines differ |
| G8 | Results are often simulator-only or use private data |

**We chose to focus on:** G3 + G4 (one brain for crashes + slowdowns, with cost) and G7 (faster kernels decided together with work-splitting).

## 3. Our ideas and how new they are (searched 23 Oct)
"Not found" means our searches didn't find it, not that it can't exist. Say "to our knowledge".

| Idea | Closest existing work | How new |
|---|---|---|
| **N1 Wait or act:** guess how long a slowdown will last, then decide | GREYHOUND, Guard, CCL-D | **Strongest**: nobody found who decides by expected remaining time |
| **N2 Fix, don't kick out:** switch the slow GPU to a faster kernel **and** re-split, live | QSync, Poplar (both fixed in advance) | Live version not found |
| N3 Smarter save timing per machine | Young/Daly formula, JIT checkpointing | Medium |
| N4 Goodput per unit of energy | Energy studies without faults | Medium |
| N5 One agent for any number of GPUs | Decima, SCALE | Small step |
| N6 GPUs giving silently wrong numbers, on mixed hardware | AEGIS (OSDI 2026) | Strong: mixed hardware legitimately gives slightly different numbers |
| N7 Loss spikes as faults | PaLM, Ling, COPUS | Known practice; fits our wait-or-act idea |
| N8 Adapt sharing to network speed | Kimad, PowerSGD | Moderate |
| **N9 A kernel-writing LLM as the agent's tool** | KernelBench, Kevin, KForge, CUDA-L1, AlphaEvolve | Writing kernels **during training, triggered by faults** not found. Needs a strict checker because of cheating risk (Sakana) |
| N10 Mac (MLX) + NVIDIA (PyTorch) training together every step | autonomous-grid, MacFleet, HetCCL | Still new (to our knowledge), but **parked** |

## 4. Mac vs PyTorch notes (23 Oct, for the parked N10)
- MLX and PyTorch store LoRA weights differently: names, flipped shapes, scaling, default layers, optimizer details.
- Their 4-bit formats differ, so the base model isn't exactly the same on both.
- MLX now has an NVIDIA backend, so "MLX everywhere" might avoid a translator. That's why we built the `mlx_test` kit. Only the Mac ever ran it.

## 5. What LLM diagnosis research says
LLMs alone are bad at finding root causes (OpenRCA: 4–21% exactly right). That's why our fast decisions use the RL agent and planner, not an LLM.

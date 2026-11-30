# Benchmark Everything — what are our real contributions?

**Added 28 Nov 2026.** Owner: **W1 Evals (Sachin + Abhishek) lead it; every workstream feeds it.** Reviewer: Claude.

## Why
We claim several new things. A claim is only a **contribution** if we can show, with numbers and ± ranges, that it beats the best existing alternative, **and** that turning it off makes things worse. This page lists every claim and how we test it.

## The rule for every claim
1. **Baseline:** the strongest existing method (not a weak one picked to make us look good).
2. **Metric:** decided **before** running.
3. **Ablation:** turn our idea off, keep everything else the same, and measure the drop.
4. **Repeats:** ≥5 runs (real) or ≥5 training seeds × 30 scenarios (simulator), with ± ranges.
5. **Fair setup:** same model, data, batch size, precision and hardware. The **GPU clock, temperature and power are recorded** in every run (or the clocks are locked).
6. **Report everything**, including claims that turn out **not** to be contributions.

## The contribution ledger
| # | Our claim | Compared against | Metric | Ablation (turn it off) | Status |
|---|---|---|---|---|---|
| C1 | **One brain for crashes + slowdowns** (G3) | Separate handling: restart-on-crash + a slowdown rule; GREYHOUND-style detection; torchft-style recovery | Goodput, time stalled | Split into two separate handlers | ⏳ simulator only so far |
| C2 | **Cost-aware decisions** (G4) | Same agent without cost | Goodput per $ | Remove cost from the score | ❌ **the score has no cost yet**: decide add it or drop the claim |
| C3 | **Each GPU judged against its own normal** (G2) | Compare-with-peers detector (Minder-style) | Detection precision, recall, delay | Use peer comparison instead | ⏳ have a detector; no proper comparison yet |
| C4 | **N1 Wait or act** (uses how long a slowdown has lasted) | Fixed rules: "act after 10 / 60 / 300 s"; act at once | Goodput as slowdown length varies | Hide "how long it's been slow" from the agent | ⏳ simulator only |
| C5 | **N2 Fix, don't kick out** (faster kernel + re-split together) | Re-split only; kick out only; QSync/Poplar-style fixed plan | Goodput | No compensate action | ❌ **compensate is fake (×1.25)**; needs real kernels from W4 |
| C6 | **RL agent vs planner** | MPC, simple rules, BC + DAgger, "planner that sees the future" | Goodput, worst case, decision time | — (it's a comparison) | ⚠️ RL wins hard/chaos in sim v2; **loses to MPC in calibrated chaos**; rule won in the demo |
| C7 | **Research-grade simulator, proven on real runs** | Simulators in Sailor, Metis, NeurIPS '22 (often unvalidated) | Checks L1–L4 | v2 (guessed numbers) vs v3 | ⏳ planned (first goal) |
| C8 | **Open dataset of real fault recordings on mixed GPUs** | Mostly private datasets (G8) | Size, coverage, documentation | — | ⏳ comes from the simulator v3 recordings |
| C9 | **Kernel agent triggered by faults / mixed hardware** (N9) | torch.compile, Liger, FlashAttention, KernelBench results, CUDA-L1 | Speed-up, correctness, MFU | No kernel agent; one try only (no retries) | ⏳ quick test not run |
| C10 | **Self-improvement for the kernel agent** (RSI) | The same agent without self-improvement | Kernel speed-up over rounds, on kernels it never saw | Freeze after round 0 | ⏳ reading stage |
| C11 | **Parallelism benchmark on mixed / small hardware** | Published numbers for DDP/FSDP/etc. | tokens/s, MFU, memory, sharing time, $ | — | ⏳ W2 |
| C12 | **Narrator voice (rumik-oss-1)** | Base rumik-oss-1 | Word error rate, pace, same-voice score, blind listening test | Base model | ⏳ W3 |
| C13 | **Live attack demo** | Agent off | Training speed during the attack | Agent off | ⚠️ one run on the Mac (78% vs 54%); needs repeats + NVIDIA |
| — | Mac (MLX) + NVIDIA (PyTorch) in one run (N10) | — | — | — | 🅿️ parked, not a claim |

## What counts as "significant"
- The difference is bigger than the ± range (95% confidence interval doesn't cross 0).
- It holds on **real hardware**, not only in the simulator, for anything the paper calls real.
- It survives the sensitivity check for guessed numbers.

## Order
1. As soon as the first GPU session gives recordings: C7, C8 (simulator checks + dataset).
2. Then C1, C3, C4, C6 on simulator v3 + real runs.
3. C11 as W2 scripts finish; C9, C10 as W4 progresses; C12 after W3.
4. C2 and C5 only after their "fake" parts are fixed.

## Paper: where this could go (honest, updated 28 Nov)
| Venue type | Examples | What they judge most | Chance for us |
|---|---|---|---|
| Top systems | OSDI, SOSP, NSDI, EuroSys | Scale + real deployment | Low (we have 2–3 GPUs) |
| Top ML | ICML, NeurIPS main track | A new ML method, theory or big experiments | Low–medium |
| **Top general AI** | **AAAI**, IJCAI | A clear AI method for a real problem, careful experiments | **Medium: realistic stretch** |
| AAAI applied track | **IAAI** (runs with AAAI) | AI really used on a real problem | **Medium–good**, fits the live demo |
| Workshops / datasets | NeurIPS / ICML workshops, EuroMLSys, NeurIPS Datasets & Benchmarks | Tools, data, early results | Good |

**Why AAAI fits:** our core is an RL agent making decisions under uncertainty (wait or act, kick out or keep), and AAAI judges the method and experiments more than GPU count.
**What AAAI needs from us:**
1. simulator v3 proven on real runs (check L4);
2. RL clearly beating MPC and the rules on real hardware, with ± ranges (not true everywhere today);
3. ablations showing N1 wait-or-act matters;
4. an honest comparison with Sailor, GREYHOUND, torchft.

Acceptance is roughly 1 in 4–5 (from memory). **Check rankings (CORE portal), rules and deadlines on the venue sites.** Not looked up yet.

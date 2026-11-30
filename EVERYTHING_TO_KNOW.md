# Everything to Know — every decision, number, gap and mistake

Last updated 28 Nov 2026. Made by scanning Claude's notes, all docs, the code, git, all result files, the report, and the chats from 22 Oct to 28 Nov.

**Labels:** ✅ checked · ⚠️ a guess, or not measured · ❓ nobody knows yet · 🔁 a correction of something said earlier

---

## 1. People and time
| Fact | |
|---|---|
| Started 22 Oct 2026 in an empty folder | ✅ |
| First team: Rajvansh + 2 teammates. "Abhishek Sah" made the first code commits (24 Oct). | ✅ git |
| 25 Oct: the teammates left. Until 28 Nov, Claude wrote the code and explained it. | ✅ |
| **28 Nov: new team. Rajvansh (lead), Sachin, Abhishek. Claude = reviewer only.** (Not recorded whether this Abhishek is the same Abhishek Sah.) | ✅ / ❓ |
| The "one week" deadline (said 23 Oct) was for the **midterm review (~30 Oct)** | ✅ |
| **Final deadline** | ❓ never given |
| Did the midterm review happen? What feedback? | ❓ not recorded |
| GPU budget | ❓ |

## 2. Who does what (28 Nov)
| Work | Owner |
|---|---|
| W1 Evals | Sachin + Abhishek |
| W2 Parallelism | Everyone (Rajvansh, Sachin, Abhishek); individual parts not picked yet |
| W3 Post-training rumik-oss-1 (narrator) | Rajvansh |
| W4 Kernel agent + self-improvement | Rajvansh (help welcome) |
| 🎯 First goal: simulator v3 + retrain the RL agent | **❓ no owner yet** |
| Review of every PR | Claude (rules: `REVIEW_POLICY.md`) |

## 3. Hardware
| Machine | Facts | |
|---|---|---|
| Rajvansh's Mac | M2, 8 GB shared memory, no NVIDIA. MLX 0.32.4; PyTorch 2.14.1 with the Apple GPU (MPS) working | ✅ |
| Friend's laptop | Windows, Intel graphics only (**no NVIDIA**), i3 CPU, Python 3.12. RAM unknown. | ✅ |
| "2 NVIDIA laptops" | **The original plan, and wrong.** The report, slides, simulator and demo names (`win-gpu-0/1`) still assume them. | 🔁 |
| Rented GPUs | Rajvansh is renting **2 GPUs** (3090s mentioned). Not rented yet. | ❓ |
| H100 | Rajvansh has access. How many, what kind of access, shared or not: not answered. | ❓ |
| Port 8765 on the Mac | Used by another program; demo tests use 8791 | ✅ |

## 4. Every decision, in order
| Date | Decision | By | Still true? |
|---|---|---|---|
| 22 Oct | Core: an agent that finds and fixes GPU **crashes** and **slowdowns** in mixed-GPU training; goal = useful training per hour and per $ | Rajvansh | ✅ |
| 22 Oct | Two-layer brain: fast algorithm first, then a small **local** LLM for hard cases. No paid API. | Rajvansh | ❌ **the LLM layer was never built** and quietly dropped when RL was chosen. Never formally decided. |
| 22 Oct | No ant colony optimisation | Rajvansh | ✅ |
| 22 Oct | Base designs on top papers and their weak points | Rajvansh | ✅ |
| 22 Oct | Main claims: **G3+G4** (one brain for crashes + slowdowns, goodput per $) and **G7** (faster kernels decided together with work-splitting) | Rajvansh | ⚠️ partly. The RL score ignores $; kernels are a fake ×1.25. |
| 22 Oct | RL agent first, MPC planner as backup and main comparison | Rajvansh | ✅ |
| 22 Oct | Protect **fine-tuning** of a ~3B model | Rajvansh | ⚠️ 3B doesn't fit the Mac; the working size became 1.5B; the demo uses a tiny 0.83M model |
| 23 Oct | Ideas N1 (wait or act), N2 (fix, don't kick out), N9 (kernel-writing LLM, later) | Rajvansh | ✅ N1 is in the agent. N2 is only a fake ×1.25. N9 is now W4. |
| 23 Oct | "Jev-style" decision model: copy the planner that sees the future, and hand over to MPC when under 70% sure | Claude suggested; never explicitly answered | ✅ built (BC + DAgger). Never compared with the real Jev product. |
| 23 Oct | Fully automatic; humans only set goals and budget | Rajvansh | ✅ |
| 23 Oct | All 3 machines must train (N10: MLX on Mac + PyTorch on NVIDIA) | Rajvansh | 🔁 **parked** on Claude's suggestion (26 Nov). Rajvansh didn't object, but never said yes. |
| 23 Oct | Test "MLX everywhere" first (`mlx_test` kit) | Claude, agreed | ✅ built; only the Mac ever ran it |
| 25–28 Oct | Claude fixes the simulator, builds RL, calibration, live demo | Claude | ✅ |
| 1 Nov | New direction: a model too big for one machine; benchmark **all** splitting methods for training **and** inference; a library that sets up new laptops automatically; Wi-Fi test 1 Nov, LAN test 2 Nov | Rajvansh | ❓ **no Wi-Fi/LAN results exist anywhere.** Probably never run. |
| 26 Nov | Main parallelism focus: **FSDP + HSDP**; benchmark the rest too | Rajvansh | ✅ |
| 26 Nov | Two agents: **RL agent → goodput**, **kernel agent → MFU** | Rajvansh | ✅ |
| 26 Nov | "Mixture of models → small 500M kernel model" / "threads" idea | Rajvansh | 💭 saved in `cool idea.md`. **Side study, main project or park? Never chosen.** ❓ |
| 28 Nov | Voice problem: **narrator** (pacing, pauses, character voices) | Rajvansh | ✅ |
| 28 Nov | Voice model: **rumik-oss-1** (instead of Orpheus-3B) | Rajvansh | ✅ |
| 28 Nov | GPU overload attack button for the demo | Rajvansh | ✅ built, Mac only |
| 28 Nov | **First goal: retrain the RL agent on real hardware** | Rajvansh | ✅ |
| 28 Nov | **Research grade, no gimmick numbers** → simulator v3 | Rajvansh | ✅ plan written |
| 28 Nov | **Claude = reviewer only**; reject reward hacking and gimmicks | Rajvansh | ✅ `REVIEW_POLICY.md` |
| 28 Nov | **Don't use self-supervised training** for the simulator / RL agent (reasons in §9) | Claude explained; Rajvansh asked | ⏳ waiting for Rajvansh to agree |
| 28 Nov | Kernel agent gets **self-improvement (RSI)** | Rajvansh | ✅ reading list in `RSI_READING.md` |
| 28 Nov | Team: evals → Sachin + Abhishek; parallelism → everyone; post-training → Rajvansh; kernel agent → Rajvansh | Rajvansh | ✅ |
| 28 Nov | **System name: SCOOBY**: Self-Correcting Orchestrator Optimizing Batch Yield (only the name and acronym are used, never the cartoon's images or logo) | Rajvansh | ✅ |
| 28 Nov | **Benchmark everything** to find our real contributions (ledger C1–C13 with ablations) | Rajvansh | ✅ `BENCHMARK_PLAN.md` (Sachin + Abhishek lead) |
| 28 Nov | Paper: **not top-systems (OSDI/SOSP) or ICML main-track strength at our scale**. **AAAI (or its applied track IAAI) is a realistic stretch** if simulator v3 is proven and RL beats MPC on real hardware. Safe: arXiv + a workshop. Also possible: NeurIPS Datasets & Benchmarks (proven simulator + fault dataset). (🔁 Claude first said "not A*" too broadly.) | Claude's view | ⏳ Rajvansh to decide |

**Parked** (never cancelled, never scheduled): our own new parallelism method; loading model parts from SSD (MoE caching); GPUs giving silently wrong numbers (N6); loss spikes (N7); adapting to network speed (N8); smarter save timing (N3); goodput per joule (N4); one agent for any number of GPUs (N5); a laptop-fault dataset; a plug-and-play library; splitting inference across machines.

## 5. What exists in code (checked 28 Nov)
| Thing | State |
|---|---|
| Simulator, agent brain, RL, scenarios, stress tests, calibration (`final_year_project/`) | ✅ |
| GitHub branches `main`, `fix/simulator-and-agent`, `feat/realistic-sim-rl`, `feat/live-demo` | ✅ all pushed |
| 🔁 Earlier Claude said "2 commits on feat/realistic-sim-rl aren't pushed". **Wrong**: git shows them pushed. | 🔁 |
| `feat/gpu-attack` (the attack demo) | ⚠️ **not committed at all**; must go in as a PR |
| `mlx_test`: `ddp_toy.py` + all Mac results | ⚠️ not committed or pushed |
| Kernel speed test (`spikes/kernel_test/`) | ⚠️ written, **never run** |
| Tests | ✅ 194 pass (28 Nov) |
| Size | ✅ ~9,800 lines of Python |
| The first design planned a tidy `gfa/` folder layout | 🔁 never built that way; the code stayed in the teammates' flat files |
| Scripts for the 2-GPU rental (recorder, measurement scripts, setup) | ❌ **don't exist yet** |
| Everything assumes **3 machines** (agent inputs, 11 actions, demo names) | ⚠️ with 2 GPUs: run 2 GPU nodes + 1 CPU node, or change the code |

## 6. Every result, with the small print
### 6a. Simulator v2, before real numbers (the numbers in the report and slides) ✅
% of the "planner that sees the future", 30 test scenarios per level, 3 RL training runs.

| Level | RL | Best simple rule | Difference (± range) |
|---|---|---|---|
| easy | 97.1 | 97.9 | −0.8 (RL slightly **worse**) |
| realistic | 94.7 | 95.3 | −0.5 (tie) |
| hard | 96.1 | 92.9 | **+3.3** (+1.5 to +5.3) |
| chaos | 95.5 | 83.3 | **+12.2** (+8.6 to +16.2) |

0.17 ms per decision. The older one-lucky-seed version is kept in `report_v1_3seeds.txt`.

### 6b. Simulator v2 with the Mac numbers ✅
| Level | Retrained RL | Best other | Difference |
|---|---|---|---|
| easy | **53.7** | 98.6 (act at once) | **−44.9** (RL won't kick out a slow machine) |
| realistic | 98.0 | 94.7 (MPC) | +3.3 |
| hard | 96.8 | 90.4 (MPC) | +6.4 |
| chaos | 107.0 | **111.9 (MPC)** | **−4.9** (**MPC beats RL**) |

- 🔁 Earlier Claude wrote "simple rules collapse to ~20%". That was the **worst single game**. The **averages** are ~75% (realistic), ~55% (hard), ~40% (chaos).
- MPC and RL score **over 100%** in chaos. So the "Oracle" **isn't the best possible**. It's a strong planner that sees the future.
- The old RL model dropped to **60.5 / 47.5 / 19.9%** here. A model trained in one simulator fails in a slightly different one, which is why real-hardware retraining matters.
- ⚠️ In these numbers, **NVIDIA speed (2.92× the Mac) and Wi-Fi (5 MB/s) are guesses**. Measured: only the Mac speed (108.9 tokens/s) and the gradient size (20.1 MB).

### 6c. Mac measurements (MLX, LoRA on 4-bit models) ✅
0.5B: 873.6 tokens/s, 1.3 GB · **1.5B: 108.9 tokens/s, 2.3 GB (working size)** · 3B: 4.2 tokens/s, 3.3 GB, swaps to disk.

### 6d. Live demo (28 Oct; one Mac; faults pretend, processes real) ✅
- 5 minutes, hard faults: RL 296 steps, **rule 326**, no agent 24. **The rule beat RL.**
- ⚠️ It uses the **old model** (`v2_seed1.zip`), not the one trained with the Mac numbers.
- ⚠️ Pretend: speeds, slowdowns, slow links, "lighter mode", network delay (0.05 s per step, guessed; real Wi-Fi would be ~4 s).
- Real: separate processes, averaging over gloo, real process kills, recovery, identical weights checked.

### 6e. GPU overload attack (28 Nov; Mac GPU node + 2 CPU nodes, real speeds) ✅
- Training speed during the attack: **RL 78% vs no agent 54%**. The attacked GPU's share of work: 15% → 7%.
- ⚠️ **One run each**, no ± range.
- ⚠️ The agent re-split the work ~5 times a second **even with no attack** (real wobble is bigger than the simulator's). It never kicked a node out.
- ⚠️ No crash at level 3 on the Mac (memory cap 50%).

## 7. Claims vs reality (be careful in the report)
| Claim | Reality |
|---|---|
| "Optimises goodput **per $**" | The simulator tracks cost (Mac $0/h, NVIDIA $0.50/h, both **guessed**), but **the RL score only counts goodput** |
| "Compensate: faster kernel / precision" | **Fake**: a fixed ×1.25 |
| "A three-laptop cluster with 2 NVIDIA laptops" | Those laptops don't exist. Nothing has run on NVIDIA. |
| "The agent heals real clusters" | Only a pretend cluster, plus one real attack test on the Mac |
| "Mac + NVIDIA training: designed, next" | Parked; no code |
| "RL beats rules" | True in simulator v2 on hard/chaos. With Mac numbers: MPC beats RL in chaos, and RL fails on easy. In the live demo the rule did more steps. |
| Paper weak points marked [I] in the gap map | Our **guesses from abstracts**, not checked in the papers themselves |
| Papers cited from memory in chat (marked 📝 in `RSI_READING.md`, and others) | **Check each before citing** |
| rumik-oss-1 facts | From the Hugging Face page + blogs; **licence and fine-tuning method not checked** |
| Rental prices ($1.2–1.6/h for 4×3090) | Claude's **estimate**, not looked up |

## 8. How the RL agent is trained (simple)
- It learns like playing a video game thousands of times. The game = the simulator; 1,000 ticks per game; random crashes and slowdowns.
- Each tick it sees **33 numbers** and presses **1 of 11 buttons** (wait, rebalance, compensate / evict / readmit a machine).
- **Score per tick** = useful training done − what a healthy cluster would have done. 0 = perfect.
- **PPO** = after each batch of games, make the button presses that turned out better than expected a bit more likely (at most ~20% change per update).
- 1 million ticks per training run (~160 s on the Mac's CPU), 3 runs, keep the best on separate check games.
- **It is not brute force:** it tries a tiny sample and learns a rule that works in new situations. The MPC planner is the one that "tries every option in its head" at each step.
- Frozen when used in the demo; it doesn't keep learning.

## 9. Why not self-supervised training (for the simulator / RL agent)
**Self-supervised** = learn from raw data with no labels, by predicting part of the data from the rest (like an LLM predicting the next word). Here it would mean: train a neural network on GPU recordings to predict "what happens next", and use that network as the simulator.

Why we **don't** use it as the main simulator:
1. **Too little data.** It needs a lot of recordings. We'll have hours, not months.
2. **The agent would cheat it.** RL is very good at finding mistakes in a learned simulator, and scores high there while failing on real GPUs. That's reward hacking through the back door.
3. **No sources.** A neural network's numbers can't be traced to "measured here" or "this paper", which breaks our research-grade rule.
4. **Rare events are exactly what matters.** Crashes and out-of-memory errors are rare in recordings, so a learned model is weakest exactly where the agent must be strongest.

Where it **can** help (later, as an extra experiment): a detector that predicts the next step time and raises an alarm when reality is very different ("surprise"). Also, the kernel agent's CUDA-L1-style training uses a self-supervised stage on its own checked kernels, which is fine there because a real checker grades every kernel.

If "self-supervised" meant "let the agent learn on the real GPUs by itself": far too slow, costly and risky. It would need months of GPU time, and it would crash real training while learning.

## 10. Open questions (only Rajvansh can answer)
1. Final deadline?
2. Owner for the first goal (simulator v3 + RL retrain)?
3. GPU budget, which 2 GPUs, for how long?
4. H100: how many, what access, time limits, shared?
5. Kernel agent LLM: open model or paid API?
6. "Look inside the models" idea: side study, main project, or park?
7. Mac + NVIDIA in one run (N10): confirm parked?
8. Small-LLM decision layer (22 Oct): confirm dropped?
9. Did the 1–2 Nov Wi-Fi/LAN tests run? Where are the results?
10. With 2 GPUs: 2 GPU nodes + 1 CPU node OK?
11. Who splits the W2 parts (P1–P4)?
12. Agree with "no self-supervised simulator" (§9)?
13. Paper target: AAAI / IAAI stretch, a workshop, or Datasets & Benchmarks?

## 11. Where everything is
| What | Where |
|---|---|
| Plans | `TEAM_PLAN.md`, `TODO.md`, `TIMELINE.md`, `KNOWLEDGE_GRAPH.md`, `BENCHMARK_PLAN.md` |
| Rules for code | `REVIEW_POLICY.md` |
| Simulator v3 plan | `docs/superpowers/specs/2026-11-28-simulator-v3-research-grade.md` |
| Research, simple version | `RESEARCH_SUMMARY.md` (originals in `docs/research/`) |
| Self-improvement reading | `RSI_READING.md` |
| Ideas and chat | `cool idea.md`, `history_imp.md` |
| Module pages | `project_scope/` |
| Code | `final_year_project/` (GitHub `final_year_project`), `spikes/mlx_feasibility/` (GitHub `mlx_test`), `spikes/kernel_test/` |
| Results | `final_year_project/results/`, `spikes/mlx_feasibility/results/` |
| Midterm | `report/`, `presentation/` |
| Shareable bundle | `Project_Scope.zip` |

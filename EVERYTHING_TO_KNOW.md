# Everything to know

**Last updated: 2 Dec 2026, 8 pm.** The single source of truth. If another file disagrees, this one wins. When something changes, this file gets updated.

**Marks:** ✅ checked · ⚠️ guess or not measured · ❓ unknown · 🔁 corrected

---

## 1. The project in one paragraph
**SCOOBY** (Self-Correcting Orchestrator Optimizing Batch Yield) is a "mother system": an RL agent that keeps AI training alive on a few mixed GPUs when one **crashes** or **slows down**. It chooses between two modes:
- **goodput-maxxing:** rebalance, wait, evict or readmit machines
- **MFU-maxxing:** deploy our own **kernel agent**, a small model that writes faster GPU code, has every kernel checked by a strict checker, and keeps improving itself (RSI) from its own verified work.

The final deliverables are a **live demo** and **benchmark results** using the official KernelBench rules.

## 2. People and dates
- Started **22 Oct 2026**. **Final PPT round: 8 Dec 2026.** ✅
- Team: Rajvansh (lead), Sachin, Abhishek. **Since 2 Dec, Claude does all remaining work, including evals**, because the teammates are not contributing. 🔁 (From 28 Nov to 2 Dec, Claude was reviewer only.)
- Claude is **not** a contributor on GitHub; no Claude lines in commits.

## 3. Hardware
- **Rajvansh's Mac:** M2, 8 GB, no NVIDIA. ✅
- **College HPC:** one **H100 NVL (96 GB)**, **shared with other users**. Our limit is about 50 GB of GPU memory. All our work lives in `~/gpu_research`. ✅
- **Colab Pro** (100 units), used for the first checker tests on a T4. ✅
- **2 dedicated GPUs:** needed for the multi-GPU work and the GPU-attack demo, **planned for tonight (2 Dec)**. ❓ which GPUs
- The friend's laptop has Intel graphics only (no NVIDIA). 🔁 The original plan wrongly assumed 2 NVIDIA laptops.

## 4. What is built
**SCOOBY side** (older work, Oct–Nov) ✅
- Simulator (4 difficulty levels), detector, MPC planner, an "Oracle" planner that sees the future, RL agent (PPO): 33 inputs, 11 actions, 0.17 ms per decision.
- Calibration with real Mac numbers.
- Live demo: real processes, pretend faults, web page.
- GPU overload attack: an "Overload GPU" button (Mac tested).
- 194 tests pass. Code: branch `feat/gpu-attack`.

**Kernel agent side** (30 Nov – 2 Dec) ✅
- **Checker:** tests hidden values on 2 input sizes, in train and eval mode; checks the kernel really ran; flags lazy kernels; strict FP32; scans for banned tricks. **Catches 9/9 planted cheats** on T4 and H100.
- **Agent loop:** write → check → feedback → retry, with every try logged.
- **Experiments:** principles test, distillation (students A/B/C), HPC run script.
- **Official KernelBench protocol**, fixed before any results.
- Code: branch `feat/kernel-agent`.

## 5. Running now (2 Dec, evening)
- **Teacher = GLM 5.3 Flash** (via Sarvam AI). It won the teacher test: **8/8** correct vs DeepSeek V4.1 Flash 5/8 vs gpt-oss-20b 2/8, at ₹0.04 per call. ✅
- On the HPC:
  - the principles test **rerun with GLM 5.3 Flash** (3 seeds, ≤ ₹40)
  - training **student B** (Qwen2.5-Coder-0.5B) and **student A** (tiny, from scratch)
- **Money:** ₹52 spent of ₹800 (Sarvam credits). A hard limit is built into the code. ✅
- 🔁 The overnight student training failed: B ran out of GPU memory on the shared GPU, and A had a config bug. Both fixed and restarted.

## 6. Results so far, with the small print
**Simulator v2, RL vs the best simple rule** (30 test runs per level, 3 training seeds) ✅
- easy −0.8, realistic −0.5 (tie), hard **+3.3**, chaos **+12.2** points.

**With real Mac numbers** ✅
- RL failed "easy" (53.7%: it won't evict a slow machine).
- **MPC beat RL in chaos** (111.9 vs 107).
- Scores over 100% mean the "Oracle" is not a true ceiling.
- ⚠️ NVIDIA speed and Wi-Fi speed in these runs are **guesses**.

**Mac measurements** ✅
- The 1.5B model trains at 108.9 tokens/s using 2.3 GB.
- The 3B model swaps to disk.

**Live demo** (one Mac) ✅
- In 5 minutes, the **simple rule beat RL** (326 vs 296 steps). The demo used an older model.

**GPU attack** (Mac) ✅
- Training kept 78% of its speed with RL vs 54% without. ⚠️ One run each.

**Checker** ✅
- 9/9 planted cheats caught.
- Its own bugs were found and fixed along the way:
  - a shape cheat slipped through when the second size only had positive inputs
  - a code comment was falsely flagged as cheating

**Teacher data** ✅
- GLM: 135/237 tries correct, 62 of 79 training tasks solved.
- gpt-oss-20b: 74/474 correct, 33 of 79.
- Pooled: **150 examples covering 64 tasks**.

**Principles test with gpt-oss-20b** ✅
- Solved: plain 17/40, matched principle 18/40, random 16/40, engineering advice 17/40. **No visible effect.**
- The noise is about as big as the differences: identical first tries ranged from 4/40 to 10/40.
- A weak model fails on basic coding slips, so this is a weak test. Rerunning with GLM.

**Pilot runs** ✅
- The teacher's code mostly crashed on Triton API slips. Adding version-checked "Triton notes" to the prompt (the same for every version of the agent) took a 4-task test from 1/8 to 2/8 correct.

## 7. Claims vs reality (careful in the PPT)
- **"Compensate with faster kernels"** is today a **made-up ×1.25** in the simulator. It becomes real when the kernel agent's verified kernels plug in. ⏳
- **"Optimises goodput per $"**: cost is tracked, but **not in the RL reward**.
- **"Heals real clusters"**: so far only the simulator plus a Mac test. Real multi-GPU validation is ⏳ (tonight).
- **Novelty claims** must say **"to our knowledge"**. Several were checked with only one search.
- Paper facts are labelled: read in full / abstract / search snippet / memory. See `docs/research/2026-12-02-where-we-stand-out.md` (branch `feat/kernel-agent`).

## 8. Decisions (newest first)
- **2 Dec:**
  - Headline benchmark = **official KernelBench** (level 1, all 100 problems, original sizes, Triton backend); our checker is an extra filter.
  - **Every idea is an experiment arm** (`docs/plan/EXPERIMENT_REGISTRY.md`).
  - The deployed kernel agent keeps improving from its own verified work (online RSI), with version history and rollback.
  - Claude does all remaining work.
  - Work on the HPC lives in `~/gpu_research`, never `/tmp`.
- **30 Nov:**
  - Kernel agent written in **Triton** (fast to check, works on NVIDIA and AMD).
  - Simulator v3 waits for GPU access.
  - Focus on the RSI research.
- **28 Nov:**
  - Research-grade only (`REVIEW_POLICY.md`).
  - Name SCOOBY.
  - Voice model = rumik-oss-1, as a narrator.
- **26 Nov:** two agents: RL agent (goodput) + kernel agent (MFU); main parallelism focus FSDP/HSDP.
- **22–23 Oct:** one decision engine for crashes + slowdowns; RL first, MPC as backup; fully automatic.
- **Parked:** Mac + NVIDIA training in one job, a small-LLM decision layer, energy (goodput per joule), silent data corruption, loss spikes.

## 9. Still to do before 8 Dec
1. Kernel agent: teacher data → students A/B/C → all gate types → official KernelBench scores.
2. Connect it: SCOOBY's MFU mode deploys the kernel agent; verified kernels replace the ×1.25.
3. **Tonight, on 2 GPUs:** multi-GPU simulator scripts, distributed training of **rumik-oss-1** on the narration task, and the demo video (before/after SCOOBY + GPU attack).
4. PPT, report, blog posts.

## 10. Open questions
- ❓ Which 2 GPUs tonight (rented or Kaggle)?
- ❓ rumik-oss-1 licence and fine-tuning method: not checked yet.
- ❓ Paper target (AAAI/IAAI stretch, a workshop, or arXiv).

## 11. Where things are
| What | Where |
|---|---|
| Start here | `README.md`, this file, `project_scope/vision/V0_big_picture.md` |
| Kernel agent + experiments | branch `feat/kernel-agent`: `kernel_agent/`, `docs/plan/EXPERIMENT_REGISTRY.md` |
| How we benchmark | `docs/research/2026-12-02-kernelbench-protocol.md` (`feat/kernel-agent`) |
| SCOOBY code | branch `feat/gpu-attack` |
| Rules | `REVIEW_POLICY.md` |
| Research | `RESEARCH_SUMMARY.md`, `RSI_READING.md`, `docs/research/` |
| Chat history | `history/` (saved automatically) |

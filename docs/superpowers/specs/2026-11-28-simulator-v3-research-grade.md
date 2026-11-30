# Simulator v3 — How We Build It Properly

**Date:** 28 Nov 2026 · **Status:** plan, not built yet
**Replaces:** the current simulator (`simulator.py` + `calibration.py`)

---

## 1. What a simulator is, and how ours works

A **simulator** is a pretend cluster inside the computer. It's a program that answers one question again and again:

> "If the cluster is in this state and the agent does this action, what happens next?"

Ours works in **ticks**. One tick = one training step. Each tick:

1. **Every GPU has a speed.** For example: GPU A does 10 sequences per second, GPU B does 9.
2. **The work is split.** The agent decides how many sequences each GPU gets.
3. **Each GPU's time is worked out:** its share of work ÷ its speed, plus a bit of random wobble (noise), because real GPUs never take exactly the same time.
4. **Sharing time is added:** after computing, all GPUs average their results over the network. That takes time too.
5. **The step takes as long as the slowest GPU + the sharing time.** Everyone waits for the slowest one.
6. **Faults happen from a schedule:** "at tick 300, GPU B slows to 40% for 200 ticks", "at tick 500, GPU A crashes".
7. **The agent looks and acts:** wait, move work around, kick a GPU out, bring it back...
8. **Actions cost time:** kicking a GPU out takes a few seconds, while the others re-form the group.
9. **Scoring:** we count how much useful training got done.

That's the whole idea. It runs thousands of times faster than real GPUs, so the agent can practise millions of ticks.

**The big catch:** the simulator is only as good as its numbers. If the speeds, noise, fault effects and action costs are made up, the agent learns a made-up world. That's exactly what happened: on the Mac, real noise was bigger than the simulator's, and the agent re-split the work 5 times a second.

## 2. What's wrong with the current simulator (why v3)

| Problem | Why it matters |
|---|---|
| NVIDIA speed and Wi-Fi speed are **guesses** | The most important numbers aren't real |
| "Compensate" is a **fixed ×1.25** | No real faster kernel exists. It's a placeholder. |
| The "Oracle" gets **beaten** by the MPC planner | So it isn't really "the best possible". Calling it that is wrong. |
| Noise is **calmer** than real hardware | The agent over-reacts on real machines |
| Action costs are **guessed** | The agent doesn't know the real price of acting |
| The score ignores **money**, but we claim "goodput per $" | The claim doesn't match the code |

## 3. Rule: every number must have a source

Every number in the new settings file (`calibration_v3.json`) says where it came from:
- **measured**: which file, which script, which code version;
- **published**: which paper, which table;
- **assumed**: why we guessed it.

It also says **how many samples** it came from and **how sure we are** (a ± range).

**Main results may only use measured or published numbers.** A guessed number is only allowed if we show the conclusion stays the same when the guess changes (see §7).

## 4. Each part of the simulator comes from real measurements

| Part | What it says (simple) | How we get it |
|---|---|---|
| **Compute** | How long a GPU takes for N sequences (including the slow-down when work doesn't fit in memory at once) | Run each GPU type with different amounts of work; fit a line |
| **Network** | Sharing time = a fixed delay + size ÷ speed | Test sharing with sizes from tiny (1 KB) to huge (1 GB) |
| **Noise** | The real wobble in step times, **including bursts** (one slow step often means a few more) | Record long healthy runs; replay the real wobble patterns. No made-up bell curves. |
| **Slowdowns** | How much a slowdown hurts (measured with our attack levels 1–3); how long slowdowns last (from the GREYHOUND paper) | Attack runs + paper |
| **Crashes** | How often they happen (Llama 3 report); how long until we notice (measured) | Paper + kill tests |
| **Memory** | How much memory a GPU needs for N sequences; when it runs out | Memory tests + attack level 3 |
| **Action costs** | How long evict / readmit / rebalance / restart / save really take: a spread of values, not one number | Trigger each action at least 30 times |
| **Compensate** | **Removed**, until the kernel agent (W4) makes a real faster kernel. Then we use its measured speed-up. | Kernel tests |
| **Money** | The real rental price per GPU-hour (with date and provider) | The rental bill |

## 5. Two ways to run it
1. **Replay:** play back exactly what happened in a real recorded run. Very accurate, but only covers what we recorded.
2. **Generate:** create new situations from the measured numbers. Used for training.

Training uses **generate**. Checking always includes **replay**.

## 6. How we prove the simulator is right

We split the real recordings **before** fitting anything:
- **Fit set**: used to set the numbers.
- **Held-out set**: never used for setting numbers. Only for checking.

Four checks. The pass marks are fixed **now**, before we see any results:

| Check | Question | Pass mark |
|---|---|---|
| L1 | Does it predict each step's time? | Typical error ≤ 10%, and 9 out of 10 steps within 25% |
| L2 | Replay a real run with the same faults and actions: does it end with the same amount of training? | Within ±10% |
| L3 | Does its wobble look like real wobble? | A standard statistics test (KS test) can't tell them apart |
| **L4** | **Does it rank policies the same way real hardware does?** (no agent, simple rule, MPC, RL) | Same order (rank correlation ≥ 0.8), and each policy's score inside the real result's ± range |

**L4 matters most.** We use the simulator to pick and train a policy. If it ranks policies in the wrong order, it's useless to us, even if the step times look right.

If a check fails: we report it, fix that part using the fit set only, and check again. **We never adjust anything using the held-out set.**

## 7. Testing our guesses
For every guessed number, and the 3 numbers that matter most: try a range of values, re-run the main comparison, and plot it. We only claim a result if it holds across that range. Otherwise we say exactly where it holds.

## 8. Honest training rules
- **Shake the numbers** during training: each number is picked from its measured ± range, so the agent can't depend on one exact value. This is called domain randomisation.
- **The score comes from what really happened in the simulator**, not from noisy readings. No bonus points for actions themselves.
- **Money:** either the score includes cost, or we stop claiming "goodput per $". We decide before training.
- **Rename the Oracle** to "planner that sees the future". It's a strong opponent, not the best possible.
- **Separate seeds** for training, choosing the model, and final testing. Report: average ± range over at least 5 training runs × 30 test scenarios.
- **Hunt for cheats:** check whether the agent scores in a way that wouldn't work on real hardware (like the old "stall-tick" trick we found).

## 9. Can anyone repeat it?
- Every result file records the code version, settings version, seeds, hardware and date.
- Raw recordings are never edited by hand. Processing is always a script.
- One command rebuilds every table and plot from the raw recordings.

## 10. What we must record on the real GPUs
1. Compute tests: different amounts of work, per GPU type.
2. Network tests: different sizes, gloo and NCCL.
3. Long healthy runs for noise: at least 30 minutes per GPU type.
4. Attack runs: levels 1–3, at least 10 each, plus the out-of-memory point.
5. Action runs: each action at least 30 times, timing it.
6. Kill tests: how long until a crash is noticed, at least 30 times.
7. **A held-out batch** of the above on a different day, plus real policy runs for check L4.

## 11. Why real GPUs wobble, and why theory ≠ practice (background)
- **Wobble, even with no faults:** GPUs change their own clock speed with heat and power; other programs and Python's memory cleanup steal time; the CPU is sometimes late starting GPU jobs; memory sometimes has to be found or tidied; network traffic competes; some batches load slower. We saw 88–102% of normal on the Mac with **no attack**.
- **Theory is too optimistic:**
  1. GPUs are rarely fully busy (moving memory is slow, small batches don't fill them, every job has a start-up cost), so real MFU is usually 30–60%.
  2. Computing and sharing don't overlap perfectly.
  3. **Every step waits for the slowest GPU**, so wobble makes the average step slower than the average GPU (2 GPUs at 1.0 s ± 5% → about 1.03 s per step), and more GPUs make it worse.
  4. Twice the work isn't always twice the time.
- **Clock speed:** the GPU's heartbeat (~1.4–1.7 GHz on an RTX 3090, ~2 GHz on an H100; from memory, check). Time for a job = cycles needed ÷ cycles per second. GPUs change their own clock many times a second, based on **temperature** (hot → slower), **power cap** (~350 W on a 3090) and chip quality. Maths-heavy jobs slow almost exactly with the clock; memory-heavy jobs barely notice, because memory has its own clock.
- Full simple explanation with examples: `GPU_CLOCKS_EXPLAINED.md`. The simulator must include a **measured warm-up effect** (a GPU gets slower as it heats up).
- **So every recording logs the GPU clock, memory clock, temperature and power every second** (`nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -l 1`), so slowdowns can be traced to their cause. For benchmarks we can also lock the clock.
- That's why v3 **measures** these effects instead of calculating them from theory.

## 12. Making the gym fast (without changing its answers)
The simulator is the RL agent's "gym". Today: 1M training steps ≈ 160 s, all 8 copies on **one CPU core**.

| Step | What | Expected gain |
|---|---|---|
| 1 | **Profile first** (`cProfile`): find what's really slow | — |
| 2 | **Many copies at once** on all CPU cores (`SubprocVecEnv`) | ≈ number of cores |
| 3 | **Batch maths:** many clusters as numpy arrays, not Python loops | often 10–100× |
| 4 | **Prepare in advance:** fault schedules and wobble drawn in big batches per game | fewer Python calls |
| 5 | **Decide only when it matters:** ask the agent when something changes, or every k ticks; skip calm stretches in one jump | fewer, better decisions; **also fixes the re-split spam** |
| 6 | **GPU version** (JAX, like Brax / gymnax): thousands of copies on one GPU | huge; where the H100 helps; most work |

**Rules (checked in review):**
- A faster version must give **exactly the same results** as the reference version for the same seed. Every speed-up PR includes a test comparing the two step by step.
- Speed only matters for the **generated** mode used in training. The **replay** mode used for checking (§6) stays simple and trusted.
- Report the speed as simulator steps per second, with hardware.

Further reading (from memory, check before citing): Gymnasium vector environments (docs); EnvPool (NeurIPS 2022); Brax and gymnax (JAX environments); PureJaxRL (training RL entirely on the GPU).

## 13. Honest cost
- More GPU time than the quick plan. We estimate it properly after the first session.
- Some old results may not hold in v3. If so, we report that. That's still a real result.

## 14. Papers behind this (check each one before citing it in the report)
- **GREYHOUND** (USENIX ATC 2025): how long real slowdowns last. In our gap map, with a link.
- **Llama 3 report** (Meta, 2024): 419 interruptions in 54 days. Already in our report.
- **Pensieve** (SIGCOMM 2017) and **Decima** (SIGCOMM 2019): RL systems trained in simulators built from real recordings. From memory, so check.
- **Sailor** (SOSP 2025): has a simulator inside its planner. Check how they proved theirs was right, and copy the way they report it.
- **Tobin et al.** (IROS 2017): domain randomisation. From memory, so check.
- The network formula (fixed delay + size ÷ speed) is the standard "α–β model" (Hockney). Cite a textbook when we use it.

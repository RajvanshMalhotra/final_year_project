# TODO — everything still to do

Tick `[x]` when done. Owners come from `TEAM_PLAN.md`. Every item becomes a PR that Claude reviews (`REVIEW_POLICY.md`).

## 0. Before anything
- [ ] Write the **final deadline** here: ________
- [ ] Pick an **owner for the first goal (S1–S8)**: ________
- [ ] Decide the **GPU budget** and **which 2 GPUs / how long**: ________
- [ ] Commit + push the old work that isn't on GitHub yet, as PRs for review:
  - the `feat/gpu-attack` branch (not committed at all),
  - `ddp_toy.py` and the Mac results in `mlx_test`.
  (The `feat/realistic-sim-rl` commits are already pushed.)

## 🎯 1. First goal: simulator v3 + retrain the RL agent (owner: ❓)
Plan: `docs/superpowers/specs/2026-11-28-simulator-v3-research-grade.md`
- [ ] S1 Recorder: every step's per-GPU numbers + action durations into the run log
- [ ] S8 GPU machine setup script + quick GPU check
- [ ] S2 Measurement scripts (compute, network, long healthy runs, attack, kill tests, action runs)
- [ ] Rent 2 GPUs → run S2 → save the raw recordings (+ a held-out batch on another day)
- [ ] S3 Fitting script → `calibration_v3.json` (a source for every number)
- [ ] S4 Simulator v3 parts; remove the fake ×1.25 compensate; rename the "Oracle"
- [ ] Decide: money in the score, or drop the "per $" claim
- [ ] S5 Checks L1–L4 on held-out recordings, against pass marks fixed in advance
- [ ] S6 Agent upgrades (sees GPU memory, relative network time, parallel training) + retrain on 5+ seeds
- [ ] S7 Real test: RL vs rule vs MPC vs no agent, 5+ runs each, with ± ranges
- [ ] Testing our guesses (sensitivity analysis) for every guessed number

## 1b. Benchmark everything (Sachin + Abhishek lead; everyone feeds it) — `BENCHMARK_PLAN.md`
- [ ] For each claim C1–C13: the strongest baseline, the metric fixed in advance, an ablation, ≥5 runs with ± ranges
- [ ] Log GPU clock / temperature / power in every run
- [ ] Report claims that turn out **not** to be contributions too
- [ ] Decide on a paper target: AAAI / IAAI (realistic stretch), a workshop (safe), or NeurIPS Datasets & Benchmarks (see BENCHMARK_PLAN.md)

## 2. W1 Evals (Sachin + Abhishek)
- [ ] Shared result format (`evals/result_schema.md`)
- [ ] `parallel/common.py` (model, data, timer, result saver)
- [ ] MFU, memory and sharing-time scripts + plots
- [ ] Voice evals: Whisper word error rate, pace/pauses, same-voice score
- [ ] Blind listening-test sheet

## 3. W2 Parallelism (everyone: pick parts in TEAM_PLAN.md)
- [ ] P1 DDP + ZeRO-1/2
- [ ] P2 FSDP + HSDP ⭐ (HSDP needs 4 GPUs; on 2 it's a dummy version, and we say so)
- [ ] P3 Pipeline + Tensor
- [ ] P4 Context + CPU offload
- [ ] P5 Mixes
- [ ] Same model, data and settings for all; loss must match the single-GPU run
- [ ] Kaggle 2× T4 first, then the rented GPUs
- [ ] One results table + plots

## 4. W3 Post-training rumik-oss-1, narrator (Rajvansh)
- [x] Problem picked: a **story narrator** (pacing, pauses, emphasis, a voice for each character)
- [x] Model picked: **rumik-oss-1**
- [ ] Check the licence and read the model card
- [ ] "Before" sample on one story page
- [ ] Data from LibriTTS-R / LibriVox: sentences + text, dialogue vs narration marked
- [ ] Small LoRA run → big run with the best W2 method, with the RL agent watching
- [ ] Before vs after with the W1 voice evals; demo of an unseen story

## 5. W4 Kernel agent + self-improvement (Rajvansh, help welcome)
- [ ] Read the reading list (`RSI_READING.md`)
- [ ] Run the quick kernel test on a GPU (`spikes/kernel_test/bench_kernels.py`)
- [ ] Strict checker the agent can't touch (fresh inputs, many sizes, anti-cheat)
- [ ] Agent loop: write → run → feedback → retry
- [ ] Kernel shelf with measured speed-ups → real "compensate" for the RL agent
- [ ] Pick the LLM (open model vs paid API)
- [ ] Self-improvement step, honestly labelled (level 1 / 2 / 3), with model-collapse checks

## 6. GPU overload attack demo (built by Claude; needs review)
- [x] Stressor + button + `attack` command, with safety limits
- [x] Mac test: 78% speed kept with the agent vs 54% without (one run each)
- [ ] Goes in as a PR for review
- [ ] Repeat runs with ± ranges; run on real NVIDIA GPUs; show "no agent → out-of-memory crash"
- [ ] Only attack GPUs that are ours alone (never shared ones)

## 7. Finish up
- [ ] Update the report: new direction, honest results (including what didn't work), fixed hardware story
- [ ] Remove or fix the claims that don't match the code (see `EVERYTHING_TO_KNOW.md`, "Claims vs reality")
- [ ] Check every paper we cite (many were cited from memory)
- [ ] Final slides + demo video
- [ ] Clean up GitHub (merge branches, README)

## Future work (write about it, don't build it now)
- Mac (MLX) + NVIDIA (PyTorch) training in the same run
- Plug-and-play library for any laptop
- Silent wrong numbers from a GPU, loss spikes, adapting to network speed
- "Look inside the models" study (`cool idea.md`): not decided yet

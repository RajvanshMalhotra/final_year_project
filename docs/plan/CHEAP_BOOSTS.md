# Cheap boosts for the student (pre-registration)

Written 3 Dec 2026, before any of these runs. All four cost GPU time only (no API money).
Starting point: student v2 (0.5B, fixed data), pass@1 13.1-13.8% over 3 seeds, ~70% of samples crash.
Data-scaling run: 25% data 10.0%, 50% 10.6%, 100% ~13.4% (25/50% one seed each), so more of the same data is
not the main lever; the top crash causes are interface slips (extra `dim` argument, shape unpacking, missing
self.weight), `tl.tanh`, and reduction masks.

| # | Change | What it targets | Kind | Arms (all: 20 validation tasks, k = 8, correctness-only checker) |
|---|---|---|---|---|
| 1 | Template: the prompt shows ModelNew's exact interface, read from the task's `Model` (`prompts.skeleton`, env `KA_TEMPLATE=1`), in training AND testing | interface slips | model (prompt is part of the input) | `tpl_s0..2` vs `v2_s0..2`: same data, recipe, seeds |
| 2 | Retry with checker feedback: up to 4 tries per sample, each sees its last code + the checker's message (`pgates eval-retry`) | small slips it can fix once told | **model + tool**; always reported next to the one-try score | pass@1 after 1, 2, 3, 4 tries on `v2_s0` (and `tpl_s0` if #1 is kept) |
| 3 | Self-training round 1 (STaR / ReST-EM): the student samples 8 kernels per training task (synthetic minus validation ops, + level 2), the checker keeps the correct ones, they go first into the dataset (same filters), retrain from base (`kernel_agent/star.py`) | learning in its own style; first real RSI round | model | `star1_s0..2` vs the chosen line (v2 or tpl), 3 seeds |
| 4 | Bigger student: Qwen2.5-Coder-1.5B, same data and recipe | capacity | model | untrained 1.5B; `b15_s0..2` vs the chosen 0.5B line; runs only if the disk has room (needs 8 GB) |

Rules fixed now:
- Primary measurement: pass@1 (mean over the 20 tasks); secondary: pass@8, tasks solved, stage score.
- Comparison: paired permutation test by task on the 3-seed mean, two-sided, alpha 0.05; Holm over #1, #3, #4.
- #1 decides the prompt for #3 and #4: the template is kept if its 3-seed mean pass@1 >= v2's (a tie keeps it,
  because it costs nothing at test time). This choice is about which line to build on, not a claim of an effect.
- #2 is never mixed into model-only scores. Headline tables show "model alone" and "model + checker retries".
- The 80 test tasks stay untouched. Every result is reported, including no change.

## Results (runs finished 4 Dec 00:57; 20 validation tasks, k = 8)
| Model | pass@1 (3 seeds) | mean | vs previous line |
|---|---|---|---|
| v2 (no template) | 13.8 / 13.1 / 13.1% | 13.3% | |
| #1 template | 15.0 / 15.6 / 13.1% | 14.6% | +1.25 points, p = 0.38: **no effect established** (kept by the pre-set rule) |
| #3 STaR round 1 (template) | 10.0 / 13.8 / 14.4% | 12.7% | -1.9 points vs template, p = 1.0: **no gain** |
| #2 retry, v2_s0 | 13.75% after 1, 2, 3 and 4 tries | | **0 fixes in 3 extra tries** |
| #2 retry, tpl_s0 | 15.0% after 1-4 tries | | **0 fixes** |
| #4 1.5B | skipped: 6 GB free at the time (needed 8) | | rerun 4 Dec in memory |

Why (checked, not assumed):
- Solved tasks are the same 3 easy elementwise ones in every arm (ReLU, Sigmoid, GELU ~90-100%); 17 tasks stay
  near 0. Arms only move those 3 a little, so nothing reaches significance.
- Retry: the student was trained only on final answers. Given an error, it rewrites around it (e.g. edits the
  docstring, keeps the failing `assert x.shape[-1] == 1`). It never learned to use feedback.
- STaR: the student's correct kernels were all on 53 synthetic tasks the teacher had already solved (0 on level 2).
  With 3 examples per task, 142 of its kernels replaced teacher kernels of the same tasks: no new task, no new skill.
  STaR helps when the model solves tasks that were not in its data; here it did not.
- The template did not stop the extra `dim` argument (13 crashes still) or `tl.tanh` (17), although the prompt
  shows the interface and says tl.tanh is missing: the 0.5B model follows its training data over the prompt.
Next (4 Dec): fix it in the DATA (30 round-2 synthetic tasks aimed at these crashes, teacher cap Rs 30) and test
capacity (1.5B, trained and scored in memory because of the disk).

## Bug found in self-review (4 Dec, 23:25)
Training kept the weights in bf16. An AdamW step (~lr = 2e-5) is smaller than half a bf16 step for most weights
(|w| ~ 0.01), so it was rounded away. Measured: only **18.5%** of student v2's weights differ from the base model
at all; layer-norm weights **0%**. Every student before 4 Dec (A-D, L23, pgates arms, v2, template, STaR) was
trained this way, so their "no effect" results are weak evidence and get rerun on the fixed trainer.
Fix (commit 89e1939): fp32 master weights + bf16 autocast (standard mixed precision); saved in bf16. Smoke test:
36% of weights changed after 2 optimizer steps; save/reload checked.
Control so the data change is not confused with the trainer change: `v2fix_s0..2` (v2 data, template, fixed
trainer) vs `tpl_s0..2` (same, old trainer) measures the fix; `v3` vs `v2fix` measures the round-2 data; 1.5B vs
`v2fix` measures size.

## Against memorising (pre-registered 5 Dec, before any run)
Seen after the trainer fix: train loss 0.07, held-out loss lowest after 1-2 epochs then rising; test pass@1 not
better (v2fix 12.5 / 8.8%, v3 12.5 / 9.4%, 1.5B seed 0 10.0%). Arms (v3 data, template, fixed trainer, 3 seeds,
same validation protocol), each vs `v3_s0..2` (full fine-tune, lr 2e-5, 5 epochs with early stopping):
- `lora05`: 0.5B, LoRA r = 16 on all attention + MLP projections (~1.7% of weights trainable), lr 2e-4, 3 epochs
- `lowlr05`: 0.5B, full fine-tune, lr 5e-6, 2 epochs
- `lora15`: 1.5B, LoRA r = 16, lr 2e-4, 3 epochs (vs `b15_v3`)
Primary: pass@1, paired permutation by task on 3-seed means, Holm over the three.

## Fine-tuning method comparison (pre-registered 5 Dec, before any run)
Same setting as `lora05` (0.5B, v3 data, template, 3 epochs, lr 2e-4, 3 seeds, same validation protocol):
| Arm | Change | Reference |
|---|---|---|
| `qlora05` | LoRA r16 on a 4-bit NF4 frozen base (double quantisation); adapters merged into the full-precision base for testing | Dettmers et al. 2023 |
| `dora05` | DoRA: LoRA with magnitude/direction split | Liu et al. 2024 |
| `neft05` | LoRA r16 + NEFTune noise on input embeddings, alpha 5 | Jain et al. 2023 |
| `lora05r8`, `lora05r64` | LoRA rank 8 and 64 (fewer / more trainable weights) | |
Primary: pass@1, paired permutation by task on 3-seed means vs `lora05`; Holm over the five. Also reported vs full
fine-tune (`v3`). Distillation is the goal throughout: all arms train on the same checked teacher kernels; the
arms differ only in which weights are trained and how.

## Round 3: more and broader teacher data (pre-registered 5 Dec, before any run)
Diagnosis (5 Dec): the best student (1.5B, v3 data, 15.0%) is 0/24 on softmax, log-softmax, layer/RMS/L2 norm,
cumsum, argmax, cross-entropy and attention; 65% of its tries crash (most often invalid Triton). On the same 20
tasks the teacher (GLM-5.3-flash, `principles_glm`, plain arm) solves 86.7% in one try. So the gap is what the
student learns, not the teacher. Two data changes:
- **cap8** (free): the v3 build dropped 368 correct teacher kernels because of the 3-per-task cap. Keep up to 8.
- **synth3** (teacher cost, cap Rs 45): 33 new tasks (L0_152-184) for the failing patterns, none a level-1 op
  (decontam: 0 overlaps): rows rescaled by a row statistic (5 ops x 3 shapes, one row wider than a block),
  matmul + elementwise epilogue (4 x 2), scalar losses (3 x 2), scans (cummax of |x|, decayed running sum; 2 x 2).
  Teacher: seeds 0-3, up to 3 turns, same filters as before.
Arms (1.5B, full fine-tune, recipe of `b15_v3`: template, 5 epochs, lr 2e-5, early stopping on the v2
validation ops, 3 seeds, 20 validation tasks, k = 8):
- `b15_cap8` (v3 sources, cap 8) vs `b15_v3`: effect of more kernels per task
- `b15_v4` (v3 sources + synth3, cap 8) vs `b15_cap8`: effect of the round-3 tasks
Primary: pass@1, paired permutation by task on 3-seed means, Holm over the two. Secondary: pass@8, tasks solved.

## Repair data (pre-registered 5 Dec, before any run)
The student fixed 0 kernels when retried with the checker's message (#2), because it never saw a repair. New data
(`kernel_agent/repair.py`): 340 of the student's own failed kernels from the STaR round (2 per training task, 172
tasks, different failure stages first; no level 1, no validation ops). The teacher writes one fix per failure
from the agent-loop prompt (task, broken code, checker message); the checker keeps the correct ones. Cost cap Rs 40.
Arm `b15_v4r`: `b15_v4` data + the correct repairs (`prev_code` + `feedback` rows), same recipe, 3 seeds.
- Primary (model alone): one-try pass@1 vs `b15_v4`, paired permutation on 3-seed means (added to round 3's Holm
  family, now three tests).
- Secondary (model + tool, reported separately): pass@1 after 1-4 tries with checker feedback, seed 0 of `b15_v4`
  and `b15_v4r`. Expected sign if repairs teach feedback use: more fixes after try 1 than `b15_v4`'s.

## Thinking, not more kernels (pre-registered 5 Dec, before any run)
Direction from the user: stop buying kernels; distil the teacher's reasoning and learn from failures. No new
kernels are bought for these arms. Literature checked first (web, 5 Dec): kernel-specific reasoning + code SFT
lifted an 8B model from 14% to 44% correct (pass@10, KernelBench L1; TritonRL, arXiv 2510.17891); shorter traces
did better (ConCuR, arXiv 2510.07356); no paper compares reasoning + code with code only on the same kernels; a
general R1-distilled 70B scored 11% vs 13% for its base on KernelBench-Triton L1 (KernelLLM model card), so
transfer from general/competitive-programming reasoning is not established.
All arms: 1.5B, recipe of `b15_cap8` (cap8 data, template, 5 epochs, lr 2e-5, early stopping), 3 seeds, same
validation protocol (20 tasks, k = 8). Each is compared with `b15_cap8`, paired permutation on 3-seed means,
Holm over the three; secondary pass@8 / tasks solved.
| Arm | What changes | Tests |
|---|---|---|
| `b15_plan` | every kernel (train + validation) gets the teacher's short plan (`reason.py`; rationalization, max ~120 words, no code); the student writes plan, then code | does learning the plan behind each kernel beat learning the code alone, on the SAME kernels |
| `b15_dpo` | after SFT, DPO + NLL (RPO) with LoRA r16 on failed vs fixed kernels (`dpo.py`; repair pairs + own correct/failed pairs; beta 0.1, lr 5e-5, 1 epoch) | does teaching what NOT to write help, with no new kernels |
| `dc15` | base model DeepCoder-1.5B-Preview (R1-distilled, RL on competitive programming) instead of Qwen2.5-Coder-1.5B; same data | does competitive-programming reasoning carry over to kernels (the user's Codeforces hypothesis) |
Checks before trusting a result: DPO logs the fraction of weights changed after the bf16 merge (smoke test:
8-16% after 2 steps at lr 5e-5, 1.5% at 1e-5); plan models must still produce code in >= 95% of samples
(no_code is counted as a failure, not left out).

## GRPO: learning from many own tries, reward = correct first, then speed (pre-registered 5 Dec, before any run)
User's design: show the student many candidate kernels per task and reward correct, then fast. RL needs tasks and
the checker, not solution kernels, so data scarcity matters less. Code: `kernel_agent/grpo.py` (Dr. GRPO loss,
no KL, LoRA r16 on the SFT student, B = 8 tasks x G = 8 samples per step, temperature 1.0, lr 2e-5, groups with
all-equal rewards skipped, curriculum down-weights tasks always/never solved). Training tasks only (synthetic minus
validation ops + level 2), never level 1.
Reward: 0 (no code / not Triton / crash), 0.1 (runs, wrong), 1.0 (correct); speed phase adds
0.5 * clip(log2(speedup vs torch.compile), -1, 1) to correct kernels (timing only on an unshared GPU).
Arms (1.5B, start = the best SFT recipe at the time, same validation protocol):
- `grpo_c`: SFT + GRPO correctness phase, 100 steps; vs the same SFT model without GRPO.
- `grpo_s`: `grpo_c` + 50 steps of the speed phase; primary for this arm = fast_1 vs torch.compile on the
  official KernelBench L1 protocol (unshared GPU), with pass@1 reported next to it (speed must not cost correctness).
Pilot first: 1 seed (~3 min/step estimated, ~5 h for 100 steps); 3 seeds only if the pilot's training curve
(correct rate, stage mix) rises and no reward hacking is seen (no drift to "runs, wrong" or to lazy kernels).

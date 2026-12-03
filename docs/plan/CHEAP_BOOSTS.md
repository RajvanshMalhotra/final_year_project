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

# Fixing the distillation (diagnosis -> fix -> pre-registered test)

Written 3 Dec 2026, before any of the new runs.

## What failed, with evidence
| # | Cause | Evidence (our runs) |
|---|---|---|
| 1 | Training problems did not look like the test | levels 2-3 data: 73 of 157 examples GEMM/linear, 35 conv; 131 of 157 use `tl.dot`. On level-1 non-matmul tasks the student unpacked `M, K, N = x.shape` in 34 of 153 answers and used `tl.dot` in 50 (it wrote ReLU like a matmul) |
| 2 | Too little data | 157 examples, ~100 tasks; training loss 0.71 -> 0.34: it learned the look of the examples, not the skill |
| 3 | Examples too long / complex for 0.5B | median answer 4,786 characters of fused multi-op code |
| 4 | Examples taught shortcuts | 18 of 157 teacher kernels hand the main op back to PyTorch inside forward(); 7 more have coverage < 0.8 (corrected 3 Dec: an earlier count of 55 included conv/linear modules that only hold weights) |
| 5 | Teacher-corrects-student could not start from zero | student solved 0 of 98 level-2 tasks; round 1 = 50 teacher rewrites, i.e. more of cause 1 |
| 6 | No baseline | the untrained Qwen2.5-Coder-0.5B was never scored, so "distillation helped/hurt" could not be said |
| 7 | Infrastructure counted as model failure | 15 crashes were out-of-memory from other users on the shared GPU |

## Fixes (standard distillation practice)
| Cause | Fix | Where |
|---|---|---|
| 1, 3 | 121 synthetic single-op tasks shaped like level 1 (activations, binary ops, reductions with `dim` from `__init__`, scans, losses, layers with their own weights, matmul shapes not in level 1); no level-1 operation (automatic check, 8 overlapping tasks dropped) | `kernel_agent/synth.py` |
| 2 | many more verified teacher kernels: 3 samples per synthetic task, up to 2 tries each, best ones kept (rejection sampling) | teacher run, cap below |
| 4 | quality filters: checker-correct, coverage >= 0.8, forward() must not hand the main op back to PyTorch, exact-duplicate removal, max 3 per task; level-2/3 examples capped at 30% of the mix | `kernel_agent/dataset.py` |
| 2, 3 | validation split by OPERATION (15% of synthetic ops held out, all their shapes); loss measured each epoch; best epoch kept (early stopping) | `distill.train(val_file=...)` |
| 5 | teacher-corrects-student rounds only after the student is off the floor | order below |
| 6 | score the untrained 0.5B model with the same protocol | first job |
| 7 | out-of-memory retried twice, then labelled `infra_oom` and left out of scores | `loop.run_checker` |
| all | every decision counted in a dataset card; 3 training seeds per model; unbiased pass@k (Chen et al. 2021) | `runs/ds_*_card.json`, `pgates.score` |

## Test (fixed now)
- **Validation:** the 20 level-1 `EVAL_TASKS`, k = 8 one-try samples per task, correctness-only checker.
- **Primary measurement:** pass@1 (mean over tasks); secondary: pass@8, tasks solved, stage score.
- **Comparisons:** untrained 0.5B vs old student (levels 2-3 data) vs new student (fixed data), 3 seeds each;
  paired permutation test by task.
- **"Off the floor" bar** for starting the method experiments (principle gates, steering, OPD): new student
  pass@8 >= 15% on validation. If it is not met, that is reported and the next fix (bigger student) comes first.
- Test set (the other 80 level-1 tasks) stays untouched until the end.

## Budget
GLM teacher on the synthetic tasks: hard cap Rs 100 (label `teacher_synth`), run seed by seed so a cap stop leaves
whole passes over all tasks, not half the task list.

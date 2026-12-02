# KernelBench protocol (fixed before results)

Written 2 Dec 2026. **This doesn't change after results arrive.** Any change gets a new dated version with the reason.

## Headline numbers = official KernelBench, exactly
| Setting | Value | Source |
|---|---|---|
| Code | ScalingIntelligence/KernelBench, commit `423217d` | cloned 30 Nov / 2 Dec |
| Problems | **level 1, all 100**, **original sizes** | official dataset |
| Backend | `triton` (officially supported) | README |
| Precision | fp32 | official default |
| Correctness | `num_correct_trials = 5` | `scripts/eval_from_generations.py` default |
| Timing | `num_perf_trials = 100`, `cuda_event` | same |
| Tolerance | official fp32 at this commit = **1e-4**; also reported at **1e-2** (KernelBench v0/v0.1), labelled | `src/kernelbench/eval.py` |
| Baselines | PyTorch eager and torch.compile, timed with KernelBench's `generate_baseline_time.py` on **our** GPU | official script |
| Scores | correct %, fast_0, fast_1, fast_1.5, fast_2 from `benchmark_eval_analysis.py` | official script |
| Samples | 1 per problem (pass@1); missing = failure | official default |
| Which turn | **last turn** (primary). Best correct turn reported separately and labelled, because picking by measured speed flatters results (Dr. Kernel's STTS†) | our rule |

**Why fast_p is comparable across papers:** it measures speed-up against PyTorch **on the same GPU**. That's how KernelBench papers compare with each other across hardware.

## Extra (never replaces the headline)
- **Our strict checker:** values ×3, ×0.01 and negated, on two shapes; both train and eval mode; a launch count; coverage; a banned-code scan. We report how many "officially correct" kernels it rejects.
- The GPU is named in every table.

## Things that could make results look better than they are (we avoid them)
- Choosing the turn by measured speed: that number is reported only as secondary, and labelled.
- Re-running until lucky: every run is logged, and none are dropped.
- Leaving out failed problems: missing counts as failed.

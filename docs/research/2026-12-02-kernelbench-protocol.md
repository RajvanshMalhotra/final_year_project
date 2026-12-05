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

## Result 1 (5 Dec 2026): cgpadwick2020/qwen3-1.7b-triton-grpo-run10, level 1, official protocol
H100 SXM (Vast, unshared), commit 423217d, 100 problems, greedy, one_shot prompt, fp32, atol=rtol=1e-4,
5 correctness trials, 100 timing trials. Baselines timed on the same GPU (kb_baseline.py; problem 95 baseline
missing, its kernel was wrong anyway). No missing or truncated generations.
- correct (fast_0): 38/100
- vs eager:            fast_1 10%, fast_1.5 8%, fast_2 6%; median speedup of correct kernels 0.98x
  (top: 98 KLDivLoss 3.92x, 30 Softsign 3.42x, 94 MSELoss 3.11x, 41 MaxPool1D 3.05x; fusion of multi-kernel ops)
- vs torch.compile:    fast_1 3%, fast_1.5 0%, fast_2 0%; median 0.91x; best 12 (1.08x)
- failures: 19 wrong but max diff <= 1e-2 (would pass KernelBench v0's 1e-2 tolerance -> about 57% there,
  not re-run, so labelled an estimate), 17 wrong by more, 9 runtime errors, 9 other (mostly shape), 4 illegal
  memory access, 4 do not compile.
- the official benchmark_eval_analysis.py crashed (TypeError on the missing problem-95 baseline); numbers above
  computed directly from eval_results.json with the same definition (speedup = baseline mean / kernel mean).

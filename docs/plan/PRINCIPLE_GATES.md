# Principle gates: Vedic principles as learning rules (pre-registration)

Written 3 Dec 2026, **before** any pilot result. Changes after the pilot are listed at the bottom with the reason.

## Why this replaces the prompt version
The first principles test (Part 3) pasted a verse into the prompt of a large model (GLM 5.3 Flash) on tasks it
already solved ~95% of the time. Result: no difference we could establish (details: EXPERIMENT_REGISTRY.md).
Three design faults: a ceiling (no room to improve), no sample-size check before spending, and the principles
had nothing to act on (the model almost never cheated, so "do the work, not the fruit" had no chance to matter).

This experiment tests the principles where they make a concrete claim: **in how our own model learns from its
own attempts** (the self-improvement / RSI loop). Our student solves 1-2 of 20 held-out tasks, so there is room.

## The loop (one round)
1. The student writes kernels for every KernelBench level-2 task (training tasks only).
2. The checker tests each one. When it fails, the teacher (GLM 5.3 Flash) fixes the student's own code.
3. The checker tests each fix. Every attempt and fix is kept, verified or not.
4. Each arm below decides **what the student absorbs and how**, and trains a new version from the same start.

All arms share the same round-1 pool, so they differ only in the rule, never in luck of the pool.

## Arms (one principle -> one mechanism)
| Arm | Principle | Mechanism | Compared with |
|---|---|---|---|
| `V` viveka | Vivekachudamani: tell the real from the apparent | absorb only fixes the checker **verified** | `G0` |
| `G0` absorb-all | (no discrimination) | absorb every teacher fix, verified or not | |
| `K-` answers only | (no karma yoga) | verified fixes shown only as final answers | `V` |
| `V` (process) | Gita 2.47: the work, not the fruit | verified fixes shown as the process: own mistake + checker feedback -> fix | `K-` |
| `S` samatvam | Gita 2.48: evenness in success and failure | `V` + failures-fixed and successes weighted equally | `V` |
| `A` abhyasa/vairagya | Gita 6.35: practise, and let go | weight-space gate on `V`'s update: new = old + a*(V - old), a in {0.5, 1, 1.5}; a picked on validation | `V` (a = 1) |

`A` needs several rounds to show "letting go" properly (a forget gate that drops updates that stopped helping);
the pilot only measures the single-round push. The multi-round GRU/LSTM-style gates (G3/G4 in the registry) run
after the pilot, on the arms that survive.

## Data split (no leakage)
- Training pool: KernelBench level 2 (round tasks) + the teacher data from levels 2-3 (shared by all arms).
- **Validation (pick arms, pick a):** the 20 level-1 tasks in `EVAL_TASKS`.
- **Test (headline, untouched until the end):** the other 80 level-1 tasks. The full 100 are also reported for
  comparison with KernelBench papers, marked as including the 20 validation tasks.

## Measurements (fixed now)
- **Primary:** validation pass rate = correct samples / all samples, k = 8 one-try samples per task
  (temperature 0.7, fixed seeds), checker in correctness-only mode. Paired by task between arms.
- **Secondary:** tasks with at least one correct sample; stage score (0 no code, 1 compile error, 2 runtime error,
  3 wrong output, 4 correct); faked-fix rate in the pool (teacher fixes the checker rejected).
- **Test:** permutation test on per-task pass rates, paired by task, two-sided, alpha = 0.05.
  Comparisons decided now: V vs G0, V vs K-, S vs V, best a vs a = 1. Holm correction over the four.

## Pilot -> sample size -> full run
- Pilot: every arm trained with 2 training seeds, evaluated as above. Cost: GPU time only (pool comes from step B round 1).
- From the pilot: variance between training seeds and between tasks -> number of seeds and samples needed for
  80% power to detect a **5-point** change in pass rate (the smallest change worth reporting).
- If the pilot shows a floor (pass rate under ~3% for every arm), the primary measurement moves to the stage score
  before the full run, and that change is written below.
- The full run is reported whatever it shows, including "no difference larger than X".

## Pilot result (3 Dec 2026, 2 seeds, k = 8, 160 samples per model)
- Round-1 pool: the student solved 0 of 98 level-2 tasks itself; GLM fixed 50, the checker rejected 36 fixes
  (fake-fix rate 42%).
- Every arm is at the floor: pass rate 0-0.6% (0 or 1 of 20 tasks), stage score 1.69-1.92 (about 85% of all
  samples crash at run time). No comparison is established (all p > 0.05 except A1.5 being WORSE than V on stage
  score, p = 0.002).
- The sample-size numbers the script printed are not valid: with almost every score at zero the variance is near
  zero, so the formula says "2 tasks". Recorded here so nobody quotes them.
- Why the floor: the crashes are mostly interface mistakes, not kernel maths: wrong shape unpacking, missing
  __init__ arguments, missing self.weight (about 2/3 of the top errors). 15 crashes were "out of GPU memory" caused by
  other users on the shared GPU: an infrastructure failure, wrongly counted against the model.

## Changes after the pilot
1. Out-of-memory caused by the shared GPU is retried, then logged as an infrastructure failure, not a model failure.
2. The fallback measurement (stage score) did not lift the floor, so the experiment needs a student that is off
   the floor before any learning rule can be compared. Options and decision: see the registry entry of 3 Dec.

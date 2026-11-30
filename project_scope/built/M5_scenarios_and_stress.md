# M5 — Scenarios, Stress Tests, Benchmark

**Status:** ✅ Done
**Files:** `scenarios.py` (163 lines), `stress_test.py` (177 lines), tests `test_realism.py`

## Scenarios: 4 difficulty levels
| Level | What it is like |
|---|---|
| easy | Few faults, short slowdowns |
| realistic | Normal day: some slowdowns, rare crashes, a bit of noise |
| hard | More faults, longer slowdowns |
| chaos | Lots of everything at once |

- Slowdown lengths are **random but realistic** (a "lognormal" shape, based on the GREYHOUND paper, USENIX ATC 2025).
- Speed readings have **noise**, like real measurements.
- The same seed number always gives the same scenario, so tests can be repeated.

## Stress tests
`fuzz()` runs many chaos episodes with random actions and checks rules that must never break: shares add up to 1, no negative time, a dead machine does no work, and so on. This found the "stall exploit" bug.

## Benchmark
`benchmark()` runs every agent and rule on the same 30 scenarios per level and prints one table. Results:
- `results/report_v2_3seeds.txt` (current)
- `results/report_v1_3seeds.txt` (older, kept for honesty)
- `results/plot3_rl_vs_baselines.png`

# SCOOBY: self-healing training on mixed GPUs, with a self-improving kernel agent

**SCOOBY** (Self-Correcting Orchestrator Optimizing Batch Yield) keeps AI training alive when a GPU **crashes** or **slows down**. Its RL agent picks between:
- **goodput-maxxing:** rebalance, wait, evict, readmit
- **MFU-maxxing:** deploy our **kernel agent**, a small model that writes faster GPU (Triton) code. A strict checker verifies every kernel, and the agent keeps improving from its own verified work.

## Start here
1. `EVERYTHING_TO_KNOW.md`: the current state, decisions and honest small print (the single source of truth)
2. `project_scope/vision/V0_big_picture.md`: the big picture
3. `docs/plan/EXPERIMENT_REGISTRY.md`: every idea we test
4. `docs/research/2026-12-02-where-we-stand-out.md`: how we compare with other work
5. `docs/research/2026-12-02-kernelbench-protocol.md`: how we benchmark (official KernelBench)
6. `REVIEW_POLICY.md`: no fake numbers, no cheating

## Code
| Folder | What |
|---|---|
| `simulator.py`, `agent_brain.py`, `rl_agent.py`, `scenarios.py`, `calibration.py`, `stress_test.py` | SCOOBY simulator + agents (results: `docs/SIMULATOR_RESULTS.md`) |
| `demo/` | live self-healing demo + GPU overload attack |
| `kernel_agent/` | kernel agent: tasks, checker, loop, experiments, HPC scripts |
| `tests_demo/`, `test_*.py` | tests |

All branches are merged into `main` (2 Dec 2026).

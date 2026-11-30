# M2 — Simulator

**Status:** ✅ Done
**File:** `final_year_project/simulator.py` (1,762 lines) · tests `test_simulator.py`

## What it is
A **fake cluster** inside the computer. It pretends to be a few machines training a model together. We can make machines crash or slow down whenever we want, and watch what happens. It is much faster and cheaper than real GPUs, so the agent can practise millions of times.

## How it works (simple)
1. Each machine has a normal speed.
2. Work is split by speed: a faster machine gets more of the batch.
3. Each step = slowest machine's compute time + time to share results over the network.
4. Faults happen from a schedule: **crash** (machine dies) or **slowdown** (machine runs at X% speed for some time).
5. A "policy" (a rule or an agent) looks at the cluster each tick and picks an action.

## Actions the agent can take
| Action | What it does | Time cost |
|---|---|---|
| WAIT | Do nothing | 0 s |
| REBALANCE | Move work so the split matches speeds again | 0.5 s |
| COMPENSATE | Switch a slow machine to a lighter, faster kernel, then re-split | 2 s |
| EVICT | Kick a machine out, carry on without it | 3 s |
| READMIT | Bring a healed machine back | 5 s |
| RESTART | Restart everything from the last save | 30 s |
| CHECKPOINT | Save progress | 0.5 s |

## Players to compare against
- **"Oracle" (better name: planner that sees the future):** it knows the fault schedule, so it's a very strong opponent. Results are shown as "% of Oracle". ⚠️ **It's not the best possible:** with real Mac numbers, MPC and RL beat it in chaos (over 100%). Simulator v3 renames it.
- **Simple rules:** Do nothing, Always restart, Rebalance only, Reactive (act at once + readmit), Wait 10 / Wait 60 then act.

## Bugs we fixed (from the old teammates' version)
The Oracle never kicked out crashed machines. EVICT couldn't remove a slow machine. REBALANCE did the same thing as COMPENSATE. Restart was free. Faults repeated after a rollback. Kicking out didn't save money. READMIT was impossible. A "stall" exploit also let agents cheat.

## Known limits
- Several numbers are **guesses** (NVIDIA speed, Wi-Fi speed, action costs, prices), and the noise is calmer than real GPUs. **Simulator v3** fixes this with real recordings: `docs/superpowers/specs/2026-11-28-simulator-v3-research-grade.md`.
- COMPENSATE is **fake**: it just assumes "1.25× faster". The kernel agent (V3) would make it real.

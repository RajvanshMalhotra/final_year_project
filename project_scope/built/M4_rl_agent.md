# M4 — RL Agent (our best agent)

**Status:** ✅ Done
**File:** `final_year_project/rl_agent.py` (382 lines) · tests `test_rl.py` · trained models in `models/`

## What it is
An agent that learned by **trial and error** in the simulator. It gets points for useful training done (goodput) and loses points for wasted time. Over many practice runs it finds what works.

## How it works (simple)
- **What it sees** (`RLFeatures`): each machine's speed compared to its normal, how long a slowdown has lasted, whether it is alive, its share of the work, network speed, and so on (33 numbers, details below).
- **What it can do:** 11 actions (wait, rebalance, compensate / evict / readmit a given machine). Restart and checkpoint exist in the simulator, but the RL agent doesn't use them.
- **Mask** (`action_mask`): blocks silly actions, like evicting the last machine.
- **Algorithm:** MaskablePPO (from sb3-contrib).
- **Keep the best:** after training, keep the version that scores best on separate check scenarios (seeds 500–505).
- **Fair test:** 3 training runs, tested on 30 new scenarios, with 95% confidence ranges (`paired_bootstrap_ci`).

## How the training works (step by step)
It plays the simulator like a game, millions of times. Everything is in `rl_agent.py`.

**What it sees: 33 numbers per tick** (`RLFeatures`, line 55)
- Per machine (9 each): smoothed speed vs its normal, raw speed, heartbeat age, share of work, evicted?, lighter mode?, network speed, how long it has been slow, looks dead?
- Cluster (6): how uneven the split is, active machines, time since the last action, network time, slowest link, anyone ready to come back?

**What it can do: 11 actions** (`ACTIONS`, line 46): wait, rebalance, then compensate / evict / readmit for each of the 3 machines. A mask (line 119) blocks pointless ones.

**The score (reward) per tick** (line 183):
```
reward = 0.1 × (steps done − steps a healthy cluster would do in that time)
```
Healthy = 0. Slow steps, stalls and action time are negative. So it learns to **lose as little useful work as possible** (goodput).

**One game** = 1,000 ticks of a random scenario (easy / realistic / hard / chaos) with random faults (`GymClusterEnv`, line 133).

**PPO** (Proximal Policy Optimization, Schulman et al. 2017; `MaskablePPO` from sb3-contrib; `train()`, line 240):
1. **Play:** 8 simulator copies each play 1,024 ticks with the current agent.
2. **Score:** for each action, did things go better or worse than expected afterwards? (the *advantage*). `gamma = 0.995` means it cares about the far future, so it can learn "wait, the slowdown ends soon".
3. **Nudge:** make good actions more likely and bad ones less likely; 10 passes over the batch, batch size 512.
4. **Small steps only:** `clip_range = 0.2` means each update changes the agent by at most ~20%, so one lucky or unlucky batch can't wreck it.
5. Repeat. The learning rate starts at 3e-4 and falls to 0.

**The agent's brain:** a small network, 33 inputs → 128 → 128 → 11 action scores (~20k weights). It trains on the **CPU** on purpose, because the GPU wouldn't help something this small.

**Keep the best:** every 100k steps it's scored on check scenarios (seeds 500–505); only a new best is saved. PPO often gets worse late in training.

**In the live demo:** `demo/agent_adapter.py` turns real measurements into the same 33 numbers. The model is **frozen**; it doesn't learn during the demo.

**Speed note:** today the 8 simulator copies share **one CPU core** (`DummyVecEnv`). On a many-core server (like an H100 box), switch to `SubprocVecEnv` and run 32–64 copies in parallel. That's the real speed-up.

## Results (% of Oracle, RL vs best simple rule)
| Level | RL | Best rule | Difference |
|---|---|---|---|
| easy | 97.1 | 97.9 | −0.8 (tie / tiny loss) |
| realistic | 94.7 | 95.3 | −0.5 (tie) |
| hard | 96.1 | 92.9 | **+3.3** |
| chaos | 95.5 | 83.3 | **+12.2** |

Decision time: **0.17 ms**.

**Story for the thesis:** when things are calm, simple rules are enough. When things get rough, the RL agent clearly wins.

## Known problems
- With real Mac numbers (M6), on the "easy" level it **won't kick out** a slow machine when it should. It scores only 53.7%. Cause: the network feature is in absolute units. Fix: make it relative, then retrain.
- It has only been trained in the simulator, never on real GPUs. On the Mac with real speeds, it **re-split the work ~5×/s** because real noise is bigger than anything the simulator showed it. It also can't see GPU memory. Fix: see the retraining plan in `vision/V2_agent_on_real_run.md`.

## Extra
`export_rl_sample.py` saves one practice round as a CSV (what the agent saw, did and earned each step): `results/rl_experience_sample.csv`.

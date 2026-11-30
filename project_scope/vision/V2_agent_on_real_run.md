# V2 — Retrain the Agent on Real Hardware (FIRST GOAL)

**Status:** ⏳ First goal · plan agreed 28 Nov 2026 · **Owner: not assigned yet** · reviewer: Claude

**Research-grade design (read this for the details):** `docs/superpowers/specs/2026-11-28-simulator-v3-research-grade.md`: provenance for every number, models fitted from real traces, validation against held-out real runs (L1–L4, pass marks fixed in advance), sensitivity analysis. Tasks S1–S8 are in `TEAM_PLAN.md`. Code by the team, reviewed by Claude (`REVIEW_POLICY.md`).

## Why
The RL agent (M4) only ever played the **simulator's** world: calm noise, guessed action costs, no GPU memory reading. On real hardware (Mac test, M11) it re-split the work ~5 times a second and couldn't see "about to run out of memory".

## Why not self-supervised (a neural network as the simulator)?
Too little data; the agent would find and exploit its mistakes; its numbers have no source; and it's weakest on rare events (crashes, out-of-memory), which matter most. Full reasons: `EVERYTHING_TO_KNOW.md` §9.

## Why not train directly on real GPUs?
RL needs hundreds of thousands of practice rounds. On real GPUs that's months of rental. So the normal way is:

**measure real hardware → make the simulator behave like it → retrain in the simulator → test on real hardware**

Top systems papers did exactly this:
- **Pensieve** (SIGCOMM 2017): a video-streaming RL agent trained in a simulator driven by **real network traces**.
- **Decima** (SIGCOMM 2019): a Spark scheduler trained in a simulator built from **real cluster runs**.

Their weak point is ours too: the simulator is only as good as its real traces.

## The 6 steps
| # | Step | Simple meaning | Code |
|---|---|---|---|
| 1 | **Collect real traces** | Run the live demo on real GPUs with a scripted schedule: crashes, slowdowns (attack levels 1–3), slow network, and deliberate random actions. Log speed, GPU memory, network time, action, and **how long each action really took**. | demo logs (`.jsonl`) + new fields + "explorer" run |
| 2 | **Fit the simulator** | From the logs: real speed **noise** per GPU, real slowdown per attack level, real out-of-memory point, real cost of evict / readmit / rebalance / restart, real network time. | new `fit_sim.py` → `calibration.json` |
| 3 | **Shake the numbers** (domain randomisation) | During training, pick each number from its **measured ± range**, so the agent can't depend on one exact value (Tobin et al., IROS 2017) | `scenarios.py` |
| 4 | **Upgrade what it sees, retrain** | Add **GPU memory pressure**; make network time **relative to compute** (fixes "won't evict on easy"). Retrain MaskablePPO, 3 seeds, keep-best. | `rl_agent.py` |
| 5 | **Test on real hardware** | Same fault scripts: RL vs rule vs no agent, ≥5 runs each, with confidence ranges. **RL only goes into the final demo if it beats the rule on real hardware.** | `demo/compare.py` |
| 6 | **Learn from real logs** (optional) | A small extra round from the real logs (offline RL / copying what worked). | later |

**Safety all the way:** if the agent is unsure, the MPC planner or simple rule decides (the shield we already have).

## Where
- **Mac first (dress rehearsal):** one node on the Mac GPU, two on the CPU. Build and debug steps 1–5 for free.
- **Then real GPUs:** H100 (you have access) and/or rented RTX 3090s. Train on traces from the hardware the demo will run on; if both, randomise across both.
- H100 notes: the GPU barely matters for RL training (the agent is tiny, the simulator runs on CPU). Many CPU cores matter, so use `SubprocVecEnv`. MIG can split one H100 into several different-sized GPUs: real mixed hardware. Only run the overload attack on GPUs given **only to us**.

## Cost (estimate, not measured)
The research-grade recordings (simulator v3 §10) need more time than the quick plan. Estimate it properly after the first GPU session. Claude's earlier guess ($10–20 on 4×3090) was **not looked up** and was for the quick plan only.

## Done when
On real hardware, across ≥5 runs per setup, the retrained agent gets more useful training done than the simple rule, and the weights stay identical on every GPU.

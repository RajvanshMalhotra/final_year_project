# M11 — GPU Overload Attack (demo)

**Status:** ✅ Built and tested on the Mac (28 Nov 2026) · ⏳ not yet run on RTX 3090s
**Files:** `demo/stressor.py` (new), changes in `demo/node.py`, `controller.py`, `cli.py`, `static/` · tests `tests_demo/test_stressor.py` + new tests in `test_node_local.py`, `test_cli.py`, `test_integration.py` · git branch `feat/gpu-attack` (not committed yet)

## What it is
An **"Overload GPU" button** in the live demo. One click starts a real attack on that machine's GPU, climbing towards a crash. The audience watches the agent defend the training run.

## How it works (simple)
1. A separate program (the **stressor**) starts on the same GPU as the training node.
2. It climbs: **level 1** keeps the GPU 50% busy → **level 2** 85% busy + fills memory to 80% → **level 3** 100% busy + memory up to the cap.
3. The training node now shares its GPU, so it **really** slows down. If memory runs out, the node **really** crashes (and restarts).
4. The **detector** sees the speed drop. The **RL agent** moves work away from that node, or kicks it out.
5. The web page shows the attack level, GPU memory and each agent decision.

## Safety (it's our own hardware)
- Memory cap: never above 97%. Default 92% on NVIDIA, 50% on the Mac (the Mac shares memory with everything else).
- Time limit: max 300 s.
- Stops on **Stop attack** or **Heal**, when its node dies, and above 85 °C (NVIDIA).

## How to run
- Rented 3090s: `python -m demo up --device cuda --no-emulate --model-size gpu` (one GPU per node, a bigger model)
- Mac: `python -m demo up --devices mac-m2=mps --no-emulate` (one node on the Apple GPU)
- Attack: the button, or `python -m demo attack <node>`

## Result on the Mac (same attack, agent on vs off)
| Agent | Training speed during the attack | Attacked node's share of work |
|---|---|---|
| RL agent | **78%** of normal | 15% → 7% (it moved work away) |
| No agent | 54% of normal | stays 15% |

Weights stayed identical on all machines.

## Known problems / next
- **Too many re-splits:** with real (noisy) speeds, the agent re-splits the work ~5 times a second, even with no attack. It needs a calmer rule (only re-split for a real change), or retraining on noisy speeds.
- **The agent can't see GPU memory:** it only sees speed and heartbeats, so it can't spot "about to run out of memory" early. Add memory pressure to what it sees, then retrain.
- On the Mac, level 3 didn't cause a crash (cap 50%). On a 3090 with a 92% cap, the "no agent → crash" story should show. Test it.
- The machine names (`mac-m2`, `win-gpu-0/1`) are from the laptop plan. Rename for the 3090 setup.

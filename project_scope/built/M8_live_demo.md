# M8 — Live Demo

**Status:** ✅ Done, running on one Mac (3 processes pretend to be 3 machines)
**Folder:** `final_year_project/demo/` (≈2,000 lines) · tests `tests_demo/` (56 tests) · git branch `feat/live-demo` (pushed)
**Design:** `final_year_project/docs/superpowers/specs/2026-10-28-live-cluster-demo-design.md`

## What it is
Real training you can watch. Three separate programs train a small language model together, averaging their updates over the network every step. Faults get injected, and our **trained RL agent** fixes the cluster live. A web page shows everything.

## The parts
| File | Simple meaning |
|---|---|
| `tinygpt.py` | A tiny GPT (0.83M parameters) trained on Tiny Shakespeare. The loss is real. |
| `node.py` | One training machine: trainer, shared AdamW, gloo all-reduce, heartbeats, speed emulator |
| `controller.py` | The boss (FastAPI): tracks nodes, starts new groups, injects faults, runs the agent, serves the web page |
| `state.py` | Cluster bookkeeping: who is in, who is out, stalls, evict/readmit, speeds |
| `agent_adapter.py` | Turns live measurements into what the RL agent expects, then turns its answer into real actions |
| `chaos.py` | Replays simulator fault scenarios on the live demo; grows the workload |
| `shares.py` | Splits the batch by speed |
| `config.py` | Every pretend value, with **where it came from** |
| `cli.py` | Terminal commands: `up`, `status`, `watch`, `crash`, `slow`, `net`, `heal`, `agent rl/rule/off`... |
| `compare.py` | Runs RL vs rule vs no agent for the same time and prints a table |
| `static/` | The web page: machine panels, speed traces, timeline, loss chart, buttons |

## Real vs pretend
- **Real:** separate processes, network sockets, gloo averaging, real crashes (process killed), recovery with checksums proving all copies stay identical.
- **Pretend:** speed differences, slowdowns, slow links (a node just waits longer).

## Result (5 minutes, hard faults)
| Who fixes faults | Training steps | Stalled | Machines at end |
|---|---|---|---|
| RL agent | 296 | 32 s | 1 |
| Simple rule | 326 | 39 s | 1 |
| Nobody | 24 | (stuck) | 3 |

Weights stayed identical across machines in every check.

⚠️ Honest notes: **the simple rule did more steps than RL here**, and the demo uses the **old RL model** (`models/v2_seed1.zip`, trained before the Mac numbers). One run each, no ± range.

## Next
Run it on real separate machines (`python -m demo up --no-spawn`).

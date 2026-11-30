# M3 — Agent Brain (detector + planner + copy-the-Oracle model)

**Status:** ✅ Done
**File:** `final_year_project/agent_brain.py` (1,055 lines) · tests `test_agent_brain.py`

## What it is
The first full agent. It runs one loop:

**detect → diagnose → shortlist → decide**

## The parts
| Part | Code | Simple meaning |
|---|---|---|
| Detector | `MachineDetector`, `ClusterDetector` | Watches each machine against **its own** normal speed. Labels it healthy, slow or crashed. |
| Detector check | `evaluate_detector()` | Measures how often the detector is right, and how fast it notices. |
| Planner (MPC) | `MPCFallback` | Tries each possible action a few steps ahead in its head and picks the best one. Safe and simple. |
| Features | `featurize()` | Turns the cluster state into numbers a model can read. |
| Decision model | `DecisionModel` | A small neural network (classifier) that picks an action, with a confidence score. |
| Training | `train_behavioral_cloning()`, `generate_oracle_data()` | Learns by **copying the Oracle**. DAgger = let the model play, then ask the Oracle what it should have done. |
| Hybrid | `HybridAgentPolicy` | Keeps only ≤3 sensible actions. If the model is **under 70% sure**, the planner decides instead. |

## Results (30 test scenarios, % of Oracle)
| Level | BC + DAgger hybrid | MPC only |
|---|---|---|
| easy | 97.4 | 97.5 |
| realistic | 91.7 | 90.9 |
| hard | 83.5 | 83.5 |
| chaos | 83.5 | 82.8 |

Decision time: about 0.4 ms.

## What we learned
It is fine when things are calm, but it doesn't beat the simple "act at once" rule. So we built the RL agent (M4).

# Milestone 1 Design — Goodput-Aware Fault-Recovery Agent for Mixed-GPU Training

**Date:** 2026-10-23 · **Milestone demo:** ~2026-10-30 (progress review, not final)
**Background:** literature gap map in `docs/research/2026-10-22-literature-gap-map.md`

## 1. Goal

**Full project:** an autonomous agent for distributed training on mixed GPUs. It detects crashes and slowdowns, diagnoses them, and picks recovery or speed actions to maximize **goodput per hour and per dollar** while keeping training correct.

**Headline claims** (gaps from the literature map):
- **G3+G4:** one decision engine for crashes *and* slowdowns, optimizing goodput/$.
- **G7:** per-device speed-ups (kernel/precision) decided *together with* load rebalancing.

**Novelties in M1** (from the novelty search in the literature map):
- **N1: Wait or act?** Duration-aware slowdown decisions. The policy sees *how long* a slowdown has lasted and chooses wait / prepare / rebalance / evict by expected goodput. "Prepare" starts an asynchronous checkpoint while undecided. Closest work: GREYHOUND, Guard, CCL-D; none estimate remaining duration online.
- **N2: Compensate instead of evict.** On a slowdown, switch the device's kernel/precision **and** rebalance shares in one online decision. Closest work: QSync, Poplar (both static).

**Milestone 1 shows by the review:**
1. A simulator of a mixed-GPU cluster with injected faults.
2. A per-device detector.
3. Two decision engines: an MPC controller and an RL policy.
4. A results table against baselines.
5. A small real DDP demo on one Mac.

## 2. Scope

**In scope**
- A Python simulator with time stepped by training iterations.
- Fault injection with ground-truth labels.
- Per-device baseline detection.
- Baseline policies, the MPC controller and the RL policy, all behind one policy interface.
- An eval harness.
- A 3-process `torch.distributed` (gloo) demo on the Mac with weighted batch shares.

**Out of scope for M1 (on the roadmap)**
- The real multi-laptop Wi-Fi cluster.
- 3B QLoRA training.
- Real per-device FlashAttention (simulated as speed multipliers in M1).
- The LLM comparison row.
- Calibrating the simulator against real traces (beyond a few measured numbers).
- The new parallelism method (phase 2).

## 3. Architecture

```
gfa/                      # "goodput fault agent"
  core/
    shares.py      # proportional batch shares + gradient weights (correctness)
    actions.py     # Action types shared by every policy
  sim/
    devices.py     # Device: type, base speed (samples/s), $/hr, kernel options, state
    faults.py      # Fault types + scheduled fault scenarios (ground truth)
    cluster.py     # SimCluster: advances one training step; rollback, checkpoint, restart
    env.py         # gymnasium.Env wrapper around SimCluster (for RL)
  detect/
    baseline.py    # per-device EWMA baseline + CUSUM change detector; heartbeat timeout
  policies/
    base.py        # Policy.decide(obs) -> Action
    simple.py      # DoNothing, AlwaysRestart, RebalanceOnly
    mpc.py         # cost-model MPC controller (also the RL fallback/shield)
    decision_model.py  # Jev-style scorer over the shortlist: imitation → PPO fine-tune, calibration, confidence rule
    shortlist.py   # diagnosis -> ≤3 allowed actions (mask) + automatic rules
    oracle.py      # knows the fault schedule -> upper bound
    threshold.py   # fixed "act after T seconds" rules (N1 baselines)
  tools/
    kernel_registry.py  # per-device-type kernel options: speed mult, precision, verified flag
    kernel_tool.py      # KernelTool interface: request(op, device_type) -> candidate | failure
                        #   M1: returns precomputed variants; later: kernel-writing LLM (N9)
  harness.py       # agent loop: observe -> detect -> policy -> shield -> execute -> log
  eval/
    metrics.py     # goodput/hr, goodput/$, time-to-recover, P/R, decision latency
    run.py         # scenario suite x policies x seeds -> results CSV + plots
  bridge/          # N10: cross-framework QLoRA bridge (MLX on Apple <-> PyTorch/CUDA)
    canonical.py   # LoraSpec + canonical names/layout: A [r,in], B [out,r], float32 numpy
    mlx_side.py    # MLX params <-> canonical (rename, transpose, scale <-> alpha/r)
    torch_side.py  # PEFT params <-> canonical (rename)
    flat.py        # dict <-> one flat buffer in canonical order (one all-reduce per step)
    sync.py        # weighted all-reduce: grad * (share/B), SUM over gloo on CPU
    optim.py       # framework-neutral AdamW on canonical master weights, identical on every node
demo/
  ddp_demo.py      # 3-process gloo DDP on Mac, weighted shares, injected slowdown
  bridge_demo.py   # stretch: 1 MLX process + 1 PyTorch process train a tiny LoRA model together on the Mac
tests/
```

### Heterogeneity covered in M1
| Dimension | Where it lives |
|---|---|
| Compute speed | `Device.base_speed` → speed-proportional shares |
| Memory | `Device.max_share` (max samples per step that fit in memory) → shares are speed-proportional **subject to caps** (water-filling) |
| Kernels / software | `Device.kernel_mults` (e.g. no FlashAttention on Apple) → `COMPENSATE` |
| Price | `Device.price_per_hour` → goodput/$ |
| "Normal" behaviour | per-device baselines in the detector |

Later: reliability (per-device failure rates, N3), numerics (MPS vs CUDA drift, N6), network links (N8), and heterogeneous *model* placement (sharding/pipelining → phase 2). Note: "evict and continue without rollback" holds for replicated DDP (QLoRA); with sharded weights a crash loses a shard, which is a phase-2 recovery problem.

### Simulation model (one tick = one training step)
- Each active device *i* has an effective speed `s_i = base_i × kernel_mult_i × fault_mult_i(t)`.
- Step time = `max_i(b_i / s_i) + comm(n_active, grad_bytes, bandwidth) + overhead`.
- **Crash:** the device leaves. The job stalls until it's detected (heartbeat timeout), then must restart or evict. Progress since the last checkpoint is lost.
- **Checkpoint:** costs `C` seconds and sets the rollback point. **Restart:** costs `R` seconds.
- **Goodput** = samples that survive rollback. **Cost** = Σ ($/hr × hours) over the devices being paid for.
- Fault types: `crash`, `slow_compute` (throttling), `slow_comm`, `memory_pressure`. Each has a start time, a duration (or permanent) and a severity.
- **Slowdown durations are heavy-tailed** (lognormal mixture of transient and persistent), shaped on GREYHOUND's report: <1 min to ~10 h, compute fail-slows averaging ~10 min. The transient fraction is a scenario parameter (N1).

### Shortlist first: few, high-probability actions (latency + accuracy principle)
Decision pipeline: **detect → diagnose → shortlist (≤3 actions) → decide.** The decision model only ever chooses among the shortlist for the diagnosed fault type; everything else is masked.

| Diagnosis | Shortlist (decision model picks one) |
|---|---|
| Crash (heartbeat lost) | `EVICT` (continue on survivors — in DDP every survivor holds the full model, so no rollback) · `WAIT` (for rejoin) |
| Slowdown: compute / thermal / memory | `WAIT` · `COMPENSATE` (kernel/precision switch + rebalance) · `EVICT` |
| Slowdown: network | `WAIT` · `EVICT` |

**Automatic rules (no decision needed):**
- Start an async checkpoint the moment any anomaly is detected (cheap insurance, replaces `PREPARE`).
- Re-admit a device once it's healthy again.
- Restart from checkpoint only if every replica is lost.

### Full action vocabulary (superset; the shortlist masks it down)
- `NOOP`
- `REBALANCE`: shares computed by formula, `b_i = B·s_i/Σs`
- `CHECKPOINT_NOW`
- `PREPARE`: start an async checkpoint without pausing; makes a later restart or evict cheaper (N1)
- `COMPENSATE(i, k)`: switch device *i* to kernel option *k* **and** rebalance in one action (N2)
- `EVICT(i)`
- `READMIT(i)`
- `RESTART`
- `SET_KERNEL(i, k)`

Invalid actions are masked: unsupported kernels, or evicting the last device.

**Correctness rule:** policies never change the global batch `B`. Shares and gradient weights `b_i/B` come from `core/shares.py`.

### Decision engines
- **MPC:** every `M` steps, score each valid action with the cost model's predicted goodput/$ over a horizon `H`, then pick the best.
- **Decision model (Jev-style, primary):** a small local network that scores **only the shortlisted actions** and outputs a calibrated probability for each. The idea comes from TypeSafe's Jev; ours is built and trained locally.
  - **Stage 1, imitation:** supervised training on oracle decisions from the simulator. Fast and reliable, and gives a working model even if RL struggles.
  - **Stage 2, RL fine-tune:** `MaskablePPO` starting from the imitation weights, rewarded by goodput.
  - **Calibration:** temperature scaling on a held-out set.
  - **Confidence rule:** if the top probability is below τ (default 0.7), MPC decides instead.
  - The real Jev is an optional comparison row later, if access is granted.
- **RL details** (stage 2), trained on randomized scenarios:
  - State: per-device speed ÷ its own baseline, trend, **seconds this slowdown has lasted (N1)**, alive flag, kernel, $/hr, share; plus steps since checkpoint, whether an async checkpoint is in flight, and budget.
  - Reward: `samples completed − samples lost to rollback − λ·$`.
  - **Shield:** fall back to MPC if RL's action scores much worse than MPC's best, if the state is out of distribution, or if RL errors.

## 4. Evals

| What | Metric | Compared against |
|---|---|---|
| Detection | precision, recall, detection delay; false alarms/hour | peer-comparison detector (G2) |
| Decisions | goodput/hr, goodput/$, time-to-recover, regret vs. oracle | DoNothing, AlwaysRestart, RebalanceOnly, MPC, RL, Oracle |
| Speed (G7) | goodput when kernel choice is co-decided vs. kernel-only vs. rebalance-only | ablation |
| **N1 wait-or-act** | goodput/$ as the transient fraction goes 0% → 100% | fixed "act after T s" rules (T = 10, 60, 300), MPC, RL, oracle |
| **N2 compensate** | goodput/$ and accuracy risk: evict vs. rebalance vs. compensate | ablation |
| Decision cost | p50/p99 decision latency | per policy |
| Correctness | unit test: weighted gradient = full-batch gradient; demo: loss curve vs. fault-free run | fault-free reference |
| RL health | learning curve; reward-hacking check (does it ever skip checkpoints?) | — |
| **Calibration** | reliability diagram; expected calibration error (ECE); % of decisions handed to MPC at τ | imitation-only vs. imitation+RL |

Every experiment is run over **≥5 seeds**, reporting the mean ± standard deviation.

## 5. Week plan

| Day | Build | Measure |
|---|---|---|
| 1 (today) | Environment setup; `core/shares.py`; `sim/devices.py`, `faults.py`, `cluster.py`; goodput accounting; `DoNothing`/`AlwaysRestart`/`RebalanceOnly` | Unit tests; **first plot: goodput over time for 3 baselines on 1 scenario** |
| 2 | `detect/baseline.py`, scenario suite with ground truth | Detector P/R/delay vs. peer comparison |
| 3 | `policies/mpc.py`, `oracle.py`, `threshold.py`, `tools/` (registry + stub), `harness.py`, `eval/run.py` | First results table; N1 curve for MPC vs. threshold rules |
| 4 | `policies/decision_model.py`: collect oracle labels → imitation training → calibration → confidence rule; then `sim/env.py` + PPO fine-tune | Accuracy vs. oracle, ECE, reliability diagram; learning curve; decision model vs. MPC |
| 5 | `demo/ddp_demo.py` (3 gloo processes, weighted shares, injected slowdown → rebalance) | Loss curve vs. fault-free run; step time before/after |
| 6 | Full sweep, plots, G7 ablation | Final M1 results table |
| 7 | Slides: gap map → design → results → roadmap; rehearse the demo | — |

**If time runs short:** PPO fine-tuning is the riskiest part. The imitation-trained decision model plus MPC fallback is a complete agent on its own; if PPO isn't helping by day 5, report it as preliminary.

## 6. Tech choices
- Python 3.11 in a fresh conda env, for gymnasium / Stable-Baselines3 compatibility.
- numpy, pandas, matplotlib, pytest.
- gymnasium, stable-baselines3, sb3-contrib.
- torch (MPS/CPU; gloo backend for the demo).
- The simulator is plain Python + numpy (no SimPy needed with step-based ticks).

## 7. Roadmap after M1
1. Real 3-laptop Wi-Fi cluster; calibrate the simulator from real traces; consumer-laptop fault dataset.
2. Real per-device kernels (SDPA/FlashAttention-2 on NVIDIA, MPS fallback).
3. **3B QLoRA on all 3 laptops (N10: cross-framework heterogeneous data parallelism):**
   - Mac runs **MLX** 4-bit QLoRA; Windows laptops run **PyTorch + bitsandbytes** NF4 QLoRA.
   - Same base model, same LoRA config. Only LoRA gradients are exchanged, through a small communication shim (MLX → numpy → torch CPU gloo all-reduce), with parameter-name/shape mapping (MLX `lora_a [in,r]` ↔ PEFT `lora_A [r,in]`).
   - Mac gets a small, memory-capped share. Different 4-bit schemes mean slightly different base weights, so correctness is measured as loss-curve agreement within tolerance, plus periodic adapter re-sync.
   - No existing framework for one training job across Apple + NVIDIA was found in our searches (MLX distributed is Apple-only; bitsandbytes MPS support is experimental).
   - Fallback if the Mac can't fit 3B: 1B on all 3 laptops.
4. **N9: kernel-writing LLM behind `KernelTool`** — a slow loop (minutes) beside the fast RL loop (milliseconds):
   - The agent requests a kernel; the LLM generates candidates.
   - **Verification gate:** compile, check against the reference on randomized inputs, run anti-reward-hacking checks, benchmark.
   - Passing kernels enter the registry, which unmasks new `COMPENSATE` options.
   - Start from an open model (KForge-style prompting, Kevin/KernelLLM-class models); fine-tuning is a stretch.
5. **N6:** silent-data-corruption detection that tolerates honest cross-device numeric drift.
6. **N7:** loss spikes as wait-or-act events. **N8:** bandwidth-adaptive accumulation/compression. **N3:** risk-aware checkpointing. **N4:** goodput per joule.
7. LLM comparison row; size-generalizing policy (N5).
8. Phase 2: the new parallelism method.

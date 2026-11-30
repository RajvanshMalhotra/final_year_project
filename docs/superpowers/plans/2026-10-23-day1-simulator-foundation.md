# Day 1 — Simulator Foundation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A tested simulator of synchronous data-parallel training on 3 mixed devices, with injected crashes and slowdowns, three baseline policies, an agent loop, metrics, and the first result: a goodput-over-time plot.

**Architecture:** Plain-Python, step-based simulator. One `advance()` call runs one training step: step time = slowest device's compute + all-reduce time; a dead participant makes the job hang. Every policy picks from one shared `Action` vocabulary. The global batch is never changed by a policy: batch shares come from one formula in `core/shares.py`. `harness.run_episode` drives observe → decide → act → advance and records the decision latency.

**Tech Stack:** Python 3.11 (conda env `gfa`), numpy, pandas, matplotlib, pytest, torch (only for the gradient-correctness test in this plan).

**Spec:** `docs/superpowers/specs/2026-10-23-milestone1-design.md`

**This is Plan 1 of 4 for Milestone 1:**
- **Plan 1 (this plan): Day 1 foundation.**
- Plan 2: per-device detector + scenario suite (heavy-tailed slowdown durations, N1 threshold baselines).
- Plan 3: shortlist + MPC + oracle + Jev-style decision model.
- Plan 4: real 3-process gloo DDP demo + full sweep.

## Global Constraints

- Python 3.11 in the conda env `gfa`; run every command as `conda run -n gfa ...` from the project root `/Users/rajvanshmalhotra/btech_final_year_project`.
- Policies never change the global batch `B`. Shares come only from `gfa.core.shares.proportional_shares`, and the participants' shares always sum to `B`.
- Policies act only through `gfa.core.actions.Action`.
- Device speeds and prices in `default_devices()` are **placeholder assumptions** until measured on the real laptops; say so in their docstring.
- No hosted LLM or API calls anywhere in the product.
- Charts use the validated categorical slots `#2a78d6`, `#eb6834`, `#1baf7a` in that fixed order. Text uses text colors (`#0b0b0b`, `#52514e`), never series colors. Every chart with ≥2 series has a legend **and** direct line-end labels, plus a CSV table.

## Review Focus

1. **Every participating device crashed:** `advance()` and `RESTART` must not raise; the job stays hung with zero progress. (Task 3)
2. **Evicting the last active device:** `ValueError`, cluster state unchanged; `RebalanceOnly` never attempts it. (Tasks 3, 4)
3. **A crashed device comes back:** its heartbeat resumes and `READMIT` is allowed; readmitting a still-crashed device is rejected. (Task 3)
4. **Awkward batch splits** (`B` not divisible by device count, zero-speed devices): shares still sum to exactly `B`, and zero-speed devices get 0. (Task 1)
5. **Two clusters built from the same device list must not share mutable state** (eviction or a kernel switch in one must not leak into the next experiment). (Task 3)

---

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml`, `.gitignore` | Package + test config |
| `gfa/core/shares.py` | Proportional batch shares and gradient weights (correctness) |
| `gfa/core/actions.py` | `ActionKind`, `Action` — the shared action vocabulary |
| `gfa/sim/devices.py` | `Device` + `default_devices()` (placeholder speeds/prices) |
| `gfa/sim/faults.py` | `FaultKind`, `Fault`, `Scenario` (ground-truth fault schedule) |
| `gfa/sim/cluster.py` | `SimConfig`, `DeviceObs`, `Observation`, `SimCluster` |
| `gfa/policies/base.py` | `Policy` protocol |
| `gfa/policies/simple.py` | `DoNothing`, `AlwaysRestart`, `RebalanceOnly` |
| `gfa/harness.py` | `EpisodeResult`, `run_episode` |
| `gfa/eval/metrics.py` | `Summary`, `summarize` |
| `gfa/experiments/day1.py` | Day-1 scenario, run, plot, CSV |

---

### Task 1: Project setup + batch shares with a proven-correct gradient

**Files:**
- Create: `.gitignore`, `pyproject.toml`, `gfa/__init__.py`, `gfa/core/__init__.py`, `gfa/core/shares.py`
- Test: `tests/core/test_shares.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `proportional_shares(global_batch: int, speeds: Sequence[float]) -> list[int]`
  - `gradient_weights(shares: Sequence[int]) -> list[float]`

- [ ] **Step 1: Initialise git and the conda env**

```bash
cd /Users/rajvanshmalhotra/btech_final_year_project
git init
conda create -y -n gfa python=3.11
```

- [ ] **Step 2: Write `.gitignore` and `pyproject.toml`**

`.gitignore`:
```
__pycache__/
*.egg-info/
.pytest_cache/
results/
```

`pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "gfa"
version = "0.1.0"
description = "Goodput-aware fault-recovery agent for mixed-GPU training"
requires-python = ">=3.11,<3.12"
dependencies = ["numpy>=1.26", "pandas>=2.1", "matplotlib>=3.8"]

[project.optional-dependencies]
dev = ["pytest>=8", "torch>=2.4"]

[tool.setuptools.packages.find]
include = ["gfa*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

`gfa/__init__.py`:
```python
"""gfa: goodput-aware fault-recovery agent for mixed-GPU training."""
```

`gfa/core/__init__.py`: empty file.

- [ ] **Step 3: Install**

Run: `conda run -n gfa pip install -e ".[dev]"`
Expected: ends with `Successfully installed ... gfa-0.1.0 ...`

- [ ] **Step 4: Write the failing tests**

`tests/core/test_shares.py`:
```python
import pytest
import torch

from gfa.core.shares import gradient_weights, proportional_shares


def test_shares_proportional_to_speed():
    assert proportional_shares(48, [3, 2, 1]) == [24, 16, 8]


def test_shares_always_sum_to_global_batch():
    shares = proportional_shares(7, [1, 1, 1])
    assert sum(shares) == 7
    assert sorted(shares) == [2, 2, 3]


def test_zero_speed_device_gets_zero_share():
    assert proportional_shares(10, [1.0, 0.0, 1.0]) == [5, 0, 5]


def test_all_zero_speeds_rejected():
    with pytest.raises(ValueError):
        proportional_shares(10, [0.0, 0.0])


def test_negative_speed_rejected():
    with pytest.raises(ValueError):
        proportional_shares(10, [1.0, -1.0])


def test_gradient_weights_are_share_fractions():
    assert gradient_weights([24, 16, 8]) == pytest.approx([0.5, 1 / 3, 1 / 6])


def test_gradient_weights_reject_empty_batch():
    with pytest.raises(ValueError):
        gradient_weights([0, 0])


def test_weighted_gradient_equals_full_batch_gradient():
    """The correctness guarantee: unequal shares + weights == one machine on the whole batch."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 1)
    x = torch.randn(48, 4)
    y = torch.randn(48, 1)
    loss_fn = torch.nn.MSELoss()  # mean over the samples it sees

    def grad_of(xb, yb):
        model.zero_grad()
        loss_fn(model(xb), yb).backward()
        return torch.cat([p.grad.flatten().clone() for p in model.parameters()])

    full = grad_of(x, y)
    shares = proportional_shares(48, [3, 2, 1])
    chunks = torch.split(torch.arange(48), shares)
    local = [grad_of(x[idx], y[idx]) for idx in chunks]

    weighted = sum(w * g for w, g in zip(gradient_weights(shares), local))
    naive_average = sum(local) / len(local)

    assert torch.allclose(weighted, full, atol=1e-6)
    assert not torch.allclose(naive_average, full, atol=1e-3)
```

- [ ] **Step 5: Run tests to verify they fail**

Run: `conda run -n gfa python -m pytest tests/core/test_shares.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'gfa.core.shares'`

- [ ] **Step 6: Implement**

`gfa/core/shares.py`:
```python
"""Batch shares for mixed-speed devices, and the gradient weights that keep training exact.

Device i processes b_i = B * s_i / sum(s) samples, so all devices finish together.
Its mean-loss gradient must then be weighted by b_i / B (not 1/n) so the combined
gradient equals the gradient of the whole batch B on one machine.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def proportional_shares(global_batch: int, speeds: Sequence[float]) -> list[int]:
    """Split global_batch in proportion to speeds; the result sums to exactly global_batch.

    Rounding uses largest remainders, so a zero-speed device never receives a sample.
    """
    if global_batch < 0:
        raise ValueError("global_batch must be non-negative")
    s = np.asarray(speeds, dtype=float)
    if (s < 0).any():
        raise ValueError("speeds must be non-negative")
    total = s.sum()
    if total <= 0:
        raise ValueError("at least one device needs a positive speed")
    raw = global_batch * s / total
    shares = np.floor(raw).astype(int)
    remainder = global_batch - int(shares.sum())
    order = np.argsort(-(raw - shares), kind="stable")
    shares[order[:remainder]] += 1
    return [int(b) for b in shares]


def gradient_weights(shares: Sequence[int]) -> list[float]:
    """Weight for each device's mean-loss gradient: b_i / B."""
    total = sum(shares)
    if total <= 0:
        raise ValueError("shares must contain at least one sample")
    return [b / total for b in shares]
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `conda run -n gfa python -m pytest tests/core/test_shares.py -v`
Expected: 8 passed

- [ ] **Step 8: Commit**

```bash
git add .gitignore pyproject.toml gfa tests docs
git commit -m "feat: project setup and proportional batch shares with exact gradient weights" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Actions, devices and faults

**Files:**
- Create: `gfa/core/actions.py`, `gfa/sim/__init__.py`, `gfa/sim/devices.py`, `gfa/sim/faults.py`
- Test: `tests/core/test_actions.py`, `tests/sim/test_devices.py`, `tests/sim/test_faults.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `ActionKind` (str Enum): `WAIT, REBALANCE, COMPENSATE, EVICT, READMIT, RESTART, CHECKPOINT`
  - `Action(kind: ActionKind, device: str | None = None, kernel: str | None = None)`, frozen; `.describe() -> str` (e.g. `"evict:mac_m2"`, `"restart"`)
  - `Device(name, kind, base_speed, price_per_hour, kernel_mults={"default": 1.0}, kernel="default", active=True)`; `.healthy_speed() -> float`; `.speed(fault_mult: float = 1.0) -> float`
  - `default_devices() -> list[Device]`: `mac_m2` (40/s, $0.05/h, kernels default/fp16), `rtx3050` (90/s, $0.10/h, default/fp16/flash), `rtx4060` (140/s, $0.15/h, default/fp16/flash)
  - `FaultKind` (str Enum): `CRASH, SLOW_COMPUTE, SLOW_COMM, MEMORY_PRESSURE`
  - `Fault(kind, device, start, duration=math.inf, severity=1.0)`, frozen; `.active_at(t) -> bool` on the half-open window `[start, start + duration)`
  - `Scenario(faults: list[Fault])`; `.crashed(device, t) -> bool`; `.compute_mult(device, t) -> float`; `.comm_mult(t) -> float`

- [ ] **Step 1: Write the failing tests**

`tests/core/test_actions.py`:
```python
import pytest

from gfa.core.actions import Action, ActionKind


def test_device_actions_require_a_device():
    for kind in (ActionKind.EVICT, ActionKind.READMIT, ActionKind.COMPENSATE):
        with pytest.raises(ValueError):
            Action(kind)


def test_compensate_requires_a_kernel():
    with pytest.raises(ValueError):
        Action(ActionKind.COMPENSATE, device="rtx4060")


def test_describe():
    assert Action(ActionKind.RESTART).describe() == "restart"
    assert Action(ActionKind.EVICT, device="mac_m2").describe() == "evict:mac_m2"
    assert (
        Action(ActionKind.COMPENSATE, device="rtx4060", kernel="flash").describe()
        == "compensate:rtx4060:flash"
    )
```

`tests/sim/test_devices.py`:
```python
import pytest

from gfa.sim.devices import Device, default_devices


def test_healthy_speed_uses_current_kernel():
    d = Device("x", "gpu", base_speed=100.0, price_per_hour=0.1, kernel_mults={"default": 1.0, "flash": 2.0})
    assert d.healthy_speed() == 100.0
    d.kernel = "flash"
    assert d.healthy_speed() == 200.0
    assert d.speed(0.5) == 100.0


def test_unknown_kernel_rejected():
    with pytest.raises(ValueError):
        Device("x", "gpu", base_speed=100.0, price_per_hour=0.1, kernel="nope")


def test_nonpositive_speed_rejected():
    with pytest.raises(ValueError):
        Device("x", "gpu", base_speed=0.0, price_per_hour=0.1)


def test_default_devices_are_three_distinct_devices():
    devices = default_devices()
    assert [d.name for d in devices] == ["mac_m2", "rtx3050", "rtx4060"]
    assert "flash" not in devices[0].kernel_mults  # no FlashAttention on Apple GPUs
```

`tests/sim/test_faults.py`:
```python
import math

import pytest

from gfa.sim.faults import Fault, FaultKind, Scenario


def test_fault_window_is_half_open():
    f = Fault(FaultKind.SLOW_COMPUTE, "a", start=10.0, duration=5.0, severity=0.5)
    assert not f.active_at(9.99)
    assert f.active_at(10.0)
    assert f.active_at(14.99)
    assert not f.active_at(15.0)


def test_compute_mult_multiplies_overlapping_slowdowns_on_one_device():
    s = Scenario([
        Fault(FaultKind.SLOW_COMPUTE, "a", start=0.0, severity=0.5),
        Fault(FaultKind.MEMORY_PRESSURE, "a", start=0.0, severity=0.5),
    ])
    assert s.compute_mult("a", 1.0) == pytest.approx(0.25)
    assert s.compute_mult("b", 1.0) == 1.0


def test_comm_mult_takes_the_worst_active_network_fault():
    s = Scenario([
        Fault(FaultKind.SLOW_COMM, "a", start=0.0, duration=10.0, severity=2.0),
        Fault(FaultKind.SLOW_COMM, "b", start=5.0, duration=10.0, severity=3.0),
    ])
    assert s.comm_mult(1.0) == 2.0
    assert s.comm_mult(6.0) == 3.0
    assert s.comm_mult(20.0) == 1.0


def test_crashed_only_inside_crash_window():
    s = Scenario([Fault(FaultKind.CRASH, "a", start=5.0, duration=5.0)])
    assert not s.crashed("a", 4.0)
    assert s.crashed("a", 5.0)
    assert not s.crashed("a", 10.0)
    assert not s.crashed("b", 6.0)


def test_permanent_by_default():
    assert Fault(FaultKind.CRASH, "a", start=0.0).active_at(1e9)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kind=FaultKind.SLOW_COMPUTE, severity=0.0),
        dict(kind=FaultKind.SLOW_COMPUTE, severity=1.5),
        dict(kind=FaultKind.SLOW_COMM, severity=0.5),
        dict(kind=FaultKind.CRASH, duration=0.0),
        dict(kind=FaultKind.CRASH, duration=math.nan),
    ],
)
def test_invalid_faults_rejected(kwargs):
    with pytest.raises(ValueError):
        Fault(device="a", start=0.0, **kwargs)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `conda run -n gfa python -m pytest tests/core/test_actions.py tests/sim -v`
Expected: collection errors `ModuleNotFoundError: No module named 'gfa.core.actions'` / `'gfa.sim'`

- [ ] **Step 3: Implement**

`gfa/core/actions.py`:
```python
"""The one action vocabulary shared by every policy (baselines, MPC, decision model)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ActionKind(str, Enum):
    WAIT = "wait"
    REBALANCE = "rebalance"
    COMPENSATE = "compensate"  # switch a device's kernel/precision, then rebalance
    EVICT = "evict"
    READMIT = "readmit"
    RESTART = "restart"
    CHECKPOINT = "checkpoint"


_NEEDS_DEVICE = {ActionKind.COMPENSATE, ActionKind.EVICT, ActionKind.READMIT}


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    device: str | None = None
    kernel: str | None = None

    def __post_init__(self) -> None:
        if self.kind in _NEEDS_DEVICE and not self.device:
            raise ValueError(f"{self.kind.value} needs a device")
        if self.kind is ActionKind.COMPENSATE and not self.kernel:
            raise ValueError("compensate needs a kernel")

    def describe(self) -> str:
        return ":".join(p for p in (self.kind.value, self.device, self.kernel) if p)
```

`gfa/sim/__init__.py`: empty file.

`gfa/sim/devices.py`:
```python
"""Simulated devices.

Speeds (samples/s) and prices ($/h) in default_devices() are placeholder
assumptions until measured on the real laptops.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Device:
    name: str
    kind: str
    base_speed: float  # samples/s when healthy, "default" kernel
    price_per_hour: float
    kernel_mults: dict[str, float] = field(default_factory=lambda: {"default": 1.0})
    kernel: str = "default"
    active: bool = True  # participating in training (False = evicted)

    def __post_init__(self) -> None:
        if self.base_speed <= 0:
            raise ValueError("base_speed must be positive")
        if self.price_per_hour < 0:
            raise ValueError("price_per_hour must be non-negative")
        if self.kernel not in self.kernel_mults:
            raise ValueError(f"unknown kernel {self.kernel!r} for {self.name}")

    def healthy_speed(self) -> float:
        return self.base_speed * self.kernel_mults[self.kernel]

    def speed(self, fault_mult: float = 1.0) -> float:
        return self.healthy_speed() * fault_mult


def default_devices() -> list[Device]:
    """The 3-laptop cluster. Placeholder numbers; replace with measurements."""
    nvidia_kernels = {"default": 1.0, "fp16": 1.6, "flash": 1.9}
    return [
        Device("mac_m2", "apple_m2", 40.0, 0.05, {"default": 1.0, "fp16": 1.3}),
        Device("rtx3050", "nvidia_rtx3050_laptop", 90.0, 0.10, dict(nvidia_kernels)),
        Device("rtx4060", "nvidia_rtx4060_laptop", 140.0, 0.15, dict(nvidia_kernels)),
    ]
```

`gfa/sim/faults.py`:
```python
"""Ground-truth fault schedules. Every fault is active on the half-open window [start, start + duration)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class FaultKind(str, Enum):
    CRASH = "crash"
    SLOW_COMPUTE = "slow_compute"  # e.g. thermal throttling, unplugged charger
    SLOW_COMM = "slow_comm"  # e.g. Wi-Fi interference; slows every all-reduce
    MEMORY_PRESSURE = "memory_pressure"  # e.g. swapping


_COMPUTE_KINDS = {FaultKind.SLOW_COMPUTE, FaultKind.MEMORY_PRESSURE}


@dataclass(frozen=True)
class Fault:
    kind: FaultKind
    device: str
    start: float
    duration: float = math.inf
    severity: float = 1.0  # compute kinds: speed multiplier in (0, 1]; SLOW_COMM: comm-time multiplier >= 1

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("start must be >= 0")
        if not self.duration > 0:
            raise ValueError("duration must be > 0")
        if self.kind in _COMPUTE_KINDS and not 0 < self.severity <= 1:
            raise ValueError("compute slowdown severity must be in (0, 1]")
        if self.kind is FaultKind.SLOW_COMM and self.severity < 1:
            raise ValueError("comm slowdown severity must be >= 1")

    def active_at(self, t: float) -> bool:
        return self.start <= t < self.start + self.duration


@dataclass
class Scenario:
    faults: list[Fault] = field(default_factory=list)

    def _active(self, t: float, kinds: set[FaultKind], device: str | None = None) -> list[Fault]:
        return [
            f for f in self.faults
            if f.kind in kinds and f.active_at(t) and (device is None or f.device == device)
        ]

    def crashed(self, device: str, t: float) -> bool:
        return bool(self._active(t, {FaultKind.CRASH}, device))

    def compute_mult(self, device: str, t: float) -> float:
        return math.prod(f.severity for f in self._active(t, _COMPUTE_KINDS, device))

    def comm_mult(self, t: float) -> float:
        return max((f.severity for f in self._active(t, {FaultKind.SLOW_COMM})), default=1.0)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `conda run -n gfa python -m pytest tests -v`
Expected: all passed (8 from Task 1 + 3 + 4 + 10 = 25 passed)

- [ ] **Step 5: Commit**

```bash
git add gfa tests
git commit -m "feat: action vocabulary, simulated devices and fault schedules" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: The cluster simulator

**Files:**
- Create: `gfa/sim/cluster.py`
- Test: `tests/sim/test_cluster.py`

**Interfaces:**
- Consumes: `proportional_shares` (Task 1); `Action`, `ActionKind`, `Device`, `Scenario` (Task 2).
- Produces:
  - `SimConfig` (frozen): `global_batch=96, grad_bytes=10e6, bandwidth_bytes_per_s=25e6, comm_latency_s=0.005, checkpoint_every_steps=200, checkpoint_cost_s=3.0, restart_cost_s=60.0, reconfigure_cost_s=5.0, rebalance_cost_s=0.5, hang_tick_s=1.0`
  - `DeviceObs` (frozen): `name, active, heartbeat_age_s, profiled_speed, observed_speed: float | None, share, kernel, price_per_hour`
  - `Observation` (frozen): `t, step, hung, devices: tuple[DeviceObs, ...]`
  - `SimCluster(devices: list[Device], scenario: Scenario, config: SimConfig | None = None)` with:
    - attributes `t, step, last_checkpoint_step, lost_samples, cost_dollars, hung, shares: dict[str, int], devices: dict[str, Device]`
    - property `goodput_samples -> int`
    - methods `advance() -> None`, `apply(action: Action) -> None` (raises `ValueError` on invalid actions without changing state), `observe() -> Observation`

- [ ] **Step 1: Write the failing tests**

`tests/sim/test_cluster.py`:
```python
import math

import pytest

from gfa.core.actions import Action, ActionKind
from gfa.sim.cluster import SimCluster, SimConfig
from gfa.sim.devices import default_devices
from gfa.sim.faults import Fault, FaultKind, Scenario

COMM_3 = 0.005 + 2 * (2 / 3) * 10e6 / 25e6  # all-reduce time with 3 participants


def make(faults=(), **config):
    return SimCluster(default_devices(), Scenario(list(faults)), SimConfig(**config))


def by_name(cluster):
    return {d.name: d for d in cluster.observe().devices}


def step_time(cluster):
    t0 = cluster.t
    cluster.advance()
    return cluster.t - t0


def test_healthy_step_time_is_slowest_compute_plus_comm():
    c = make()
    speeds = {d.name: d.base_speed for d in default_devices()}
    compute = max(c.shares[n] / speeds[n] for n in c.shares)
    assert step_time(c) == pytest.approx(compute + COMM_3)
    assert c.goodput_samples == 96
    assert sum(c.shares.values()) == 96


def test_periodic_checkpoint_sets_rollback_point_and_costs_time():
    c = make(checkpoint_every_steps=2)
    c.advance()
    assert step_time(c) > 3.0  # step + 3 s checkpoint
    assert c.last_checkpoint_step == 2


def test_slowdown_increases_step_time_and_rebalance_recovers_it():
    slow = Fault(FaultKind.SLOW_COMPUTE, "rtx4060", start=0.0, severity=0.4)
    c = make([slow])
    slow_step = step_time(c)
    c.apply(Action(ActionKind.REBALANCE))
    assert step_time(c) < slow_step
    assert sum(c.shares.values()) == 96


def test_crash_hangs_job_until_dead_device_is_evicted_without_rollback():
    c = make([Fault(FaultKind.CRASH, "mac_m2", start=0.0)])
    for _ in range(12):
        c.advance()
    assert c.hung and c.step == 0
    obs = by_name(c)
    assert obs["mac_m2"].heartbeat_age_s >= 10.0
    assert obs["rtx4060"].heartbeat_age_s == 0.0
    c.apply(Action(ActionKind.EVICT, device="mac_m2"))
    c.advance()
    assert not c.hung and c.step == 1 and c.lost_samples == 0
    assert c.shares["mac_m2"] == 0


def test_restart_rolls_back_to_last_checkpoint():
    c = make(checkpoint_every_steps=3)
    for _ in range(5):
        c.advance()
    assert (c.last_checkpoint_step, c.step) == (3, 5)
    t = c.t
    c.apply(Action(ActionKind.RESTART))
    assert c.step == 3
    assert c.lost_samples == 2 * 96
    assert c.t == pytest.approx(t + 60.0)


def test_cannot_evict_last_active_device_and_state_is_unchanged():
    c = make()
    c.apply(Action(ActionKind.EVICT, device="mac_m2"))
    c.apply(Action(ActionKind.EVICT, device="rtx3050"))
    before = (c.t, dict(c.shares))
    with pytest.raises(ValueError):
        c.apply(Action(ActionKind.EVICT, device="rtx4060"))
    assert (c.t, c.shares) == before
    assert c.devices["rtx4060"].active


def test_crashed_device_that_comes_back_can_be_readmitted():
    c = make([Fault(FaultKind.CRASH, "mac_m2", start=0.0, duration=5.0)])
    c.apply(Action(ActionKind.EVICT, device="mac_m2"))
    while c.t < 6.0:
        c.advance()
    assert by_name(c)["mac_m2"].heartbeat_age_s == 0.0
    c.apply(Action(ActionKind.READMIT, device="mac_m2"))
    assert c.devices["mac_m2"].active and c.shares["mac_m2"] > 0


def test_readmitting_a_crashed_device_is_rejected():
    c = make([Fault(FaultKind.CRASH, "mac_m2", start=0.0)])
    c.apply(Action(ActionKind.EVICT, device="mac_m2"))
    with pytest.raises(ValueError):
        c.apply(Action(ActionKind.READMIT, device="mac_m2"))


def test_all_devices_crashed_hangs_without_raising():
    c = make([Fault(FaultKind.CRASH, n, start=0.0) for n in ("mac_m2", "rtx3050", "rtx4060")])
    c.advance()
    c.apply(Action(ActionKind.RESTART))
    c.advance()
    assert c.hung and c.step == 0


def test_cost_accrues_only_for_active_devices():
    c = make()
    c.apply(Action(ActionKind.EVICT, device="mac_m2"))
    cost0, t0 = c.cost_dollars, c.t
    c.advance()
    assert c.cost_dollars - cost0 == pytest.approx((0.10 + 0.15) * (c.t - t0) / 3600)


def test_compensate_switches_kernel_and_speeds_up_slow_device():
    c = make([Fault(FaultKind.SLOW_COMPUTE, "rtx4060", start=0.0, severity=0.4)])
    before = step_time(c)
    c.apply(Action(ActionKind.COMPENSATE, device="rtx4060", kernel="flash"))
    assert c.devices["rtx4060"].kernel == "flash"
    assert step_time(c) < before


def test_compensate_with_unsupported_kernel_rejected():
    c = make()
    with pytest.raises(ValueError):
        c.apply(Action(ActionKind.COMPENSATE, device="mac_m2", kernel="flash"))


def test_unknown_device_rejected():
    with pytest.raises(ValueError):
        make().apply(Action(ActionKind.EVICT, device="tpu"))


def test_duplicate_device_names_rejected():
    d = default_devices()[0]
    with pytest.raises(ValueError):
        SimCluster([d, d], Scenario([]))


def test_clusters_do_not_share_device_state():
    devices = default_devices()
    first = SimCluster(devices, Scenario([]))
    first.apply(Action(ActionKind.EVICT, device="mac_m2"))
    first.apply(Action(ActionKind.COMPENSATE, device="rtx4060", kernel="flash"))
    second = SimCluster(devices, Scenario([]))
    assert second.devices["mac_m2"].active
    assert second.devices["rtx4060"].kernel == "default"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `conda run -n gfa python -m pytest tests/sim/test_cluster.py -v`
Expected: collection error `ModuleNotFoundError: No module named 'gfa.sim.cluster'`

- [ ] **Step 3: Implement**

`gfa/sim/cluster.py`:
```python
"""Step-based simulator of synchronous data-parallel training on mixed devices.

One advance() = one training step: every participant computes its share, then
all of them all-reduce gradients. Step time = slowest participant + comm time.
If any participant is crashed, the all-reduce never completes and the job hangs
(time passes, no progress). Fault state is sampled at the start of each step.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from gfa.core.actions import Action, ActionKind
from gfa.core.shares import proportional_shares
from gfa.sim.devices import Device
from gfa.sim.faults import Scenario


@dataclass(frozen=True)
class SimConfig:
    global_batch: int = 96
    grad_bytes: float = 10e6  # LoRA-size gradients
    bandwidth_bytes_per_s: float = 25e6  # ~200 Mbit/s Wi-Fi
    comm_latency_s: float = 0.005
    checkpoint_every_steps: int = 200
    checkpoint_cost_s: float = 3.0
    restart_cost_s: float = 60.0
    reconfigure_cost_s: float = 5.0  # evict / readmit
    rebalance_cost_s: float = 0.5
    hang_tick_s: float = 1.0


@dataclass(frozen=True)
class DeviceObs:
    name: str
    active: bool
    heartbeat_age_s: float
    profiled_speed: float  # healthy speed with the current kernel
    observed_speed: float | None  # share / compute time on the last completed step
    share: int
    kernel: str
    price_per_hour: float


@dataclass(frozen=True)
class Observation:
    t: float
    step: int
    hung: bool
    devices: tuple[DeviceObs, ...]


class SimCluster:
    def __init__(self, devices: list[Device], scenario: Scenario, config: SimConfig | None = None) -> None:
        if not devices:
            raise ValueError("need at least one device")
        names = [d.name for d in devices]
        if len(set(names)) != len(names):
            raise ValueError("device names must be unique")
        self.config = config or SimConfig()
        self.scenario = scenario
        self.devices: dict[str, Device] = {d.name: replace(d) for d in devices}  # own copies
        self.t = 0.0
        self.step = 0
        self.last_checkpoint_step = 0
        self.lost_samples = 0
        self.cost_dollars = 0.0
        self.hung = False
        self.last_heartbeat = {n: 0.0 for n in names}
        self.observed_speed: dict[str, float | None] = {n: None for n in names}
        self.shares = {n: 0 for n in names}
        self._resplit(healthy=True)  # startup profiling on healthy speeds

    @property
    def goodput_samples(self) -> int:
        return self.step * self.config.global_batch

    # ---- internals -------------------------------------------------------

    def _device(self, name: str | None) -> Device:
        if name not in self.devices:
            raise ValueError(f"unknown device {name!r}")
        return self.devices[name]

    def _alive(self, name: str) -> bool:
        return not self.scenario.crashed(name, self.t)

    def _participants(self) -> list[str]:
        return [n for n, d in self.devices.items() if d.active]

    def _current_speed(self, name: str) -> float:
        if not self._alive(name):
            return 0.0
        return self.devices[name].speed(self.scenario.compute_mult(name, self.t))

    def _resplit(self, healthy: bool = False) -> None:
        names = self._participants()
        if healthy:
            speeds = [self.devices[n].healthy_speed() for n in names]
        else:
            speeds = [self._current_speed(n) for n in names]
        if sum(speeds) <= 0:  # every participant is dead: keep shares, job stays hung
            return
        self.shares = {n: 0 for n in self.devices}
        self.shares.update(zip(names, proportional_shares(self.config.global_batch, speeds)))

    def _elapse(self, seconds: float) -> None:
        price = sum(d.price_per_hour for d in self.devices.values() if d.active)
        self.cost_dollars += price * seconds / 3600
        self.t += seconds
        for n in self.devices:
            if self._alive(n):
                self.last_heartbeat[n] = self.t

    def _checkpoint(self) -> None:
        self._elapse(self.config.checkpoint_cost_s)
        self.last_checkpoint_step = self.step

    # ---- public API ------------------------------------------------------

    def advance(self) -> None:
        cfg = self.config
        names = self._participants()
        if not names or any(not self._alive(n) for n in names):
            self.hung = True
            self._elapse(cfg.hang_tick_s)
            return
        self.hung = False
        assert sum(self.shares[n] for n in names) == cfg.global_batch
        compute: dict[str, float] = {}
        for n in names:
            if self.shares[n] > 0:
                compute[n] = self.shares[n] / self._current_speed(n)
        k = len(names)
        comm = 0.0
        if k > 1:
            ring = 2 * (k - 1) / k * cfg.grad_bytes / cfg.bandwidth_bytes_per_s
            comm = (cfg.comm_latency_s + ring) * self.scenario.comm_mult(self.t)
        for n, seconds in compute.items():
            self.observed_speed[n] = self.shares[n] / seconds
        self._elapse(max(compute.values()) + comm)
        self.step += 1
        if self.step - self.last_checkpoint_step >= cfg.checkpoint_every_steps:
            self._checkpoint()

    def apply(self, action: Action) -> None:
        cfg = self.config
        kind = action.kind
        if kind is ActionKind.WAIT:
            return
        if kind is ActionKind.REBALANCE:
            self._elapse(cfg.rebalance_cost_s)
            self._resplit()
        elif kind is ActionKind.CHECKPOINT:
            self._checkpoint()
        elif kind is ActionKind.EVICT:
            device = self._device(action.device)
            if not device.active:
                raise ValueError(f"{device.name} is already evicted")
            if len(self._participants()) == 1:
                raise ValueError("cannot evict the last active device")
            device.active = False
            self._elapse(cfg.reconfigure_cost_s)
            self._resplit()
        elif kind is ActionKind.READMIT:
            device = self._device(action.device)
            if device.active:
                raise ValueError(f"{device.name} is already active")
            if not self._alive(device.name):
                raise ValueError(f"{device.name} is crashed and cannot be readmitted")
            device.active = True
            self.observed_speed[device.name] = None
            self._elapse(cfg.reconfigure_cost_s)
            self._resplit()
        elif kind is ActionKind.COMPENSATE:
            device = self._device(action.device)
            if action.kernel not in device.kernel_mults:
                raise ValueError(f"{device.name} does not support kernel {action.kernel!r}")
            device.kernel = action.kernel
            self.observed_speed[device.name] = None
            self._elapse(cfg.rebalance_cost_s)
            self._resplit()
        elif kind is ActionKind.RESTART:
            self._elapse(cfg.restart_cost_s)
            self.lost_samples += (self.step - self.last_checkpoint_step) * cfg.global_batch
            self.step = self.last_checkpoint_step
            alive = [n for n in self.devices if self._alive(n)]
            if alive:  # relaunch on whatever is alive; if nothing is, stay hung
                for n, d in self.devices.items():
                    d.active = n in alive
            self._resplit()

    def observe(self) -> Observation:
        devices = tuple(
            DeviceObs(
                name=n,
                active=d.active,
                heartbeat_age_s=self.t - self.last_heartbeat[n],
                profiled_speed=d.healthy_speed(),
                observed_speed=self.observed_speed[n],
                share=self.shares[n],
                kernel=d.kernel,
                price_per_hour=d.price_per_hour,
            )
            for n, d in self.devices.items()
        )
        return Observation(t=self.t, step=self.step, hung=self.hung, devices=devices)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `conda run -n gfa python -m pytest tests -v`
Expected: all passed (25 + 15 = 40 passed)

- [ ] **Step 5: Commit**

```bash
git add gfa/sim/cluster.py tests/sim/test_cluster.py
git commit -m "feat: step-based mixed-device training simulator with crash, slowdown and recovery actions" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Baseline policies, agent loop and metrics

**Files:**
- Create: `gfa/policies/__init__.py`, `gfa/policies/base.py`, `gfa/policies/simple.py`, `gfa/harness.py`, `gfa/eval/__init__.py`, `gfa/eval/metrics.py`
- Test: `tests/policies/test_simple.py`, `tests/test_harness.py`, `tests/eval/test_metrics.py`

**Interfaces:**
- Consumes: `SimCluster`, `Observation`, `DeviceObs` (Task 3); `Action`, `ActionKind` (Task 2).
- Produces:
  - `Policy` protocol: attribute `name: str`, method `decide(obs: Observation) -> Action`
  - `DoNothing()`; `AlwaysRestart(heartbeat_timeout_s=10.0, slow_ratio=0.7, cooldown_s=120.0)`; `RebalanceOnly(heartbeat_timeout_s=10.0, imbalance_ratio=1.1)` — names `"do_nothing"`, `"always_restart"`, `"rebalance_only"`
  - `EpisodeResult(policy, goodput_samples, lost_samples, cost_dollars, duration_s, timeline: list[dict], actions: list[tuple[float, str]], decision_latencies_s: list[float])`. Each `timeline` entry is `{"t", "goodput_samples", "cost_dollars"}`; each action is `(obs.t, action.describe())`.
  - `run_episode(cluster: SimCluster, policy: Policy, duration_s: float) -> EpisodeResult`
  - `Summary(policy, goodput_samples, goodput_per_hour, goodput_per_dollar, lost_samples, cost_dollars, decision_p50_us, decision_p99_us)`; `summarize(result: EpisodeResult) -> Summary`

- [ ] **Step 1: Write the failing tests**

`tests/policies/test_simple.py`:
```python
from gfa.harness import run_episode
from gfa.policies.simple import AlwaysRestart, DoNothing, RebalanceOnly
from gfa.sim.cluster import SimCluster
from gfa.sim.devices import default_devices
from gfa.sim.faults import Fault, FaultKind, Scenario


def crash_at_100():
    return Scenario([Fault(FaultKind.CRASH, "mac_m2", start=100.0)])


def persistent_slowdown_at_50():
    return Scenario([Fault(FaultKind.SLOW_COMPUTE, "rtx4060", start=50.0, severity=0.4)])


def run(policy, scenario, duration=600.0):
    return run_episode(SimCluster(default_devices(), scenario), policy, duration)


def test_do_nothing_stalls_forever_after_permanent_crash():
    r = run(DoNothing(), crash_at_100())
    frozen = [p for p in r.timeline if p["t"] <= 102.0][-1]["goodput_samples"]
    assert r.goodput_samples == frozen
    assert r.actions == []


def test_rebalance_only_evicts_dead_device_and_keeps_training():
    r = run(RebalanceOnly(), crash_at_100())
    assert [a for _, a in r.actions] == ["evict:mac_m2"]
    assert r.lost_samples == 0
    assert r.goodput_samples > run(DoNothing(), crash_at_100()).goodput_samples


def test_always_restart_restarts_once_crash_is_detected():
    r = run(AlwaysRestart(), crash_at_100())
    restarts = [t for t, a in r.actions if a == "restart"]
    assert restarts and restarts[0] >= 109.0  # needs a 10 s heartbeat timeout first
    assert r.lost_samples > 0


def test_rebalance_only_rebalances_once_for_a_persistent_slowdown():
    r = run(RebalanceOnly(), persistent_slowdown_at_50())
    assert [a for _, a in r.actions] == ["rebalance"]
    assert r.goodput_samples > run(DoNothing(), persistent_slowdown_at_50()).goodput_samples


def test_rebalance_only_never_evicts_the_last_device():
    devices = default_devices()[:1]
    scenario = Scenario([Fault(FaultKind.CRASH, "mac_m2", start=10.0)])
    r = run_episode(SimCluster(devices, scenario), RebalanceOnly(), 60.0)
    assert r.actions == []
```

`tests/test_harness.py`:
```python
from gfa.harness import run_episode
from gfa.policies.simple import DoNothing
from gfa.sim.cluster import SimCluster
from gfa.sim.devices import default_devices
from gfa.sim.faults import Scenario


def test_harness_records_one_latency_per_decision_and_stops_at_duration():
    r = run_episode(SimCluster(default_devices(), Scenario([])), DoNothing(), 30.0)
    assert len(r.decision_latencies_s) == len(r.timeline) > 0
    assert r.duration_s >= 30.0
    assert r.timeline[-1]["t"] == r.duration_s
    assert r.policy == "do_nothing"
```

`tests/eval/test_metrics.py`:
```python
import math

import pytest

from gfa.eval.metrics import summarize
from gfa.harness import EpisodeResult


def result(**overrides):
    fields = dict(
        policy="p", goodput_samples=7200, lost_samples=0, cost_dollars=2.0, duration_s=1800.0,
        timeline=[], actions=[], decision_latencies_s=[1e-6, 2e-6, 3e-6],
    )
    fields.update(overrides)
    return EpisodeResult(**fields)


def test_summarize_computes_rates_and_latency_percentiles():
    s = summarize(result())
    assert s.goodput_per_hour == pytest.approx(14400.0)
    assert s.goodput_per_dollar == pytest.approx(3600.0)
    assert s.decision_p50_us == pytest.approx(2.0)


def test_zero_cost_gives_nan_per_dollar():
    assert math.isnan(summarize(result(cost_dollars=0.0)).goodput_per_dollar)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `conda run -n gfa python -m pytest tests/policies tests/test_harness.py tests/eval -v`
Expected: collection errors `ModuleNotFoundError: No module named 'gfa.harness'` / `'gfa.policies'` / `'gfa.eval'`

- [ ] **Step 3: Implement**

`gfa/policies/__init__.py`: empty file. `gfa/eval/__init__.py`: empty file.

`gfa/policies/base.py`:
```python
from __future__ import annotations

from typing import Protocol

from gfa.core.actions import Action
from gfa.sim.cluster import Observation


class Policy(Protocol):
    name: str

    def decide(self, obs: Observation) -> Action: ...
```

`gfa/policies/simple.py`:
```python
"""Naive baselines every smarter policy must beat."""
from __future__ import annotations

import math

from gfa.core.actions import Action, ActionKind
from gfa.sim.cluster import Observation

WAIT = Action(ActionKind.WAIT)


def dead_participants(obs: Observation, heartbeat_timeout_s: float) -> list[str]:
    return [d.name for d in obs.devices if d.active and d.heartbeat_age_s >= heartbeat_timeout_s]


class DoNothing:
    """Never intervenes: a crash hangs the job until the device comes back."""

    name = "do_nothing"

    def decide(self, obs: Observation) -> Action:
        return WAIT


class AlwaysRestart:
    """Today's common practice: on any anomaly, restart from the last checkpoint."""

    name = "always_restart"

    def __init__(self, heartbeat_timeout_s: float = 10.0, slow_ratio: float = 0.7, cooldown_s: float = 120.0) -> None:
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.slow_ratio = slow_ratio
        self.cooldown_s = cooldown_s
        self._last_restart_t = -math.inf

    def decide(self, obs: Observation) -> Action:
        if obs.t - self._last_restart_t < self.cooldown_s:
            return WAIT
        slow = any(
            d.active and d.observed_speed is not None and d.observed_speed < self.slow_ratio * d.profiled_speed
            for d in obs.devices
        )
        if dead_participants(obs, self.heartbeat_timeout_s) or slow:
            self._last_restart_t = obs.t
            return Action(ActionKind.RESTART)
        return WAIT


class RebalanceOnly:
    """Evict dead devices, readmit recovered ones, rebalance shares on imbalance. No kernels, no waiting logic."""

    name = "rebalance_only"

    def __init__(self, heartbeat_timeout_s: float = 10.0, imbalance_ratio: float = 1.1) -> None:
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.imbalance_ratio = imbalance_ratio

    def decide(self, obs: Observation) -> Action:
        active = [d for d in obs.devices if d.active]
        dead = dead_participants(obs, self.heartbeat_timeout_s)
        if dead:
            return Action(ActionKind.EVICT, device=dead[0]) if len(active) > 1 else WAIT
        for d in obs.devices:
            if not d.active and d.heartbeat_age_s < self.heartbeat_timeout_s:
                return Action(ActionKind.READMIT, device=d.name)
        times = [d.share / d.observed_speed for d in active if d.share > 0 and d.observed_speed]
        if len(times) >= 2 and max(times) > self.imbalance_ratio * min(times):
            return Action(ActionKind.REBALANCE)
        return WAIT
```

`gfa/harness.py`:
```python
"""Agent loop: observe -> decide -> act -> advance, timing every decision."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from gfa.core.actions import ActionKind
from gfa.policies.base import Policy
from gfa.sim.cluster import SimCluster


@dataclass
class EpisodeResult:
    policy: str
    goodput_samples: int
    lost_samples: int
    cost_dollars: float
    duration_s: float
    timeline: list[dict] = field(default_factory=list)
    actions: list[tuple[float, str]] = field(default_factory=list)
    decision_latencies_s: list[float] = field(default_factory=list)


def run_episode(cluster: SimCluster, policy: Policy, duration_s: float) -> EpisodeResult:
    timeline: list[dict] = []
    actions: list[tuple[float, str]] = []
    latencies: list[float] = []
    while cluster.t < duration_s:
        obs = cluster.observe()
        started = time.perf_counter()
        action = policy.decide(obs)
        latencies.append(time.perf_counter() - started)
        if action.kind is not ActionKind.WAIT:
            actions.append((obs.t, action.describe()))
            cluster.apply(action)
        cluster.advance()
        timeline.append(
            {"t": cluster.t, "goodput_samples": cluster.goodput_samples, "cost_dollars": cluster.cost_dollars}
        )
    return EpisodeResult(
        policy=policy.name,
        goodput_samples=cluster.goodput_samples,
        lost_samples=cluster.lost_samples,
        cost_dollars=cluster.cost_dollars,
        duration_s=cluster.t,
        timeline=timeline,
        actions=actions,
        decision_latencies_s=latencies,
    )
```

`gfa/eval/metrics.py`:
```python
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gfa.harness import EpisodeResult


@dataclass(frozen=True)
class Summary:
    policy: str
    goodput_samples: int
    goodput_per_hour: float
    goodput_per_dollar: float
    lost_samples: int
    cost_dollars: float
    decision_p50_us: float
    decision_p99_us: float


def summarize(r: EpisodeResult) -> Summary:
    hours = r.duration_s / 3600
    latencies_us = np.asarray(r.decision_latencies_s) * 1e6
    has_latency = latencies_us.size > 0
    return Summary(
        policy=r.policy,
        goodput_samples=r.goodput_samples,
        goodput_per_hour=r.goodput_samples / hours if hours > 0 else math.nan,
        goodput_per_dollar=r.goodput_samples / r.cost_dollars if r.cost_dollars > 0 else math.nan,
        lost_samples=r.lost_samples,
        cost_dollars=r.cost_dollars,
        decision_p50_us=float(np.percentile(latencies_us, 50)) if has_latency else math.nan,
        decision_p99_us=float(np.percentile(latencies_us, 99)) if has_latency else math.nan,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `conda run -n gfa python -m pytest tests -v`
Expected: all passed (40 + 5 + 1 + 2 = 48 passed)

- [ ] **Step 5: Commit**

```bash
git add gfa tests
git commit -m "feat: baseline policies, agent loop with decision latency, and goodput metrics" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Day-1 experiment — the first result

**Files:**
- Create: `gfa/experiments/__init__.py`, `gfa/experiments/day1.py`
- Test: `tests/experiments/test_day1.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `day1_scenario() -> Scenario`: rtx4060 throttled to 40% from 10–30 min, then mac_m2 crashes permanently at 40 min
  - `run_day1(duration_s: float = 3600.0) -> tuple[list[EpisodeResult], list[Summary]]`
  - `plot_goodput(results: list[EpisodeResult], path: Path) -> None`
  - `main()`, which writes `results/day1_goodput.png` and `results/day1_summary.csv`

- [ ] **Step 1: Write the failing tests**

`tests/experiments/test_day1.py`:
```python
from gfa.experiments.day1 import plot_goodput, run_day1


def test_rebalance_only_beats_both_naive_baselines():
    _, summaries = run_day1()
    by = {s.policy: s for s in summaries}
    assert by["rebalance_only"].goodput_samples > by["always_restart"].goodput_samples
    assert by["rebalance_only"].goodput_samples > by["do_nothing"].goodput_samples
    assert by["rebalance_only"].lost_samples == 0


def test_plot_is_written(tmp_path):
    results, _ = run_day1(duration_s=300.0)
    path = tmp_path / "plot.png"
    plot_goodput(results, path)
    assert path.stat().st_size > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `conda run -n gfa python -m pytest tests/experiments -v`
Expected: collection error `ModuleNotFoundError: No module named 'gfa.experiments'`

- [ ] **Step 3: Implement**

`gfa/experiments/__init__.py`: empty file.

`gfa/experiments/day1.py`:
```python
"""Day 1: three baseline policies on one scenario — a slowdown, then a permanent crash.

Run: conda run -n gfa python -m gfa.experiments.day1
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from gfa.eval.metrics import Summary, summarize
from gfa.harness import EpisodeResult, run_episode
from gfa.policies.simple import AlwaysRestart, DoNothing, RebalanceOnly
from gfa.sim.cluster import SimCluster
from gfa.sim.devices import default_devices
from gfa.sim.faults import Fault, FaultKind, Scenario

SLOWDOWN = Fault(FaultKind.SLOW_COMPUTE, "rtx4060", start=600.0, duration=1200.0, severity=0.4)
CRASH = Fault(FaultKind.CRASH, "mac_m2", start=2400.0)
POLICIES = (DoNothing, AlwaysRestart, RebalanceOnly)

# Validated categorical slots 1-3 (light mode), fixed order: one per policy.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
TEXT_PRIMARY, TEXT_SECONDARY = "#0b0b0b", "#52514e"
SURFACE, GRID = "#fcfcfb", "#e6e5e0"


def day1_scenario() -> Scenario:
    return Scenario([SLOWDOWN, CRASH])


def run_day1(duration_s: float = 3600.0) -> tuple[list[EpisodeResult], list[Summary]]:
    results = [
        run_episode(SimCluster(default_devices(), day1_scenario()), policy(), duration_s)
        for policy in POLICIES
    ]
    return results, [summarize(r) for r in results]


def plot_goodput(results: list[EpisodeResult], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for r, color in zip(results, SERIES_COLORS):
        xs = [p["t"] / 60 for p in r.timeline]
        ys = [p["goodput_samples"] / 1000 for p in r.timeline]
        ax.plot(xs, ys, color=color, linewidth=2, label=r.policy)
        ax.annotate(  # direct label at the line end, in text ink
            r.policy, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
            color=TEXT_SECONDARY, fontsize=9, va="center",
        )
    ax.set_xlim(0, max(r.duration_s for r in results) / 60 * 1.18)  # room for end labels
    ax.set_ylim(bottom=0)
    y_text = ax.get_ylim()[1] * 0.02
    ax.axvspan(SLOWDOWN.start / 60, (SLOWDOWN.start + SLOWDOWN.duration) / 60,
               color=TEXT_SECONDARY, alpha=0.08, linewidth=0)
    ax.text(SLOWDOWN.start / 60 + 0.5, y_text, "rtx4060 throttled to 40%",
            color=TEXT_SECONDARY, fontsize=9, va="bottom")
    ax.axvline(CRASH.start / 60, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax.text(CRASH.start / 60 + 0.5, y_text, "mac_m2 crashes", color=TEXT_SECONDARY, fontsize=9, va="bottom")
    ax.set_title("Goodput under a slowdown, then a crash (simulated, 3 devices)",
                 color=TEXT_PRIMARY, loc="left")
    ax.set_xlabel("time (minutes)", color=TEXT_SECONDARY)
    ax.set_ylabel("goodput (thousand samples)", color=TEXT_SECONDARY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.legend(frameon=False, loc="upper left", labelcolor=TEXT_PRIMARY)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    results, summaries = run_day1()
    out = Path("results")
    plot_goodput(results, out / "day1_goodput.png")
    table = pd.DataFrame([asdict(s) for s in summaries])
    table.to_csv(out / "day1_summary.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    for r in results:
        print(f"{r.policy}: {len(r.actions)} actions, first ones: {[a for _, a in r.actions][:6]}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `conda run -n gfa python -m pytest tests -v`
Expected: all passed (48 + 2 = 50 passed)

- [ ] **Step 5: Run the experiment and look at the result**

Run: `conda run -n gfa python -m gfa.experiments.day1`
Expected:
- A table with 3 rows. `rebalance_only` has the highest `goodput_samples` and `lost_samples == 0`; `do_nothing` stops growing after minute 40.
- `always_restart` shows repeated `restart` actions during the slowdown (the restart loop: restarting can't fix a slow GPU).
- `results/day1_goodput.png` exists.

Open the PNG and check for: line-end labels not colliding, the shaded slowdown band at 10–30 min, the dashed crash line at 40 min, and a legend that doesn't cover any line.

- [ ] **Step 6: Commit**

```bash
git add gfa/experiments tests/experiments
git commit -m "feat: day-1 experiment comparing baseline policies on a slowdown + crash scenario" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

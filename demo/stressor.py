"""
GPU overload attack for the demo: a separate process that hogs one GPU's compute and memory,
climbing towards a crash, so the audience can watch the agent defend the training run.

    python -m demo.stressor --device cuda --ramp 20 --max-s 90 --mem-cap 0.92
    python -m demo.stressor --device mps --level 2 --mem-cap 0.4           (Mac: shared memory, keep low)

Levels (compute duty cycle, target fraction of GPU memory in use):
  1  compute hog    the training process now shares the GPU, so its steps really slow down
  2  memory squeeze fill memory to 80%: little room left for the trainer
  3  near crash     everything, memory up to the cap: without help the trainer runs out of memory

Safety, because this runs on our own hardware: a hard memory cap (never above 97%), a time limit,
stop on SIGTERM, stop when its parent (the node) dies, and stop above a GPU temperature (NVIDIA).
Prints one JSON line about twice a second; the node forwards them to the controller.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from typing import List, Optional, Tuple

import torch

LEVELS = {1: (0.5, 0.0), 2: (0.85, 0.80), 3: (1.0, 0.92)}   # level -> (compute duty, memory target)
MAX_CAP = 0.97
PERIOD_S = 0.1          # duty cycle period: busy for duty * PERIOD_S, then sleep the rest
CHUNK_BYTES = 256 * 2**20
REPORT_S = 0.5
MATMUL_N = {"cuda": 4096, "mps": 2048, "cpu": 256}


def level_at(t: float, level: Optional[int], ramp_s: float) -> int:
    """Fixed level, or ramp: 1 for the first ramp_s seconds, then 2, then 3."""
    if level:
        return level
    return min(3, 1 + int(t // ramp_s))


def bytes_to_add(used: int, total: int, target: float, cap: float, chunk: int) -> int:
    """How much more to allocate now: up to min(target, cap) of total, at most one chunk."""
    goal = min(target, cap, MAX_CAP) * total
    return int(max(0, min(chunk, goal - used)))


class Device:
    """Memory numbers and synchronisation for one device type."""

    def __init__(self, kind: str, cpu_budget_mb: int) -> None:
        self.kind = kind
        self.dev = torch.device(kind)
        self.own = 0                         # bytes this process allocated
        self.cpu_total = cpu_budget_mb * 2**20
        self.nvml = None
        if kind == "cuda":
            try:
                import pynvml
                pynvml.nvmlInit()
                idx = torch.cuda.current_device()
                self.nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(idx))
            except Exception:
                self.nvml = None

    def memory(self) -> Tuple[int, int]:
        """(used, total) bytes. CUDA: the whole GPU, other processes included (the trainer too)."""
        if self.kind == "cuda":
            free, total = torch.cuda.mem_get_info()
            return total - free, total
        if self.kind == "mps":
            return torch.mps.driver_allocated_memory(), torch.mps.recommended_max_memory()
        return self.own, self.cpu_total

    def sync(self) -> None:
        if self.kind == "cuda":
            torch.cuda.synchronize()
        elif self.kind == "mps":
            torch.mps.synchronize()

    def release_cache(self) -> None:
        if self.kind == "cuda":
            torch.cuda.empty_cache()
        elif self.kind == "mps":
            torch.mps.empty_cache()

    def temperature(self) -> Optional[float]:
        if not self.nvml:
            return None
        try:
            pynvml, h = self.nvml
            return float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            return None


def emit(**kw) -> None:
    print(json.dumps({"type": "attack_status", **kw}), flush=True)


def run(a: argparse.Namespace) -> str:
    d = Device(a.device, a.cpu_budget_mb)
    dtype = torch.float16 if a.device == "cuda" else torch.float32
    n = MATMUL_N[a.device]
    x = torch.randn(n, n, device=d.dev, dtype=dtype)
    y = torch.randn(n, n, device=d.dev, dtype=dtype)
    hoard: List[torch.Tensor] = []
    parent = os.getppid()
    stop = {"why": None}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("why", "stopped by user"))
    t0 = last_report = time.time()
    mem_full = False
    while not stop["why"]:
        now = time.time()
        t = now - t0
        if t >= a.max_s:
            return "time limit"
        if os.getppid() != parent:
            return "parent gone"
        temp = d.temperature()
        if temp is not None and temp >= a.temp_limit:
            return f"GPU too hot ({temp:.0f} C)"
        lvl = level_at(t, a.level, a.ramp)
        duty, target = LEVELS[lvl]
        # memory: grow towards the target, one chunk per period
        used, total = d.memory()
        add = 0 if mem_full else bytes_to_add(used, total, target, a.mem_cap, CHUNK_BYTES)
        if add >= 2**20:
            try:
                hoard.append(torch.empty(add // 4, dtype=torch.float32, device=d.dev).fill_(1.0))
                d.own += add
                d.sync()
                if d.memory()[0] > min(a.mem_cap, MAX_CAP) * total:   # pooled allocators overshoot
                    hoard.pop()
                    d.own -= add
                    d.release_cache()
                    mem_full = True
            except (RuntimeError, MemoryError):          # the GPU is full: hold what we have
                d.release_cache()
                mem_full = True
        # compute: matmuls for duty * PERIOD_S, then rest
        busy_until = time.time() + duty * PERIOD_S
        while time.time() < busy_until:
            x = (x @ y) * (1.0 / n)                     # keeps values bounded
            d.sync()
        rest = PERIOD_S * (1 - duty) - (time.time() - busy_until)
        if rest > 0:
            time.sleep(rest)
        if time.time() - last_report >= REPORT_S:
            used, total = d.memory()
            emit(level=lvl, duty=duty, t=round(t, 1), mem_frac=round(used / total, 3) if total else None,
                 mem_gb=round(used / 2**30, 2), held_gb=round(d.own / 2**30, 2), temp=temp, mem_full=mem_full)
            last_report = time.time()
    return stop["why"]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    g = p.add_mutually_exclusive_group()
    g.add_argument("--level", type=int, choices=[1, 2, 3], help="fixed level")
    g.add_argument("--ramp", type=float, default=20.0, help="seconds per level when ramping (default)")
    p.add_argument("--max-s", type=float, default=90.0, help="stop after this many seconds")
    p.add_argument("--mem-cap", type=float, default=0.92, help="never fill more than this fraction")
    p.add_argument("--temp-limit", type=float, default=85.0, help="stop at this GPU temperature (C)")
    p.add_argument("--cpu-budget-mb", type=int, default=256, help="--device cpu (tests): pretend memory size")
    a = p.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        emit(stopped="no CUDA GPU here")
        sys.exit(1)
    if a.device == "mps" and not torch.backends.mps.is_available():
        emit(stopped="no Apple GPU here")
        sys.exit(1)
    emit(stopped=run(a))


if __name__ == "__main__":
    main()

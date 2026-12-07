"""SCOOBY MFU mode for the live demo (7 Dec): runs the kernel agent's end-to-end pipeline on a GPU machine and streams
its stages to the controller, or replays a recorded run.

Live: `SCOOBY_MFU_CMD` (default: the HPC wrapper) runs `python -m kernel_agent.mfu_demo` on a machine with an NVIDIA
GPU, the kernel model and the kernel-agent code; every `EVENT {json}` line it prints becomes one stage on the page:
train with PyTorch -> profile -> the slow op becomes a task -> the kernel model writes Triton kernels -> the checker
verifies them -> the fastest verified kernel is hot-swapped into training -> step time before / after.
Every live run is saved under demo/recordings/ and can be replayed without a GPU (for example if the network fails
during a presentation). Nothing is ever invented: replay only plays back a recorded real run.

The measured end-to-end speed-up then replaces the simulator's assumed 1.25x in the cluster agent's "lighter mode"
(compensate), which is the point where SCOOBY's two agents meet.
"""
from __future__ import annotations

import asyncio
import glob
import json
import os
import shlex
import time
from typing import Callable, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.path.join(HERE, "recordings")
DEFAULT_CMD = os.environ.get(
    "SCOOBY_MFU_CMD",
    "{hssh} 'bash /dev/shm/scooby/mfudemo.sh'")
HSSH = os.environ.get("SCOOBY_HSSH", os.path.expanduser("~/btech_final_year_project/scooby_hssh.sh"))


class MfuRunner:
    def __init__(self, on_result: Callable[[dict], None]):
        self.on_result = on_result
        self.reset()

    def reset(self) -> None:
        self.status = "idle"                       # idle | live | replay | done | failed
        self.source = ""
        self.events: List[dict] = []
        self.task: Optional[asyncio.Task] = None
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.started = 0.0

    def snapshot(self) -> dict:
        ev = self.events
        last = lambda k: next((e for e in reversed(ev) if e.get("event") == k), None)
        steps = [e for e in ev if e.get("event") == "train_step" and e.get("phase") in ("before", "after")]
        return {
            "status": self.status, "source": self.source,
            "phase": (last("phase") or {}).get("title", ""),
            "start": last("start"), "profile": last("profile"), "task": last("task"),
            "tries": [e for e in ev if e.get("event") == "kernel_try"],
            "verified": last("verified"), "swap_check": last("swap_check"), "result": last("result"),
            "steps": [{"phase": e["phase"], "ms": e["step_ms"], "loss": e["loss"]} for e in steps][-200:],
            "recordings": sorted(os.path.basename(p) for p in glob.glob(os.path.join(REC_DIR, "*.jsonl")))[-10:],
        }

    def _add(self, e: dict, rec=None) -> None:
        self.events.append(e)
        if rec:
            rec.write(json.dumps(e) + "\n"); rec.flush()
        if e.get("event") == "result" and e.get("ok"):
            self.on_result(e)

    async def start_live(self) -> None:
        if self.status in ("live", "replay"):
            return
        self.reset()
        self.status, self.source, self.started = "live", "live run on the GPU machine", time.time()
        os.makedirs(REC_DIR, exist_ok=True)
        rec_path = os.path.join(REC_DIR, time.strftime("mfu_%Y%m%d_%H%M%S.jsonl"))
        cmd = DEFAULT_CMD.format(hssh=shlex.quote(HSSH))

        async def run():
            with open(rec_path, "w") as rec:
                try:
                    self.proc = await asyncio.create_subprocess_shell(cmd, stdout=asyncio.subprocess.PIPE,
                                                                      stderr=asyncio.subprocess.DEVNULL)
                    async for raw in self.proc.stdout:
                        line = raw.decode(errors="replace").strip()
                        if line.startswith("EVENT "):
                            try:
                                self._add(json.loads(line[6:]), rec)
                            except json.JSONDecodeError:
                                pass
                    await self.proc.wait()
                    self.status = "done" if any(e.get("event") == "result" for e in self.events) else "failed"
                except Exception as ex:                       # network / ssh failure: say so on the page
                    self._add({"event": "result", "ok": False, "reason": f"live run failed: {ex}"}, rec)
                    self.status = "failed"
            if not self.events:
                os.remove(rec_path)
        self.task = asyncio.create_task(run())

    async def start_replay(self, name: Optional[str], speed: float = 4.0) -> None:
        if self.status in ("live", "replay"):
            return
        files = sorted(glob.glob(os.path.join(REC_DIR, "*.jsonl")))
        path = os.path.join(REC_DIR, name) if name else (files[-1] if files else None)
        if not path or not os.path.exists(path):
            self.status, self.source = "failed", "no recorded run yet: run MFU mode live once"
            return
        evs = [json.loads(l) for l in open(path) if l.strip()]
        self.reset()
        self.status, self.source = "replay", f"replay of {os.path.basename(path)} (recorded real run, {speed:g}x speed)"

        async def play():
            t0 = evs[0].get("t", 0)
            last = t0
            for e in evs:
                await asyncio.sleep(max(0.0, min(3.0, (e.get("t", last) - last) / speed)))
                last = e.get("t", last)
                self._add(e)
            self.status = "done"
        self.task = asyncio.create_task(play())

    async def stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
        if self.task:
            self.task.cancel()
        self.status = "idle"

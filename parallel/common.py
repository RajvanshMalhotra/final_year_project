"""
Shared setup for every parallelism script: same model, data, settings, optimizer and
result format. A method only changes HOW the work is split, never WHAT is trained.

Run any method:   torchrun --nproc_per_node=2 -m parallel.ddp --steps 30
CPU uses gloo; with CUDA one GPU per process and nccl.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import time

import torch
import torch.distributed as dist

from demo.tinygpt import TinyGPT, batch_for_step, checksum, encode, load_text

ROOT = pathlib.Path(__file__).resolve().parent.parent


def parse_args(extra=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32, help="GLOBAL batch (sequences)")
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(ROOT / "results" / "W2"))
    if extra:
        extra(ap)
    return ap.parse_args()


class Context:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.rank = int(os.environ.get("RANK", 0))
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        local = int(os.environ.get("LOCAL_RANK", 0))
        if args.device == "cuda":
            torch.cuda.set_device(local)
            self.device = torch.device("cuda", local)
        else:
            self.device = torch.device(args.device)
        if self.world > 1:
            dist.init_process_group("nccl" if self.device.type == "cuda" else "gloo")
        # rank 0 downloads the text first so ranks never read a half-written file
        if self.rank == 0:
            text = load_text()
        self.barrier()
        if self.rank != 0:
            text = load_text()
        self.data = encode(text)

    def barrier(self) -> None:
        if self.world > 1:
            dist.barrier()

    def model(self) -> TinyGPT:
        a = self.args
        torch.manual_seed(a.seed)  # same initial weights everywhere
        return TinyGPT(d=a.d, layers=a.layers, heads=a.heads, ctx=a.ctx).to(self.device)

    def optimizer(self, params) -> torch.optim.Optimizer:
        return torch.optim.AdamW(params, lr=self.args.lr, weight_decay=self.args.weight_decay)

    def batch(self, step: int):
        """The GLOBAL batch of this step."""
        x, y = batch_for_step(self.data, step, self.args.batch, self.args.ctx, self.args.seed)
        return x.to(self.device), y.to(self.device)

    def rows(self, step: int):
        """This rank's rows of the global batch (data parallel)."""
        if self.args.batch % self.world:
            raise SystemExit("--batch must divide evenly by the number of processes")
        x, y = self.batch(step)
        n = self.args.batch // self.world
        s = slice(self.rank * n, (self.rank + 1) * n)
        return x[s], y[s]

    def mean(self, value: float) -> float:
        t = torch.tensor(value, dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.all_reduce(t)
            t /= self.world
        return t.item()

    def run(self, method: str, model: torch.nn.Module, train_step, extra=None) -> None:
        """train_step(step) -> global mean loss. Times it and saves the result."""
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        losses, t0 = [], None
        for step in range(self.args.steps):
            if step == 1:  # first step is warm-up
                t0 = time.perf_counter()
            losses.append(train_step(step))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0 if t0 else 0.0
        peak = torch.cuda.max_memory_allocated() / 1e9 if self.device.type == "cuda" else None
        digest = checksum(model)
        digests = [digest]
        if self.world > 1:
            digests = [None] * self.world
            dist.all_gather_object(digests, digest)
        if self.rank == 0:
            self._save(method, losses, seconds, peak, digests, extra or {})
        self.barrier()
        if self.world > 1:
            dist.destroy_process_group()

    def _save(self, method, losses, seconds, peak, digests, extra) -> None:
        a = self.args
        tokens = a.batch * a.ctx * max(a.steps - 1, 0)
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip()
        gpu = torch.cuda.get_device_name() if self.device.type == "cuda" else "cpu"
        result = {
            "workstream": "W2", "method": method, "date": datetime.date.today().isoformat(),
            "git_hash": git, "hardware": {"device": gpu, "processes": self.world},
            "model": f"TinyGPT d={a.d} layers={a.layers}", "seq_len": a.ctx,
            "global_batch_tokens": a.batch * a.ctx, "precision": "fp32",
            "settings": {"steps": a.steps, "lr": a.lr, "weight_decay": a.weight_decay, "seed": a.seed},
            # None = not measured. Do not fill these in by hand.
            "metrics": {"tokens_per_s": tokens / seconds if seconds else None, "mfu": None,
                        "peak_mem_gb": peak, "comm_fraction": None},
            "losses": losses, "final_loss": losses[-1],
            "weights_identical_on_all_ranks": len(set(digests)) == 1,
            **extra,
        }
        out = pathlib.Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{method}.json").write_text(json.dumps(result, indent=2))
        print(f"{method}: loss {losses[0]:.4f} -> {losses[-1]:.4f}, "
              f"same weights on all ranks: {len(set(digests)) == 1}")

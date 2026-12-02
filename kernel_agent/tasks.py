"""KernelBench level-1 tasks, resized to fit a 16 GB T4.

A task file defines `Model`, `get_inputs()`, `get_init_inputs()` and some module-level
size constants (batch_size, dim, N, ...). KernelBench sized them for an H100; some inputs
are 6 GB. We shrink the big constants (largest first, halving) until the inputs fit a
budget. That gives the MAIN shape. The SECOND shape changes the biggest constant again
(minus 1 if allowed, else x3/4), so a kernel that hard-codes the main shape fails.

Every resize is recorded in the task's `sizes`, so results say exactly what was run.
"""
from __future__ import annotations

import math
import pathlib
import re
import types
from dataclasses import dataclass, field
from typing import Dict, List

import torch

TASK_DIR = pathlib.Path(__file__).parent / "kb_level1"
MAX_INPUT_ELEMS = 1 << 24          # 16M elements per call (64 MB in fp32)
MIN_SHRINKABLE = 64                # constants below this are ranks, kernel sizes, dims...
MIN_SHRINK_TO = 16                 # never shrink a size below this
NOT_SIZES = re.compile(r"(reduce|axis|kernel|stride|pad|dilation|groups|eps|negative|alpha|beta|margin|^p$)")


@dataclass
class Task:
    name: str
    path: pathlib.Path
    source: str                                  # original file text (what the LLM sees, resized)
    sizes: Dict[str, int] = field(default_factory=dict)       # main shape constants
    sizes2: Dict[str, int] = field(default_factory=dict)      # second shape constants
    original_sizes: Dict[str, int] = field(default_factory=dict)

    def module(self, second_shape: bool = False) -> types.ModuleType:
        return load_module(self.source, self.sizes2 if second_shape else self.sizes, self.name)

    def prompt_source(self) -> str:
        """The task code with the main (resized) shape written in, for the LLM."""
        return _apply_sizes(self.source, self.sizes)


def load_module(source: str, sizes: Dict[str, int], name: str = "task") -> types.ModuleType:
    mod = types.ModuleType(name)
    exec(compile(_apply_sizes(source, sizes), name, "exec"), mod.__dict__)
    return mod


def _apply_sizes(source: str, sizes: Dict[str, int]) -> str:
    for k, v in sizes.items():
        source = re.sub(rf"(?m)^{k}\s*=.*$", f"{k} = {v}", source)
    return source


def _int_constants(source: str) -> Dict[str, int]:
    mod = types.ModuleType("probe")
    exec(compile(source, "probe", "exec"), mod.__dict__)
    out = {}
    for line in source.splitlines():
        m = re.match(r"^([A-Za-z_]\w*)\s*=", line)
        if m and isinstance(mod.__dict__.get(m.group(1)), int) and not isinstance(mod.__dict__[m.group(1)], bool):
            out[m.group(1)] = mod.__dict__[m.group(1)]
    return out


def _input_elems(source: str, sizes: Dict[str, int]) -> int:
    mod = load_module(source, sizes)
    with torch.device("meta"):
        ins = mod.get_inputs()
    return sum(t.numel() for t in ins if isinstance(t, torch.Tensor))


def _runs_on_meta(source: str, sizes: Dict[str, int]) -> bool:
    try:
        mod = load_module(source, sizes)
        with torch.device("meta"):
            out = mod.Model(*mod.get_init_inputs())(*mod.get_inputs())
        return out is not None
    except Exception:
        return False


def _shrinkable(consts: Dict[str, int]) -> List[str]:
    return [k for k, v in consts.items() if v >= MIN_SHRINKABLE and not NOT_SIZES.search(k.lower())]


def load_task(path: pathlib.Path) -> Task:
    source = path.read_text()
    consts = _int_constants(source)
    sizes = dict(consts)
    names = _shrinkable(consts)
    # main shape: halve the largest shrinkable constant until inputs fit
    while names and _input_elems(source, sizes) > MAX_INPUT_ELEMS:
        k = max(names, key=lambda n: sizes[n])
        trial = dict(sizes) | {k: sizes[k] // 2}
        if sizes[k] < 2 * MIN_SHRINK_TO or not _runs_on_meta(source, trial):
            break
        sizes = trial
    sizes = {k: sizes[k] for k in names}
    # second shape: change one big constant so hard-coded shapes break; keep the first
    # change the PyTorch reference accepts (checked on the meta device, no memory used)
    sizes2 = dict(sizes)
    for k in sorted(names, key=lambda n: -sizes[n]):
        for v in (sizes[k] - 1, sizes[k] * 3 // 4):
            trial = dict(sizes) | {k: v}
            if v != sizes[k] and _runs_on_meta(source, trial):
                sizes2 = trial
                break
        if sizes2 != sizes:
            break
    return Task(name=path.stem, path=path, source=source, sizes=sizes, sizes2=sizes2,
                original_sizes={k: consts[k] for k in sizes})


# Tasks we drop, with the reason (reported in results).
EXCLUDED = {
    "100_HingeLoss": "buggy in KernelBench: predictions (32768x32768) broadcast against targets; 1e9 elements "
                     "(also flagged by KernelBench-Verified as a wrong-broadcast hack magnet)",
}

# 20 held-out evaluation tasks: used for the principles experiment and to test distilled students.
# Never used as training data. Mix of elementwise, softmax-like, norms, reductions, scans, matmul, losses.
EVAL_TASKS = ["19", "21", "26", "88", "23", "24", "36", "40", "39", "37",
              "47", "49", "51", "89", "1", "4", "9", "94", "95", "97"]


def all_tasks() -> List[Task]:
    paths = sorted(TASK_DIR.glob("*.py"), key=lambda p: int(p.name.split("_")[0]))
    return [load_task(p) for p in paths if p.stem not in EXCLUDED]


def eval_tasks() -> List[Task]:
    return [get_task(n) for n in EVAL_TASKS]


def train_tasks() -> List[Task]:
    return [t for t in all_tasks() if t.name.split("_")[0] not in EVAL_TASKS]


def get_task(name_or_number: str) -> Task:
    for p in TASK_DIR.glob("*.py"):
        if p.stem == name_or_number or p.name.split("_")[0] == str(name_or_number):
            return load_task(p)
    raise KeyError(name_or_number)


if __name__ == "__main__":
    for t in all_tasks():
        e1 = _input_elems(t.source, t.sizes)
        e2 = _input_elems(t.source, t.sizes2)
        print(f"{t.name:60s} main={e1/1e6:7.2f}M second={e2/1e6:7.2f}M  {t.sizes} -> {t.sizes2}")

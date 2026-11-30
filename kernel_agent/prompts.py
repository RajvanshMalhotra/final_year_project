"""What the LLM sees: a system prompt with the rules, the task, then checker feedback each turn."""
from __future__ import annotations

import re

SYSTEM = """You are an expert GPU kernel engineer. You write Triton kernels that replace PyTorch code.

Rules:
- Reply with ONE ```python code block containing a complete, runnable module.
- Define `class ModelNew(torch.nn.Module)` with the same __init__ arguments and forward() inputs/outputs as `Model`.
- The main computation must run in your own @triton.jit kernel(s), launched from forward(), in train and eval mode.
- Inputs are float32 CUDA tensors unless the task says otherwise. Return the same dtype and shape as Model.
- Your code is tested on hidden inputs (other values and another shape), so it must be correct for any valid input.
- Do not touch files, the OS, CUDA streams/events or timing code, and do not lower precision.
Target GPU: {gpu}."""

FIRST = """Here is the PyTorch module to replace:

```python
{source}
```

Write `ModelNew` using Triton kernels. Make it correct first, then fast."""

NEXT = """Checker result for your last version:
{feedback}
{guidance}
Write an improved complete version (fix it if it failed, make it faster if it passed)."""


def system_prompt(gpu: str) -> dict:
    return {"role": "system", "content": SYSTEM.format(gpu=gpu)}


def first_turn(task_source: str) -> dict:
    return {"role": "user", "content": FIRST.format(source=task_source.strip())}


def next_turn(feedback: str, guidance: str = "") -> dict:
    return {"role": "user", "content": NEXT.format(feedback=feedback.strip(),
                                                   guidance=("\n" + guidance.strip() + "\n") if guidance else "")}


def extract_code(text: str) -> str | None:
    """Last fenced code block that defines ModelNew (models sometimes show several)."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    for b in reversed(blocks):
        if "class ModelNew" in b:
            return b
    return None

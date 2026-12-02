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
Target GPU: {gpu}.

{triton_notes}"""

FIRST = """Here is the PyTorch module to replace:

```python
{source}
```

Write `ModelNew` using Triton kernels. Make it correct first, then fast."""

NEXT = """Checker result for your last version:
{feedback}
{guidance}
Write an improved complete version (fix it if it failed, make it faster if it passed)."""


# Functions models often reach for; the note lists which ones THIS Triton install lacks.
_COMMON = ["tanh", "log1p", "sigmoid", "erf", "exp", "log", "sqrt", "rsqrt", "maximum", "minimum", "where",
           "full", "zeros", "cumsum", "argmax", "max", "sum", "dot", "abs", "softmax"]


def triton_notes() -> str:
    """API facts read from the installed Triton (identical for every arm of every experiment).
    Added after pilots v0/v1: most crashes were API slips (x.data_ptr() passed as a pointer, missing tl.tanh,
    tl.full without dtype, tl.arange(dtype=...)). Every line is read from the installed version or verified on it."""
    try:
        import inspect

        import triton
        import triton.language as tl
    except Exception:
        return ""
    missing = [n for n in _COMMON if not hasattr(tl, n) and not hasattr(tl.math, n)]
    lines = [f"Triton {triton.__version__} notes:",
             "- Pass the torch tensors themselves to the kernel (`kernel[grid](x, y, n, BLOCK=...)`), not "
             "`x.data_ptr()`: an int is not a pointer and tl.load will fail.",
             "- Do not type-annotate pointer or size arguments of @triton.jit functions; only block sizes use "
             "`: tl.constexpr`."]
    sig = lambda f: str(inspect.signature(f)).replace(", _semantic=None", "")
    lines.append(f"- Signatures: tl.full{sig(tl.full)}, tl.arange{sig(tl.arange)}.")
    if missing:
        lines.append(f"- Not available in this version: {', '.join('tl.' + m for m in missing)}. "
                     "Build them from available functions (e.g. tanh(x) = 2*tl.sigmoid(2*x) - 1).")
    return "\n".join(lines)


def system_prompt(gpu: str) -> dict:
    return {"role": "system", "content": SYSTEM.format(gpu=gpu, triton_notes=triton_notes())}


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

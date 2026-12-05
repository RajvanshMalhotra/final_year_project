"""What the LLM sees: a system prompt with the rules, the task, then checker feedback each turn."""
from __future__ import annotations

import ast
import os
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


TEMPLATE = os.environ.get("KA_TEMPLATE") == "1"


def skeleton(task_source: str) -> str:
    """The exact interface ModelNew must have, read from the task's `Model` (ast, no running).
    Added 3 Dec after the v2 student's crash count: an extra `dim` __init__ argument (27), wrong shape unpacking
    and a missing self.weight were most of its failures, i.e. interface slips, not kernel maths."""
    try:
        cls = next(n for n in ast.parse(task_source).body if isinstance(n, ast.ClassDef) and n.name == "Model")
    except (StopIteration, SyntaxError):
        return ""
    fns = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
    if "__init__" not in fns or "forward" not in fns:
        return ""
    attrs = sorted({t.attr for n in ast.walk(fns["__init__"]) if isinstance(n, (ast.Assign, ast.AnnAssign))
                    for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"})
    lines = ["class ModelNew(nn.Module):",
             f"    def __init__({ast.unparse(fns['__init__'].args)}):",
             "        super().__init__()"]
    lines += [f"        self.{a} = ...  # same as Model" for a in attrs]
    lines += [f"    def forward({ast.unparse(fns['forward'].args)}):", "        ..."]
    return "\n".join(lines)


TEMPLATE_NOTE = """
ModelNew must have exactly this interface (same __init__ arguments, same attributes, same forward inputs; \
nothing added or removed):

```python
{skeleton}
```"""


# KA_SPEED_PLAN=1 (6 Dec, user's idea): the model must argue, before the code, why its kernel will be fast. Tested
# against the plain prompt on the held-out sets with timing on (does stated speed reasoning give faster kernels?).
SPEED_PLAN = os.environ.get("KA_SPEED_PLAN") == "1"
SPEED_NOTE = ("\nBefore the code, write a short **Speed plan**: (1) how many bytes your kernel reads and writes "
              "versus PyTorch, (2) which PyTorch operations you fuse into one kernel, (3) why it should beat "
              "torch.compile, not only eager, (4) your block size and number of warps and why. Then give the code. "
              "The kernel must stay correct; speed counts only if it is correct.")


def first_turn(task_source: str, template: bool | None = None) -> dict:
    text = FIRST.format(source=task_source.strip())
    if SPEED_PLAN:
        text += SPEED_NOTE
    sk = skeleton(task_source) if (TEMPLATE if template is None else template) else ""
    if sk:
        text += "\n" + TEMPLATE_NOTE.format(skeleton=sk)
    return {"role": "user", "content": text}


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

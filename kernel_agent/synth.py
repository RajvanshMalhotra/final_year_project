"""Synthetic training tasks shaped like the test (KernelBench level 1), with no level-1 operation in them.

Why (diagnosis of 3 Dec, docs/plan/DISTILLATION_FIX.md): students trained on levels 2-3 (mostly fused GEMM/conv)
copied GEMM templates onto single-op tasks (34 of 153 answers to non-matmul tasks unpacked `M, K, N`), and broke the
module interface (missing __init__ arguments, missing self.weight). These tasks are single operations, like level 1,
and many take __init__ arguments or own parameters, so the interface is practised too.

Decontamination: no operation used here appears in level 1 (checked by `decontam()`: torch calls and module names
of every task are compared with all 100 level-1 files; any overlap is listed and the task is dropped).

  python -m kernel_agent.synth write      # writes kernel_agent/synth_tasks/*.py (level 0, task ids L0_<n>)
  python -m kernel_agent.synth decontam
"""
from __future__ import annotations

import pathlib
import re

OUT = pathlib.Path(__file__).parent / "synth_tasks"

# name, family, forward body (uses x [, y]), extra __init__ (args, body), number of inputs
# The first set of shapes is the main one; each op gets several shape/dim variants below.
UNARY = [
    ("Mish", "x * torch.tanh(torch.nn.functional.softplus(x))"),
    ("HardSwish", "torch.nn.functional.hardswish(x)"),
    ("Exp", "torch.exp(x)"),
    ("Log1pAbs", "torch.log1p(torch.abs(x))"),
    ("Rsqrt", "torch.rsqrt(torch.abs(x) + 1e-3)"),
    ("Square", "x * x"),
    ("Reciprocal", "1.0 / (torch.abs(x) + 1.0)"),
    ("Sin", "torch.sin(x)"),
    ("Erf", "torch.erf(x)"),
    ("Softshrink", "torch.nn.functional.softshrink(x, 0.5)"),
    ("Hardshrink", "torch.nn.functional.hardshrink(x, 0.5)"),
    ("Tanhshrink", "x - torch.tanh(x)"),
    ("CELU", "torch.nn.functional.celu(x, 1.0)"),
    ("Sign", "torch.sign(x)"),
    ("Abs", "torch.abs(x)"),
    ("Logit", "torch.logit(torch.sigmoid(x), eps=1e-6)"),
    ("QuickGELU", "x * torch.sigmoid(1.702 * x)"),
    ("Threshold", "torch.nn.functional.threshold(x, 0.1, 20.0)"),
    ("Cube", "x * x * x"),
]
BINARY = [
    ("Add", "x + y"), ("Mul", "x * y"), ("Div", "x / (torch.abs(y) + 1.0)"), ("Maximum", "torch.maximum(x, y)"),
    ("Minimum", "torch.minimum(x, y)"), ("Where", "torch.where(x > y, x, y * 0.5)"), ("Lerp", "torch.lerp(x, y, 0.3)"),
    ("GatedSigmoid", "x * torch.sigmoid(y)"), ("SquaredDiff", "(x - y) * (x - y)"),
    ("Hypot", "torch.sqrt(x * x + y * y)"),
]
REDUCE = [  # reduce over self.dim (an __init__ argument)
    ("Prod", "torch.prod(x, dim=self.dim)"), ("Var", "torch.var(x, dim=self.dim, unbiased=False)"),
    ("Std", "torch.std(x, dim=self.dim, unbiased=False)"), ("LogSumExp", "torch.logsumexp(x, dim=self.dim)"),
    ("MeanSquare", "torch.mean(x * x, dim=self.dim)"), ("AbsMax", "torch.amax(torch.abs(x), dim=self.dim)"),
    ("CountPositive", "(x > 0).float().sum(dim=self.dim)"),
    ("Range", "torch.amax(x, dim=self.dim) - torch.amin(x, dim=self.dim)"),
]
SCAN = [
    ("Cummax", "torch.cummax(x, dim=self.dim).values"), ("Cummin", "torch.cummin(x, dim=self.dim).values"),
    ("LogCumSumExp", "torch.logcumsumexp(x, dim=self.dim)"),
]
LOSS = [  # mean over everything -> scalar
    ("L1Loss", "torch.mean(torch.abs(x - y))"),
    ("BCEWithLogits", "torch.nn.functional.binary_cross_entropy_with_logits(x, torch.sigmoid(y))"),
    ("SoftMarginLoss", "torch.nn.functional.soft_margin_loss(x, torch.sign(y))"),
    ("PoissonNLL", "torch.nn.functional.poisson_nll_loss(x, torch.abs(y))"),
    ("CosineSimilarityMean", "torch.mean(torch.nn.functional.cosine_similarity(x, y, dim=1))"),
    ("LogCoshLoss", "torch.mean(torch.log(torch.cosh(x - y)))"),
]
PARAM = [  # own parameters: practises self.weight / self.bias in ModelNew
    ("PReLUChannel", "torch.where(x >= 0, x, self.weight.view(1, -1) * x)",
     "self.weight = nn.Parameter(torch.rand(features) * 0.5)"),
    ("ScaleShift", "x * self.weight + self.bias",
     "self.weight = nn.Parameter(torch.randn(features))\n        self.bias = nn.Parameter(torch.randn(features))"),
    ("RowScaleSigmoid", "torch.sigmoid(x * self.weight)", "self.weight = nn.Parameter(torch.randn(features))"),
    ("BiasGELUTanh", "torch.nn.functional.gelu(x + self.bias, approximate='tanh')",
     "self.bias = nn.Parameter(torch.randn(features))"),
]
INDEX = [
    ("Flip", "torch.flip(x, dims=[self.dim])"), ("Roll", "torch.roll(x, shifts=3, dims=self.dim)"),
    ("Transpose2D", "x.t().contiguous()"), 
]
MATMUL = [  # matmul shapes that are NOT in level 1
    ("OuterProduct", "torch.outer(x, y)", "vec2"),
    ("LinearNoBias", "x @ self.weight.t()", "linear"),
    ("MatmulScaleRelu", "torch.relu(x @ y) * 0.5", "mm"),
]

# Round 2 (4 Dec), aimed at the v2/template students' remaining crash causes (counted over 480 samples):
# __init__ given a `dim` the task does not take (13), tl.tanh (17), view/reshape and unpack errors on 3-D inputs
# (~30), non-power-of-2 widths and reduction masks (~25). So: reductions over a FIXED dim with no __init__ argument
# (keepdim outputs too), tanh-based activations, 3-D and 4-D inputs, odd widths. Appended after round 1 so the
# task ids L0_1..L0_121 do not change.
FIXED = [  # fixed dim written in the body, no __init__ argument
    ("RowCenter", "x - torch.mean(x, dim=-1, keepdim=True)"),
    ("RowMinSubtract", "x - torch.amin(x, dim=-1, keepdim=True)"),
    ("RowAbsMaxScale", "x / (torch.amax(torch.abs(x), dim=-1, keepdim=True) + 1e-6)"),
    ("LastDimMeanSquare", "torch.mean(x * x, dim=-1)"),
    ("LastDimVar", "torch.var(x, dim=-1, unbiased=False)"),
    ("LastDimRange", "torch.amax(x, dim=-1) - torch.amin(x, dim=-1)"),
]
TANH = [
    ("ScaledTanh", "1.7159 * torch.tanh(0.6667 * x)"), ("TanhOfSigmoid", "x * torch.tanh(torch.sigmoid(x))"),
    ("SoftClip", "3.0 * torch.tanh(x / 3.0)"), ("TanhSquare", "torch.tanh(x) * torch.tanh(x)"),
]
CHANNEL = [  # 4-D input, fixed channel dim 1
    ("ChannelAbsMax", "torch.amax(torch.abs(x), dim=1)"), ("ChannelMeanSquare", "torch.mean(x * x, dim=1)"),
    ("ChannelCenter", "x - torch.mean(x, dim=1, keepdim=True)"),
]

# Round 3 (5 Dec), aimed at the patterns the best student (1.5B, v3 data) still gets 0/24 on, while the teacher
# solves them: reduce-then-rescale rows (softmax, layer/RMS/L2 norm), rows too wide for one block (looped
# reductions), tiled matmul with an epilogue, losses that reduce to a scalar, and scans. All are different
# operations from level 1 (no softmax, norm, cumsum or level-1 loss is used, by name or by formula).
TWOPASS = [  # over the last dimension, fixed
    ("RowEnergyShare", "x * x / (torch.sum(x * x, dim=-1, keepdim=True) + 1e-6)"),
    ("RowMeanAbsDevNorm", "(x - torch.mean(x, dim=-1, keepdim=True)) / "
                          "(torch.mean(torch.abs(x - torch.mean(x, dim=-1, keepdim=True)), dim=-1, keepdim=True) + 1e-5)"),
    ("RowRangeNorm", "(x - torch.amin(x, dim=-1, keepdim=True)) / "
                     "(torch.amax(x, dim=-1, keepdim=True) - torch.amin(x, dim=-1, keepdim=True) + 1e-6)"),
    ("RowQuarticNorm", "x / torch.sqrt(torch.sqrt(torch.mean(x * x * x * x, dim=-1, keepdim=True) + 1e-6))"),
    ("RowSigmoidShare", "torch.sigmoid(x) / torch.sum(torch.sigmoid(x), dim=-1, keepdim=True)"),
]
GEMM = [  # (m, k) @ (k, n) with an elementwise epilogue; shapes not in level 1
    ("MatmulSigmoid", "torch.sigmoid(x @ y)"), ("MatmulTanhScale", "2.0 * torch.tanh(x @ y)"),
    ("MatmulSquare", "(x @ y) * (x @ y)"), ("MatmulAbsSub", "torch.abs(x @ y) - 0.5"),
]
LOSS3 = [  # two inputs -> scalar
    ("SquaredHingeLoss", "torch.mean(torch.relu(1.0 - x * torch.sign(y)) * torch.relu(1.0 - x * torch.sign(y)))"),
    ("MeanRowLogSumExp", "torch.mean(torch.logsumexp(x - y, dim=1))"),
    ("RelativeL1Loss", "torch.mean(torch.abs(x - y) / (torch.abs(y) + 1.0))"),
]
DECAY_SCAN = (  # y_t = 0.9 * y_{t-1} + x_t along dim 1 (a linear recurrence; written as a loop in the reference)
    "class Model(nn.Module):\n    \"\"\"Exponentially decayed running sum along dim 1: y[:, t] = 0.9 * y[:, t-1] + x[:, t].\"\"\"\n"
    "    def __init__(self):\n        super().__init__()\n\n"
    "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        y = torch.empty_like(x)\n"
    "        acc = torch.zeros_like(x[:, 0])\n        for t in range(x.shape[1]):\n"
    "            acc = 0.9 * acc + x[:, t]\n            y[:, t] = acc\n        return y\n\n")

SHAPES_2D = [("rows", "cols", 2048, 4096), ("rows", "cols", 512, 8191), ("rows", "cols", 16384, 256)]
SHAPES_3D = [("b", "n", "d", 32, 512, 384)]

HEADER = "import torch\nimport torch.nn as nn\n\n"


def _module(name, doc, body, init_args="", init_body="", ninputs=1):
    args = ", ".join(["x"] + (["y"] if ninputs == 2 else []))
    ann = ", ".join(f"{a}: torch.Tensor" for a in args.split(", "))
    init_sig = f"self{', ' + init_args if init_args else ''}"
    init_lines = f"        super(Model, self).__init__()\n" + (f"        {init_body}\n" if init_body else "")
    return (f"{HEADER}class Model(nn.Module):\n    \"\"\"\n    {doc}\n    \"\"\"\n"
            f"    def __init__({init_sig}):\n{init_lines}\n"
            f"    def forward(self, {ann}) -> torch.Tensor:\n        return {body}\n\n")


def _inputs2d(r, c, rv, cv, n):
    gen = ", ".join(f"torch.randn({r}, {c})" for _ in range(n))
    return f"{r} = {rv}\n{c} = {cv}\n\ndef get_inputs():\n    return [{gen}]\n\n"


def tasks() -> list[tuple[str, str]]:
    out = []
    for name, body in UNARY:
        for i, (r, c, rv, cv) in enumerate(SHAPES_2D[:2]):
            out.append((f"{name}_v{i}", _module(name, f"Applies {name} elementwise.", body)
                        + _inputs2d(r, c, rv, cv, 1) + "def get_init_inputs():\n    return []\n"))
    for name, body in BINARY:
        for i, (r, c, rv, cv) in enumerate(SHAPES_2D[:2]):
            out.append((f"{name}_v{i}", _module(name, f"Elementwise {name} of two tensors.", body, ninputs=2)
                        + _inputs2d(r, c, rv, cv, 2) + "def get_init_inputs():\n    return []\n"))
    for fam in (REDUCE, SCAN, [x for x in INDEX if "self.dim" in x[1]]):
        for name, body in fam:
            for i, (dim, shape) in enumerate([(1, SHAPES_2D[0]), (0, SHAPES_2D[2]), (2, None)]):
                if shape is None:
                    b, n, d, bv, nv, dv = SHAPES_3D[0]
                    inp = (f"{b} = {bv}\n{n} = {nv}\n{d} = {dv}\nreduce_dim = {dim}\n\n"
                           f"def get_inputs():\n    return [torch.randn({b}, {n}, {d})]\n\n")
                else:
                    r, c, rv, cv = shape
                    inp = (f"{r} = {rv}\n{c} = {cv}\nreduce_dim = {dim}\n\n"
                           f"def get_inputs():\n    return [torch.randn({r}, {c})]\n\n")
                out.append((f"{name}_dim{dim}_v{i}",
                            _module(name, f"{name} over the dimension given at init.", body,
                                    "dim: int", "self.dim = dim") + inp
                            + "def get_init_inputs():\n    return [reduce_dim]\n"))
    for name, body in [x for x in INDEX if "self.dim" not in x[1]]:
        out.append((name, _module(name, f"{name} of a matrix.", body) + _inputs2d("rows", "cols", 2048, 2048, 1)
                    + "def get_init_inputs():\n    return []\n"))
    for name, body in LOSS:
        for i, (r, c, rv, cv) in enumerate(SHAPES_2D[:2]):
            out.append((f"{name}_v{i}", _module(name, f"{name}, averaged to a scalar.", body, ninputs=2)
                        + _inputs2d(r, c, rv, cv, 2) + "def get_init_inputs():\n    return []\n"))
    for name, body, init in PARAM:
        for i, (fv, rv) in enumerate([(4096, 2048), (1000, 8192)]):
            out.append((f"{name}_v{i}", _module(name, f"{name} with learned per-feature parameters.", body,
                                                "features: int", init)
                        + f"batch_size = {rv}\nfeatures = {fv}\n\ndef get_inputs():\n"
                          f"    return [torch.randn(batch_size, features)]\n\n"
                          f"def get_init_inputs():\n    return [features]\n"))
    for name, body, kind in MATMUL:
        if kind == "vec2":
            src = _module(name, "Outer product of two vectors.", body, ninputs=2) + (
                "m = 4096\nn = 3072\n\ndef get_inputs():\n    return [torch.randn(m), torch.randn(n)]\n\n"
                "def get_init_inputs():\n    return []\n")
        elif kind == "bmv":
            src = _module(name, "Batched matrix-vector product.", body, ninputs=2) + (
                "b = 64\nm = 512\nk = 384\n\ndef get_inputs():\n    return [torch.randn(b, m, k), torch.randn(b, k)]\n\n"
                "def get_init_inputs():\n    return []\n")
        elif kind == "linear":
            src = _module(name, "Linear layer without bias (weight is a parameter).", body, "in_features: int, "
                          "out_features: int", "self.weight = nn.Parameter(torch.randn(out_features, in_features) "
                          "* 0.02)") + ("batch_size = 1024\nin_features = 1536\nout_features = 768\n\n"
                                        "def get_inputs():\n    return [torch.randn(batch_size, in_features)]\n\n"
                                        "def get_init_inputs():\n    return [in_features, out_features]\n")
        else:
            src = _module(name, "Matrix product, then ReLU and a scale.", body, ninputs=2) + (
                "m = 1024\nk = 768\nn = 1536\n\ndef get_inputs():\n    return [torch.randn(m, k), torch.randn(k, n)]\n\n"
                "def get_init_inputs():\n    return []\n")
        out.append((name, src))
    # ---- round 2 ----
    shapes = [("2d", "rows = 2048\ncols = 4096\n", "torch.randn(rows, cols)"),
              ("odd", "rows = 512\ncols = 1000\n", "torch.randn(rows, cols)"),
              ("3d", "b = 32\nn = 512\nd = 384\n", "torch.randn(b, n, d)")]
    for name, body in FIXED:
        for i, (_, consts, gen) in enumerate(shapes):
            out.append((f"{name}_v{i}", _module(name, f"{name} over the last dimension.", body) + consts
                        + f"\ndef get_inputs():\n    return [{gen}]\n\ndef get_init_inputs():\n    return []\n"))
    for name, body in TANH:
        for i, (_, consts, gen) in enumerate(shapes[1:]):
            out.append((f"{name}_v{i}", _module(name, f"Applies {name} elementwise.", body) + consts
                        + f"\ndef get_inputs():\n    return [{gen}]\n\ndef get_init_inputs():\n    return []\n"))
    out.append(("TanhGate", _module("TanhGate", "tanh(x) gated by sigmoid(y).", "torch.tanh(x) * torch.sigmoid(y)",
                                    ninputs=2) + _inputs2d("rows", "cols", 512, 1000, 2)
                + "def get_init_inputs():\n    return []\n"))
    for name, body in CHANNEL:
        out.append((name, _module(name, f"{name} over the channel dimension.", body)
                    + "batch = 16\nchannels = 96\nheight = 64\nwidth = 63\n\ndef get_inputs():\n"
                      "    return [torch.randn(batch, channels, height, width)]\n\ndef get_init_inputs():\n    return []\n"))
    # ---- round 3 ----
    wide = shapes[:2] + [("wide", "rows = 128\ncols = 32768\n", "torch.randn(rows, cols)")]   # a row > one block
    for name, body in TWOPASS:
        for i, (_, consts, gen) in enumerate(wide):
            out.append((f"{name}_v{i}", _module(name, f"{name} over the last dimension.", body) + consts
                        + f"\ndef get_inputs():\n    return [{gen}]\n\ndef get_init_inputs():\n    return []\n"))
    for name, body in GEMM:
        for i, (m, k, n) in enumerate([(1024, 768, 1536), (777, 512, 1000)]):
            out.append((f"{name}_v{i}", _module(name, f"{name}: (m, k) @ (k, n), then an elementwise op.", body,
                                                ninputs=2)
                        + f"m = {m}\nk = {k}\nn = {n}\n\ndef get_inputs():\n    return [torch.randn(m, k), "
                          "torch.randn(k, n)]\n\ndef get_init_inputs():\n    return []\n"))
    for name, body in LOSS3:
        for i, (r, c) in enumerate([(4096, 1024), (1000, 3001)]):
            out.append((f"{name}_v{i}", _module(name, f"{name}, reduced to a scalar.", body, ninputs=2)
                        + _inputs2d("rows", "cols", r, c, 2) + "def get_init_inputs():\n    return []\n"))
    for name, body in [("CumAbsMax", "torch.cummax(torch.abs(x), dim=1).values")]:
        for i, (r, c) in enumerate([(4096, 1024), (1000, 777)]):
            out.append((f"{name}_v{i}", _module(name, "Running max of |x| along dim 1.", body)
                        + _inputs2d("rows", "cols", r, c, 1) + "def get_init_inputs():\n    return []\n"))
    for i, (r, c) in enumerate([(4096, 256), (1000, 300)]):
        out.append((f"DecayScan_v{i}", HEADER + DECAY_SCAN + _inputs2d("rows", "cols", r, c, 1)
                    + "def get_init_inputs():\n    return []\n"))
    return out


def write():
    OUT.mkdir(exist_ok=True)
    for f in OUT.glob("*.py"):
        f.unlink()
    ts = tasks()
    for i, (name, src) in enumerate(ts, 1):
        (OUT / f"{i}_{name}.py").write_text(src)
    print(f"{len(ts)} synthetic tasks -> {OUT}")


_CALL = re.compile(r"(?:torch|F|torch\.nn\.functional|nn)\.([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_IGNORE = {"randn", "rand", "Parameter", "Module", "tensor", "zeros", "ones", "float", "where", "abs", "sigmoid",
           "tanh", "relu", "mean", "sqrt", "exp", "log", "sum", "amax", "amin", "matmul", "softplus", "gelu",
           "cosine_similarity", "sign", "t", "view", "zeros_like"}   # zeros_like: buffer for DecayScan, not its op


def decontam() -> dict:
    """Ops (torch calls + class names) of each synthetic task vs every level-1 file. Basic building blocks used
    INSIDE a different op (abs, exp, sigmoid...) are allowed; the task's own operation must not be a level-1 task."""
    from kernel_agent.tasks import TASK_DIRS
    l1_names = {re.sub(r"[^a-z]", "", p.stem.split("_", 1)[1].lower()) for p in TASK_DIRS[1].glob("*.py")}
    l1_calls = set()
    for p in TASK_DIRS[1].glob("*.py"):
        l1_calls |= {m.lower() for m in _CALL.findall(p.read_text())}
    hits = {}
    for p in sorted(OUT.glob("*.py")):
        base = re.sub(r"[^a-z]", "", p.stem.split("_", 1)[1].split("_v")[0].split("_dim")[0].lower())
        calls = {m.lower() for m in _CALL.findall(p.read_text())} - {c.lower() for c in _IGNORE}
        why = []
        if base in l1_names:
            why.append(f"name '{base}' is a level-1 task")
        if calls & l1_calls:
            why.append(f"main op(s) {sorted(calls & l1_calls)} appear in level 1")
        if why:
            hits[p.name] = why
    print(f"{len(list(OUT.glob('*.py')))} tasks checked, {len(hits)} overlap with level 1")
    for k, v in hits.items():
        print(" ", k, "->", "; ".join(v))
    return hits


if __name__ == "__main__":
    import sys
    {"write": write, "decontam": decontam}[sys.argv[1]]()

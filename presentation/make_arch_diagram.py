"""System architecture figure, research-poster style (panels A-C, tinted, small glyph plots inside the boxes).
Glyph plots are schematic (no axis numbers), except the layer-probe curve and the gate bars, which are measured.
Everything drawn exists in the code: demo/ (cluster agent), kernel_agent/ (generator, checker, mfu_demo, expit gate)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_charts", "architecture.png")
INK, MUTED, GREEN = "#1B1B1B", "#55554F", "#0B6E4F"
PAN = {"A": ("#EEF3FA", "#2F5D8C"), "B": ("#EBF5F0", "#0B6E4F"), "C": ("#F8F2E7", "#9A6A1E")}
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})

fig = plt.figure(figsize=(12.5, 6.0), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
rng = np.random.default_rng(1)


def panel(x, y, w, h, key, title, sub, tx=0.012):
    fill, edge = PAN[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fill, ec=edge, lw=1.3))
    ax.text(x + tx, y + h - 0.02, f"{key}.  {title}", ha="left", va="top", fontsize=12.5, fontweight="bold", color=edge)
    ax.text(x + tx, y + h - 0.062, sub, ha="left", va="top", fontsize=9, color=MUTED, style="italic")


def box(x, y, w, h, title, sub=None, key="A", hi=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                fc="#FFFDF5" if hi else "#FFFFFF", ec=PAN[key][1], lw=1.8 if hi else 1.0))
    ax.text(x + w / 2, y + h - 0.018, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + 0.014, sub, ha="center", va="bottom", fontsize=8.3, color=MUTED, linespacing=1.25)


def arrow(p, q, color="#4A4A46", label=None, lpos=None, ls="-", rad=0.0, lw=1.7, fs=8.3, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text(*lpos, label, ha=ha, va="center", fontsize=fs, color=color, style="italic")


def inset(x, y, w, h):
    a = fig.add_axes([x, y, w, h]); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color("#C9C9C3"); s.set_linewidth(0.6)
    return a


TOP_Y, TOP_H = 0.70, 0.18          # upper box row
BOT_Y, BOT_H = 0.525, 0.125        # lower box row

# ======================= A. goodput mode
panel(0.008, 0.49, 0.484, 0.5, "A", "GOODPUT MODE: cluster agent", "every training step")
box(0.025, BOT_Y, 0.115, TOP_Y + TOP_H - BOT_Y, "Mixed-GPU cluster", "data parallel\nall-reduce", "A")
for i, (lab, c) in enumerate([("GPU A", "#2F5D8C"), ("GPU B", "#6B97C6"), ("GPU C  slowing", "#C0504D")]):
    yy = 0.76 - i * 0.075
    ax.add_patch(FancyBboxPatch((0.037, yy), 0.091, 0.052, boxstyle="round,pad=0,rounding_size=0.006", fc=c, ec="none"))
    ax.text(0.0825, yy + 0.026, lab, ha="center", va="center", fontsize=8, color="white", fontweight="bold")
box(0.17, TOP_Y, 0.14, TOP_H, "Detector", "each node vs its own normal", "A")
a = inset(0.182, TOP_Y + 0.045, 0.116, 0.075)
t = np.linspace(0, 1, 60)
for c, drift in [("#2F5D8C", 0), ("#6B97C6", 0), ("#C0504D", 1)]:
    a.plot(t, 1 + 0.025 * rng.standard_normal(60) + drift * 0.6 * np.clip((t - 0.55) * 3, 0, 1), color=c, lw=1)
a.axhline(1.1, color="#999", ls="--", lw=0.7); a.set_ylim(0.88, 1.72)
box(0.34, TOP_Y, 0.14, TOP_H, "Cluster agent (RL)", "Maskable-PPO · 0.17 ms", "A", hi=True)
layers = [(0.365, 4), (0.41, 5), (0.455, 3)]
for li, (xx, n) in enumerate(layers):
    for k in range(n):
        yy = TOP_Y + 0.092 - (n - 1) * 0.0095 + k * 0.019
        if li < 2:
            x2, n2 = layers[li + 1]
            for m in range(n2):
                ax.plot([xx, x2], [yy, TOP_Y + 0.092 - (n2 - 1) * 0.0095 + m * 0.019], color="#B5C7DB", lw=0.4, zorder=1)
        ax.add_patch(Circle((xx, yy), 0.0048, fc=GREEN if li == 2 else PAN["A"][1], ec="white", lw=0.5, zorder=2))
box(0.17, BOT_Y, 0.31, BOT_H, "Actions", None, "A")
for i, (lab, hi) in enumerate([("wait", 0), ("rebalance", 0), ("compensate", 1), ("evict", 0), ("readmit", 0)]):
    xx = 0.18 + i * 0.0585
    ax.add_patch(FancyBboxPatch((xx, BOT_Y + 0.025), 0.052, 0.045, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=GREEN if hi else "#DCE7F3", ec="none"))
    ax.text(xx + 0.026, BOT_Y + 0.0475, lab, ha="center", va="center", fontsize=7.1, color="white" if hi else INK,
            fontweight="bold" if hi else None)
arrow((0.14, TOP_Y + 0.09), (0.17, TOP_Y + 0.09))
arrow((0.31, TOP_Y + 0.09), (0.34, TOP_Y + 0.09))
arrow((0.41, TOP_Y), (0.41, BOT_Y + BOT_H))
arrow((0.17, BOT_Y + 0.06), (0.14, BOT_Y + 0.06))

# ======================= B. MFU mode
panel(0.508, 0.49, 0.484, 0.5, "B", "MFU MODE: kernel agent", "on demand, when the cluster agent compensates")
box(0.525, TOP_Y, 0.135, TOP_H, "Profiler", "slowest op in the job", "B")
a = inset(0.537, TOP_Y + 0.045, 0.111, 0.075)
vals = [0.5, 0.13, 0.22, 0.08]
a.barh(range(4), vals, color=["#A9C7BB", GREEN, "#A9C7BB", "#A9C7BB"], height=0.6)
for k, (lab, v) in enumerate(zip(["matmul", "bias + GELU", "attention", "norm"], vals)):
    a.text(v + 0.03, k, lab, va="center", fontsize=6.3, color=INK, fontweight="bold" if k == 1 else None)
a.set_xlim(0, 1); a.invert_yaxis()
box(0.69, TOP_Y, 0.125, TOP_H, "Task builder", "op -> PyTorch reference", "B")
ax.add_patch(Rectangle((0.702, TOP_Y + 0.05), 0.101, 0.07, fc="#1E2A26", ec="none"))
ax.text(0.709, TOP_Y + 0.108, "class Model:", fontsize=7, color="#9FE0C4", family="monospace", va="top")
ax.text(0.709, TOP_Y + 0.082, "  gelu(x + b)", fontsize=7, color="#FFFFFF", family="monospace", va="top")
box(0.845, TOP_Y, 0.135, TOP_H, "Kernel generator", "Qwen3-1.7B + LoRA", "B", hi=True)
for k in range(4):
    ax.add_patch(FancyBboxPatch((0.865 + k * 0.004, TOP_Y + 0.05 + k * 0.017), 0.06, 0.012,
                                boxstyle="round,pad=0,rounding_size=0.003", fc=GREEN, alpha=0.35 + 0.17 * k, ec="none"))
ax.text(0.953, TOP_Y + 0.085, "Triton\nkernels", ha="center", va="center", fontsize=7.5, color=GREEN, fontweight="bold")
box(0.845, BOT_Y, 0.135, BOT_H, "Strict checker", None, "B")
for k, lab in enumerate(["hidden inputs, 2 shapes", "launch count, banned code", "9/9 planted cheats caught"]):
    ax.text(0.855, BOT_Y + 0.07 - k * 0.023, ("✓ " if k < 2 else "") + lab, fontsize=7.6, va="center",
            color=GREEN if k == 2 else INK, fontweight="bold" if k == 2 else None)
box(0.69, BOT_Y, 0.125, BOT_H, "Benchmark", None, "B")
a = inset(0.705, BOT_Y + 0.013, 0.095, 0.06)
a.bar([0, 1, 2], [1.0, 0.7, 0.45], color=["#BDBDB7", "#8FA9A0", GREEN], width=0.6); a.set_ylim(0, 1.15)
for k, lab in enumerate(["eager", "compile", "ours"]):
    a.text(k, 0.05, lab, ha="center", fontsize=5.8, color="white" if k == 2 else INK, rotation=90, va="bottom")
box(0.525, BOT_Y, 0.135, BOT_H, "Hot-swap", None, "B", hi=True)
a = inset(0.537, BOT_Y + 0.013, 0.111, 0.06)
st = np.r_[np.full(30, 1.0), np.full(30, 0.8)] + 0.02 * rng.standard_normal(60)
a.plot(st, color=GREEN, lw=1); a.axvline(30, color="#C0504D", ls="--", lw=0.8); a.set_ylim(0.7, 1.12)
a.text(32, 1.05, "swap", fontsize=6.2, color="#C0504D")
arrow((0.66, TOP_Y + 0.09), (0.69, TOP_Y + 0.09)); arrow((0.815, TOP_Y + 0.09), (0.845, TOP_Y + 0.09))
arrow((0.9125, TOP_Y), (0.9125, BOT_Y + BOT_H))
arrow((0.845, BOT_Y + 0.06), (0.815, BOT_Y + 0.06)); arrow((0.69, BOT_Y + 0.06), (0.66, BOT_Y + 0.06))
arrow((0.7525, BOT_Y + BOT_H), (0.86, TOP_Y), color=GREEN, ls="--", rad=-0.25, label="refine x2", lpos=(0.745, 0.676), fs=7.8, ha="right")

# the two agents meet (in the gap between A and B)
arrow((0.48, TOP_Y + 0.15), (0.525, TOP_Y + 0.15), color=GREEN, lw=2.2)
ax.text(0.5, TOP_Y + 0.165, "trigger", ha="center", fontsize=7.8, color=GREEN, style="italic")
arrow((0.525, BOT_Y + 0.03), (0.48, BOT_Y + 0.03), color=GREEN, lw=2.2)
ax.text(0.5, BOT_Y + 0.004, "speed-up", ha="center", fontsize=7.8, color=GREEN, style="italic")

# ======================= C. self-improvement
panel(0.008, 0.015, 0.984, 0.45, "C", "SELF-IMPROVEMENT (RSI)", "offline, between rounds: learn only from verified kernels, keep only real gains", tx=0.022)
CY, CH = 0.05, 0.29
xs = {"v": 0.035, "t": 0.215, "c": 0.395, "g": 0.695, "a": 0.855}
box(xs["v"], CY, 0.125, CH, "Verified kernels", "every run's checked\nkernels and timings", "C")
for r in range(2):
    for c in range(3):
        ax.add_patch(Rectangle((xs["v"] + 0.022 + c * 0.028, CY + 0.12 + r * 0.045), 0.022, 0.032, fc="#EEDFC2", ec="#9A6A1E", lw=0.5))
        ax.text(xs["v"] + 0.033 + c * 0.028, CY + 0.136 + r * 0.045, "✓", ha="center", va="center", fontsize=7.5, color=GREEN)
box(xs["t"], CY, 0.125, CH, "Training set", "fastest correct per task,\nown format, + replay", "C")
for k in range(3):
    ax.add_patch(Rectangle((xs["t"] + 0.02, CY + 0.125 + k * 0.035), 0.085, 0.022, fc="#EEDFC2" if k % 2 else "#F4E9D5", ec="none"))
box(xs["c"], CY, 0.245, CH, "Candidate updates (LoRA)", None, "C")
for k, lab in enumerate(["full", "pruned", "grown", "layer-selected"]):
    ax.add_patch(FancyBboxPatch((xs["c"] + 0.012, CY + 0.2 - k * 0.042), 0.075, 0.032, boxstyle="round,pad=0,rounding_size=0.006",
                                fc="#F4E9D5", ec="#9A6A1E", lw=0.6))
    ax.text(xs["c"] + 0.0495, CY + 0.216 - k * 0.042, lab, ha="center", va="center", fontsize=7.4)
a = inset(xs["c"] + 0.105, CY + 0.07, 0.125, 0.15)
acc = [57.3, 56.7, 59.2, 58.0, 57.3, 65.0, 65.6, 65.0, 65.6, 61.8, 64.3, 53.5, 55.4, 57.3, 61.1, 63.7, 60.5, 60.5, 58.6,
       57.3, 57.3, 57.3, 56.1, 56.7, 59.9, 60.5, 58.0, 61.8]
a.plot(range(1, 29), acc, color="#9A6A1E", lw=1.1); a.axvspan(5.5, 11.5, color="#9A6A1E", alpha=0.15)
a.axhline(43.3, color="#999", lw=0.6, ls="--"); a.set_ylim(40, 70)
a.set_title("layer probe: best at L6-11", fontsize=7, color=MUTED, pad=3)
box(xs["g"], CY, 0.125, CH, "Gate", "320 kernels, paired test", "C", hi=True)
a = inset(xs["g"] + 0.03, CY + 0.07, 0.065, 0.15)
a.bar([0, 1], [42.8, 44.4], color=["#BDBDB7", "#9A6A1E"], width=0.6); a.set_ylim(30, 48)
for k, (lab, v) in enumerate([("now", 42.8), ("cand.", 44.4)]):
    a.text(k, v + 0.4, f"{v}", ha="center", fontsize=6.5)
    a.text(k, 31, lab, ha="center", fontsize=6.3, rotation=90, va="bottom", color="white" if k else INK)
box(xs["a"], CY, 0.11, CH, "Accept / roll back", "official KernelBench\ncheck", "C")
ax.text(xs["a"] + 0.055, CY + 0.18, "✓", ha="center", va="center", fontsize=22, color=GREEN)
ax.text(xs["a"] + 0.055, CY + 0.105, "↺", ha="center", va="center", fontsize=19, color="#C0504D")
for a1, b1 in [("v", "t"), ("t", "c"), ("c", "g"), ("g", "a")]:
    w1 = {"v": 0.125, "t": 0.125, "c": 0.245, "g": 0.125}[a1]
    arrow((xs[a1] + w1, CY + CH / 2), (xs[b1], CY + CH / 2))

# connectors between the rows, routed through the gap
VK = PAN["C"][1]
ax.plot([0.95, 0.95, 0.017, 0.017, 0.025], [BOT_Y, 0.478, 0.478, CY + CH / 2, CY + CH / 2], color=VK, lw=1.6, ls="--")
arrow((0.024, CY + CH / 2), (xs["v"], CY + CH / 2), color=VK)
ax.text(0.40, 0.395, "verified kernels from every run (from B)", fontsize=8.3, color=VK, style="italic", ha="left")
ax.plot([0.91, 0.91, 0.997, 0.997], [CY + CH, 0.472, 0.472, TOP_Y + 0.09], color=GREEN, lw=1.8)
arrow((0.997, TOP_Y + 0.09), (0.98, TOP_Y + 0.09), color=GREEN, lw=1.8)
ax.text(0.83, 0.395, "accepted weights -> generator", fontsize=8.3, color=GREEN, style="italic", ha="center")

fig.savefig(OUT, dpi=220, facecolor="white")
print("wrote", OUT)

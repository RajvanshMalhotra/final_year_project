"""System architecture figure, research-poster style (panels A-D, tinted, with small glyph plots inside the boxes).
Glyph plots in A-C are schematic (no axis numbers); panel D and the layer-probe curve use our measured numbers.
Everything drawn exists in the code: demo/ (cluster agent), kernel_agent/ (generator, checker, mfu_demo, expit gate)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_charts", "architecture.png")
INK, MUTED = "#1B1B1B", "#55554F"
PAN = {"A": ("#EAF1FA", "#2F5D8C"), "B": ("#E8F3EE", "#0B6E4F"), "C": ("#F6EFE3", "#9A6A1E"), "D": ("#F1EEF6", "#5B4A8A")}
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9})

fig = plt.figure(figsize=(12.5, 6.0), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
AR = 12.5 / 6.0


def panel(x, y, w, h, key, title, tx=0.008):
    fill, edge = PAN[key]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fill, ec=edge, lw=1.3))
    ax.text(x + tx, y + h - 0.012, f"{key}.  {title}", ha="left", va="top", fontsize=11, fontweight="bold", color=edge)


def box(x, y, w, h, title, sub=None, key="A", hi=False):
    edge = PAN[key][1]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                fc="#FFFFFF" if not hi else "#FFFDF3", ec=edge, lw=1.6 if hi else 1.0))
    ax.text(x + w / 2, y + h - 0.012, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + 0.008, sub, ha="center", va="bottom", fontsize=7.8, color=MUTED, linespacing=1.15)


def arrow(p, q, color="#4A4A46", label=None, lpos=None, ls="-", rad=0.0, lw=1.6, fs=7.8, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text(*(lpos or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.015)), label, ha=ha, va="center", fontsize=fs,
                color=color, style="italic", linespacing=1.1)


def inset(x, y, w, h):
    a = fig.add_axes([x, y, w, h]); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color("#B9B9B3"); s.set_linewidth(0.6)
    return a


# ======================= A. goodput mode
panel(0.008, 0.49, 0.488, 0.495, "A", "GOODPUT MODE: cluster agent (every training step)")
box(0.02, 0.52, 0.13, 0.405, "Mixed-GPU cluster", "data parallel\nall-reduce (gloo / NCCL)", "A")
for i, (lab, c) in enumerate([("GPU A", "#2F5D8C"), ("GPU B", "#5B8CC0"), ("GPU C", "#C0504D")]):
    yy = 0.80 - i * 0.085
    ax.add_patch(FancyBboxPatch((0.035, yy), 0.10, 0.06, boxstyle="round,pad=0,rounding_size=0.006", fc=c, ec="none", alpha=0.9))
    for k in range(5):
        ax.add_patch(Rectangle((0.042 + k * 0.019, yy + 0.008), 0.012, 0.012, fc="white", alpha=0.6, ec="none"))
    ax.text(0.085, yy + 0.04, lab + (" (slowing)" if i == 2 else ""), ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
box(0.17, 0.70, 0.145, 0.225, "Detector", "each node vs its own normal:\nstep time, heartbeat, network", "A")
a = inset(0.182, 0.765, 0.121, 0.10)
import numpy as np
t = np.linspace(0, 1, 60)
rng = np.random.default_rng(1)
for c, drift in [("#2F5D8C", 0), ("#5B8CC0", 0), ("#C0504D", 1)]:
    a.plot(t, 1 + 0.03 * rng.standard_normal(60) + drift * 0.6 * np.clip((t - 0.55) * 3, 0, 1), color=c, lw=1)
a.axhline(1.12, color="#888", ls="--", lw=0.7); a.set_ylim(0.85, 1.75)
a.text(0.02, 1.62, "step time", fontsize=6.5, color=MUTED)
box(0.335, 0.70, 0.15, 0.225, "Cluster agent (RL)", "Maskable-PPO · 33 inputs\nMPC fallback · 0.17 ms", "A", hi=True)
for li, (xx, n) in enumerate([(0.36, 4), (0.41, 5), (0.46, 3)]):
    for k in range(n):
        yy = 0.83 - (n - 1) * 0.014 + k * 0.028
        if li < 2:
            nxt = [(0.36, 4), (0.41, 5), (0.46, 3)][li + 1]
            for m in range(nxt[1]):
                y2 = 0.83 - (nxt[1] - 1) * 0.014 + m * 0.028
                ax.plot([xx, nxt[0]], [yy, y2], color="#9DB3CC", lw=0.4, zorder=1)
        ax.add_patch(Circle((xx, yy), 0.0065, fc=PAN["A"][1] if li != 2 else "#0B6E4F", ec="white", lw=0.5, zorder=2))
box(0.17, 0.52, 0.315, 0.15, "Actions", None, "A")
for i, (lab, hi) in enumerate([("wait", 0), ("rebalance", 0), ("compensate", 1), ("evict", 0), ("readmit", 0)]):
    xx = 0.18 + i * 0.061
    ax.add_patch(FancyBboxPatch((xx, 0.545), 0.055, 0.05, boxstyle="round,pad=0,rounding_size=0.01",
                                fc="#0B6E4F" if hi else "#DCE7F3", ec="none"))
    ax.text(xx + 0.0275, 0.57, lab, ha="center", va="center", fontsize=7.2, color="white" if hi else INK, fontweight="bold" if hi else None)
arrow((0.15, 0.81), (0.17, 0.81))
arrow((0.315, 0.81), (0.335, 0.81), label="state", lpos=(0.325, 0.835))
arrow((0.41, 0.70), (0.41, 0.672))
arrow((0.17, 0.595), (0.152, 0.595))

# ======================= B. MFU mode
panel(0.504, 0.49, 0.488, 0.495, "B", "MFU MODE: kernel agent (on demand)")
box(0.515, 0.70, 0.145, 0.225, "Profiler", "slowest op in the\nrunning training job", "B")
a = inset(0.527, 0.765, 0.121, 0.10)
a.barh(range(4), [0.55, 0.12, 0.2, 0.08], color=["#9BBDB0", "#0B6E4F", "#9BBDB0", "#9BBDB0"], height=0.6)
for k, (lab, v) in enumerate(zip(["matmul", "bias + GELU", "attention", "norm"], [0.55, 0.12, 0.2, 0.08])):
    a.text(v + 0.02, k, lab, va="center", fontsize=5.8, color=INK, fontweight="bold" if k == 1 else None)
a.set_xlim(0, 1)
a.invert_yaxis()
box(0.675, 0.70, 0.135, 0.225, "Task builder", "slow op -> PyTorch\nreference + shapes", "B")
ax.add_patch(Rectangle((0.687, 0.775), 0.111, 0.085, fc="#1E2A26", ec="none"))
ax.text(0.692, 0.845, "class Model:", fontsize=6.3, color="#9FE0C4", family="monospace", va="top")
ax.text(0.692, 0.822, "  gelu(x + b)", fontsize=6.3, color="#FFFFFF", family="monospace", va="top")
ax.text(0.692, 0.799, "  shape [4096, 4096]", fontsize=5.6, color="#B8C7C1", family="monospace", va="top")
box(0.825, 0.70, 0.155, 0.225, "Kernel generator", "Qwen3-1.7B + LoRA\n1 greedy + 2 sampled", "B", hi=True)
for k in range(5):
    ax.add_patch(FancyBboxPatch((0.84 + k * 0.004, 0.775 + k * 0.016), 0.07, 0.012, boxstyle="round,pad=0,rounding_size=0.003",
                                fc="#0B6E4F", alpha=0.35 + 0.12 * k, ec="none"))
ax.text(0.955, 0.81, "Triton\nkernels", ha="center", va="center", fontsize=6.8, color=PAN["B"][1], fontweight="bold")
box(0.825, 0.52, 0.155, 0.15, "Strict checker", None, "B")
for k, lab in enumerate(["hidden inputs x1, x3, x0.01, -x", "2 shapes · train + eval", "launch count · banned code"]):
    ax.text(0.833, 0.615 - k * 0.028, "✓ " + lab, fontsize=6.9, color=INK, va="center")
ax.text(0.9025, 0.53, "9/9 planted cheats caught", ha="center", fontsize=6.9, color=PAN["B"][1], fontweight="bold")
box(0.675, 0.52, 0.135, 0.15, "Benchmark", None, "B")
a = inset(0.69, 0.535, 0.105, 0.085)
a.bar([0, 1, 2], [1.0, 0.7, 0.45], color=["#B9B9B3", "#8FA9A0", "#0B6E4F"], width=0.6)
for k, lab in enumerate(["eager", "compile", "ours"]):
    a.text(k, 0.04, lab, ha="center", fontsize=5.6, color="white" if k == 2 else INK, rotation=90, va="bottom")
a.text(1.0, 1.08, "time", fontsize=5.8, color=MUTED, ha="center"); a.set_ylim(0, 1.25)
box(0.515, 0.52, 0.145, 0.15, "Hot-swap", None, "B", hi=True)
a = inset(0.527, 0.535, 0.121, 0.085)
st = np.r_[np.full(30, 1.0), np.full(30, 0.8)] + 0.02 * rng.standard_normal(60)
a.plot(st, color="#0B6E4F", lw=1); a.axvline(30, color="#C0504D", ls="--", lw=0.8)
a.text(31, 1.07, "swap", fontsize=5.8, color="#C0504D"); a.text(1, 0.72, "step time", fontsize=5.8, color=MUTED); a.set_ylim(0.68, 1.15)
arrow((0.66, 0.81), (0.675, 0.81)); arrow((0.81, 0.81), (0.825, 0.81))
arrow((0.9025, 0.70), (0.9025, 0.672), label="k candidates", lpos=(0.935, 0.686), fs=7)
arrow((0.825, 0.595), (0.81, 0.595)); arrow((0.675, 0.595), (0.66, 0.595))
arrow((0.79, 0.67), (0.835, 0.70), color=PAN["B"][1], ls="--", rad=-0.3, label="refine x2", lpos=(0.762, 0.685), fs=6.8)

# the two agents meet
arrow((0.485, 0.86), (0.515, 0.86), color="#0B6E4F", lw=2.2, label="trigger", lpos=(0.50, 0.878), fs=6.8)
arrow((0.515, 0.555), (0.485, 0.555), color="#0B6E4F", lw=2.2, label="measured speed-up", lpos=(0.47, 0.532), fs=6.8, ha="right")

# ======================= C. self-improvement
panel(0.008, 0.015, 0.63, 0.455, "C", "SELF-IMPROVEMENT (RSI): offline, between rounds", tx=0.04)
cy, ch = 0.06, 0.33
box(0.02, cy, 0.105, ch, "Verified\nkernels", "every run's\nchecked kernels", "C")
for r in range(3):
    for c in range(3):
        ax.add_patch(Rectangle((0.033 + c * 0.028, 0.2 + r * 0.035), 0.022, 0.026, fc="#E9D8B8", ec="#9A6A1E", lw=0.5))
        ax.text(0.044 + c * 0.028, 0.213 + r * 0.035, "✓", ha="center", va="center", fontsize=6.5, color="#0B6E4F")
box(0.14, cy, 0.105, ch, "Training\nset", "fastest correct,\nown format,\n+ replay", "C")
for k in range(4):
    ax.add_patch(Rectangle((0.155, 0.19 + k * 0.03), 0.075, 0.02, fc="#E9D8B8" if k % 2 else "#F3E7D1", ec="none"))
box(0.26, cy, 0.19, ch, "Candidate updates (LoRA)", None, "C")
for k, lab in enumerate(["full", "pruned by contribution", "grown (more rank)", "layer-selected"]):
    ax.add_patch(FancyBboxPatch((0.27, 0.29 - k * 0.04), 0.075, 0.03, boxstyle="round,pad=0,rounding_size=0.006", fc="#F3E7D1", ec="#9A6A1E", lw=0.6))
    ax.text(0.3075, 0.305 - k * 0.04, lab, ha="center", va="center", fontsize=6.0)
a = inset(0.352, 0.13, 0.09, 0.18)
acc = [57.3, 56.7, 59.2, 58.0, 57.3, 65.0, 65.6, 65.0, 65.6, 61.8, 64.3, 53.5, 55.4, 57.3, 61.1, 63.7, 60.5, 60.5, 58.6,
       57.3, 57.3, 57.3, 56.1, 56.7, 59.9, 60.5, 58.0, 61.8]
a.plot(range(1, 29), acc, color="#9A6A1E", lw=1); a.axvspan(5.5, 11.5, color="#9A6A1E", alpha=0.15)
a.axhline(43.3, color="#888", lw=0.6, ls="--"); a.set_ylim(40, 70)
a.set_title("probe accuracy by layer", fontsize=6, color=MUTED, pad=2)
a.text(8.5, 67, "L6-11", fontsize=5.8, ha="center", color="#9A6A1E")
ax.text(0.397, 0.075, "steering directions\nfrom the same layers", ha="center", fontsize=6.6, color=MUTED)
box(0.465, cy, 0.075, ch, "Gate", "320 kernels\npaired test", "C", hi=True)
a = inset(0.472, 0.16, 0.061, 0.14)
a.bar([0, 1], [42.8, 44.4], color=["#B9B9B3", "#9A6A1E"], width=0.6); a.set_ylim(30, 48)
a.text(0, 31, "now", ha="center", fontsize=5.6, rotation=90, va="bottom"); a.text(1, 31, "cand.", ha="center", fontsize=5.6, rotation=90, va="bottom", color="white")
box(0.555, cy, 0.073, ch, "Accept /\nroll back", "official\ncheck", "C")
ax.text(0.5915, 0.25, "✓", ha="center", va="center", fontsize=20, color="#0B6E4F")
ax.text(0.5915, 0.17, "↺", ha="center", va="center", fontsize=18, color="#C0504D")
for a1, b1 in [(0.125, 0.14), (0.245, 0.26), (0.45, 0.465), (0.54, 0.555)]:
    arrow((a1, 0.225), (b1, 0.225))
VK, NW = PAN["C"][1], "#0B6E4F"
ax.plot([0.95, 0.95, 0.03, 0.03], [0.52, 0.484, 0.484, 0.44], color=VK, lw=1.6, ls="--")
arrow((0.03, 0.445), (0.03, 0.392), color=VK)
ax.text(0.52, 0.452, "verified kernels from every run", fontsize=7.2, color=VK, style="italic", ha="center")
ax.plot([0.628, 0.642, 0.642, 0.997, 0.997], [0.30, 0.30, 0.476, 0.476, 0.81], color=NW, lw=1.8)
arrow((0.997, 0.81), (0.982, 0.81), color=NW, lw=1.8)
ax.text(0.94, 0.452, "new weights -> generator", fontsize=7.2, color=NW, style="italic", ha="center")

# ======================= D. results (measured)
panel(0.646, 0.015, 0.346, 0.455, "D", "RESULTS (official / measured)")
specs = [("KernelBench L1, % correct", ["base", "agent"], [38, 49], "%"),
         ("KernelBench L2, of 25", ["start", "taught"], [1, 16], ""),
         ("Goodput, chaos level", ["rule", "RL"], [83.3, 95.5], "")]
for k, (tt, labs, vals, suf) in enumerate(specs):
    a = fig.add_axes([0.668 + k * 0.108, 0.1, 0.085, 0.27])
    a.bar([0, 1], vals, color=["#B9B9B3", PAN["D"][1]], width=0.6)
    for i, v in enumerate(vals):
        a.text(i, v * 1.02, f"{v:g}{suf}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    a.set_ylim(0, max(vals) * 1.25); a.set_xticks([0, 1]); a.set_xticklabels(labs, fontsize=7); a.set_yticks([])
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.set_title(tt, fontsize=7.3, color=INK, pad=4)
ax.text(0.819, 0.035, "L1/L2: official KernelBench, H100 · goodput: simulator, 30 scenarios x 3 seeds",
        ha="center", fontsize=6.4, color=MUTED)

fig.savefig(OUT, dpi=220, facecolor="white")
print("wrote", OUT)

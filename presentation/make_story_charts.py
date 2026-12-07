"""Explainer figures for the story deck (8 Dec): plain-language pictures of the two problems, and result charts
relabelled without internal run names. Numbers are the same as make_deck_charts.py (official KernelBench / logged runs)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_charts")
INK, MUTED, GRID, GREY, GREEN, LIGHT, RED = "#141414", "#6B6B67", "#E6E6E2", "#B8B8B4", "#0B6E4F", "#CFE2DA", "#B3412E"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, fc, ec="none", text=None, tc=INK, fs=15, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=1.5))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs,
                fontweight="bold" if bold else "normal")


# ------------------------------------------------------------ 1. synchronous training: everyone waits for the slowest
fig = plt.figure(figsize=(12, 4.6), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
for panel, (x0, title, slow) in enumerate([(0.2, "Healthy step: all 4 GPUs finish together", None),
                                           (6.2, "One slow GPU: the other 3 sit idle", 2)]):
    ax.text(x0, 4.25, title, fontsize=16, fontweight="bold", color=GREEN if slow is None else RED, va="center")
    maxL = 3.6 if slow is not None else 2.2
    for g in range(4):
        y = 3.3 - g * 0.78
        ax.text(x0, y + 0.27, f"GPU {g + 1}", fontsize=14, va="center", color=INK)
        L = maxL if g == slow else 2.2
        box(ax, x0 + 0.9, y, L, 0.55, GREEN if g != slow else RED, text="compute", tc="white", fs=13)
        s0 = x0 + 0.9 + maxL + 0.08                      # sync starts when the slowest GPU is done
        if s0 - (x0 + 0.9 + L) > 0.3:
            box(ax, x0 + 0.9 + L + 0.08, y, s0 - (x0 + 0.9 + L) - 0.16, 0.55, "#F1E3E0", text="waiting", tc=RED, fs=13)
        box(ax, s0, y, 0.8, 0.55, LIGHT, text="sync", tc=GREEN, fs=13)
ax.text(6.0, 0.15, "Every step ends with a sync (all-reduce): GPUs exchange gradients, so the slowest GPU sets the pace for all.",
        ha="center", fontsize=14, color=MUTED)
fig.savefig(os.path.join(OUT, "sync_step.png"), facecolor="white"); plt.close(fig)

# ------------------------------------------------------------ 2. kernel fusion: memory trips
fig = plt.figure(figsize=(12, 4.6), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")


def arrow(x, y0, y1, label):
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8, mutation_scale=18))
    ax.text(x + 0.12, (y0 + y1) / 2, label, fontsize=13, va="center", color=MUTED)


# left: PyTorch, two kernels
ax.text(0.2, 4.25, "PyTorch: y = gelu(x + b) runs as 2 kernels", fontsize=16, fontweight="bold", color=RED, va="center")
box(ax, 0.4, 2.65, 2.3, 0.75, "#F1E3E0", RED, "kernel 1: add", RED, 14, True)
box(ax, 3.2, 2.65, 2.3, 0.75, "#F1E3E0", RED, "kernel 2: gelu", RED, 14, True)
box(ax, 0.4, 0.75, 5.1, 0.7, "#EFEFEC", MUTED, "GPU memory (slow, far away)", INK, 14)
arrow(0.95, 1.45, 2.65, "read x, b"); arrow(2.05, 2.65, 1.45, "write")
arrow(3.75, 1.45, 2.65, "read"); arrow(4.85, 2.65, 1.45, "write y")
ax.text(2.95, 0.3, "4 trips through memory", ha="center", fontsize=15, fontweight="bold", color=RED)
# right: fused kernel
ax.text(6.4, 4.25, "Fused kernel (what our model writes)", fontsize=16, fontweight="bold", color=GREEN, va="center")
box(ax, 7.1, 2.65, 3.9, 0.75, LIGHT, GREEN, "one kernel: add + gelu in registers", GREEN, 14, True)
box(ax, 6.6, 0.75, 5.0, 0.7, "#EFEFEC", MUTED, "GPU memory (slow, far away)", INK, 14)
arrow(7.9, 1.45, 2.65, "read x, b once"); arrow(10.1, 2.65, 1.45, "write y once")
ax.text(9.1, 0.3, "2 trips: about half the memory traffic", ha="center", fontsize=15, fontweight="bold", color=GREEN)
ax.plot([6.0, 6.0], [0.2, 4.4], color=GRID, lw=1.5)
fig.savefig(os.path.join(OUT, "fusion.png"), facecolor="white"); plt.close(fig)


# ------------------------------------------------------------ result charts, plain labels
def bars(name, title, labels, series, ymax, fmt, size):
    fig, ax = plt.subplots(figsize=size, dpi=220)
    n = len(series); w = 0.8 / n
    for k, (lab, vals, col) in enumerate(series):
        xs = [i + (k - (n - 1) / 2) * w for i in range(len(labels))]
        bs = ax.bar(xs, vals, w * 0.92, color=col, label=lab)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.012, fmt(v), ha="center", va="bottom", fontsize=15, color=INK)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=14)
    ax.set_ylim(0, ymax); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title(title, color=MUTED, fontsize=14, loc="left", pad=12)
    if n > 1:
        ax.legend(frameon=False, loc="upper left", fontsize=14)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name)); plt.close(fig)


bars("l1_story.png", "Official KernelBench Level 1: % of 100 problems",
     ["Model we\nstarted from", "After our\nGRPO training", "Our full agent\n(check + retry)"],
     [("Correct", [38, 42, 49], GREY), ("Faster than torch.compile", [3, 3, 9], GREEN)], 60, lambda v: f"{v:.0f}%", (7.8, 5.3))
bars("l2_story.png", "Official KernelBench Level 2 (problems 1-25): correct kernels",
     ["Start", "Add a rule\nto the prompt", "Teach by\nexample"],
     [("Correct of 25", [1, 1, 16], GREEN)], 20, lambda v: f"{v:.0f}", (7.8, 5.3))
bars("rsi_story.png", "Gate test: % correct of 320 kernels (80 tasks x 4)",
     ["Current\nmodel", "Full\nupdate", "Pruned", "Grown", "Only layers\n6-11"],
     [("Correct", [45.0, 43.1, 46.6, 44.1, 50.3], GREEN)], 60, lambda v: f"{v:.1f}", (7.8, 5.3))
print("wrote sync_step.png fusion.png l1_story.png l2_story.png rsi_story.png")

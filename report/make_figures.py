"""Draw the two diagrams of the report (the others are screenshots / video frames)."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
for f in glob.glob(os.path.join(HERE, "..", "presentation", "build", "fonts", "*.ttf")):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "IBM Plex Sans", "font.size": 11})
INK, MUTED, EDGE, ACCENT = "#0F1A24", "#556270", "#9AA4AE", "#2a78d6"


def box(ax, x, y, w, h, title, lines=(), accent=False, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#e8f1fb" if accent else "white", ec=ACCENT if accent else EDGE,
                                lw=1.8 if accent else 1.2))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", weight="bold", color=INK)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.66 - 0.27 * i, line, ha="center", va="center", fontsize=fs, color=MUTED)


def arrow(ax, a, b, text=None, off=(0, 0.12), rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=EDGE, lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center",
                fontsize=9, color=MUTED)


def loop():
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 15); ax.set_ylim(0.2, 4.2); ax.axis("off")
    steps = [("Measure", ["speed vs own normal,", "heartbeat age,", "share, link time"]),
             ("Featurise", ["33 numbers,", "smoothed, with", "memory of slowness"]),
             ("Mask", ["drop actions that", "change nothing"]),
             ("Decide", ["RL policy (PPO),", "0.17 ms each"]),
             ("Act", ["wait, rebalance,", "compensate,", "evict, readmit"])]
    w, gap = 2.64, 0.4
    xs = [0.1 + i * (w + gap) for i in range(5)]
    for i, (t, lines) in enumerate(steps):
        box(ax, xs[i], 2.2, w, 1.7, t, lines, accent=(t == "Decide"), fs=8.5)
        if i:
            arrow(ax, (xs[i] - gap, 3.05), (xs[i], 3.05))
    ax.plot([xs[4] + w / 2, xs[4] + w / 2, xs[0] + w / 2], [2.2, 1.2, 1.2], color=EDGE, lw=1.2)
    arrow(ax, (xs[0] + w / 2, 1.2), (xs[0] + w / 2, 2.2))
    ax.text(7.5, 0.75, "the cluster runs the next training step; repeat", ha="center", fontsize=9.5, color=MUTED)
    fig.savefig(os.path.join(HERE, "figures", "agent_loop.png"), dpi=200, bbox_inches="tight", facecolor="white")


def dp_step():
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.set_xlim(0, 15); ax.set_ylim(0.3, 6.3); ax.axis("off")
    box(ax, 0.4, 4.4, 4.2, 1.6, "Apple M2 Mac", ["MLX + mlx-lm", "frozen 4-bit model (MLX file)", "LoRA gradient from its slice"])
    box(ax, 5.4, 4.4, 4.2, 1.6, "Windows laptop 1", ["PyTorch + CUDA", "same MLX file, read by our layer", "LoRA gradient from its slice"])
    box(ax, 10.4, 4.4, 4.2, 1.6, "Windows laptop 2", ["PyTorch + CUDA", "same MLX file, read by our layer", "LoRA gradient from its slice"])
    box(ax, 2.4, 1.9, 10.2, 1.4, "Shared layout + weighted all-reduce (gloo)",
        ["same names, order and orientation; each gradient scaled by its share s_i / B",
         "then the same AdamW step on every machine, checksum every N steps"], accent=True)
    for cx in (2.5, 7.5, 12.5):
        arrow(ax, (cx, 4.4), (cx if cx == 7.5 else (3.4 if cx < 7 else 11.6), 3.3))
    ax.text(7.5, 0.7, "every step: about 20 MB of LoRA gradients per machine (Qwen2.5-1.5B, rank 8)",
            ha="center", fontsize=9.5, color=MUTED)
    fig.savefig(os.path.join(HERE, "figures", "dp_step.png"), dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    loop()
    dp_step()

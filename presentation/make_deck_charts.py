"""Deck charts as images (7 Dec): Keynote and some PDF converters drop PowerPoint's native charts, images show
everywhere. Same numbers as the former native charts in build_final_deck.js; editorial style (ink, grey, one green)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_charts")
os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID, GREY, GREEN = "#141414", "#6B6B67", "#E6E6E2", "#B8B8B4", "#0B6E4F"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 13, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def finish(fig, ax, title, name, legend=True):
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title(title, color=MUTED, fontsize=13, loc="left", pad=12)
    if legend:
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=220)
    plt.close(fig)


def bars(name, title, labels, series, ymax, fmt, size=(7.6, 5.2)):
    fig, ax = plt.subplots(figsize=size)
    n = len(series); w = 0.8 / n
    for k, (lab, vals, col) in enumerate(series):
        xs = [i + (k - (n - 1) / 2) * w for i in range(len(labels))]
        bs = ax.bar(xs, vals, w * 0.92, color=col, label=lab)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.012, fmt(v), ha="center", va="bottom", fontsize=11, color=INK)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_ylim(0, ymax)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    finish(fig, ax, title, name, legend=n > 1)


bars("cluster.png", "Goodput, % of Oracle (30 unseen scenarios per level, 3 seeds)", ["easy", "realistic", "hard", "chaos"],
     [("Best simple rule", [97.9, 95.3, 92.9, 83.3], GREY), ("RL agent", [97.1, 94.7, 96.1, 95.5], GREEN)], 110, lambda v: f"{v:.1f}")
bars("l1.png", "% of 100 problems (H100 SXM, fp32, tolerance 1e-4)",
     ["Base model\n(1 try)", "After GRPO\n(1 try)", "v3b\n(1 try)", "Agent\n(5 tries)"],
     [("Correct", [38, 42, 41, 49], GREY), ("Faster than torch.compile", [3, 3, 6, 9], GREEN)], 60, lambda v: f"{v:.0f}%", (8.0, 5.3))
bars("l2.png", "Official KernelBench L2, problems 1-25, correct kernels",
     ["Round 2", "+ prompt\nrule", "v1 full\nfine-tune", "v2 LoRA\n+ replay", "v3a", "v3b", "v3b\n+ GRPO"],
     [("Correct of 25", [1, 1, 16, 6, 6, 7, 7], GREEN)], 20, lambda v: f"{v:.0f}", (8.0, 5.3))
bars("rsi.png", "% correct of 320 kernels (80 tasks x 4), round with 72 training kernels",
     ["Current", "Full", "Pruned", "Grown", "Layer-\nselected"],
     [("Correct, decision test", [45.0, 43.1, 46.6, 44.1, 50.3], GREEN)], 60, lambda v: f"{v:.1f}", (7.6, 5.3))

acc = [57.3, 56.7, 59.2, 58.0, 57.3, 65.0, 65.6, 65.0, 65.6, 61.8, 64.3, 53.5, 55.4, 57.3, 61.1, 63.7, 60.5, 60.5, 58.6,
       57.3, 57.3, 57.3, 56.1, 56.7, 59.9, 60.5, 58.0, 61.8]
fig, ax = plt.subplots(figsize=(7.6, 5.3))
ax.plot(range(1, 29), acc, color=GREEN, lw=2, marker="o", ms=5, label="Probe accuracy")
ax.plot(range(1, 29), [43.3] * 28, color=GREY, lw=2, label="Majority baseline")
ax.axvspan(5.5, 11.5, color=GREEN, alpha=0.07)
ax.set_xlabel("Decoder layer"); ax.set_ylim(35, 70); ax.set_xticks(range(1, 29, 3))
finish(fig, ax, "Correct vs crash vs wrong, per layer (157 held-out kernels)", "layers.png")
print("charts in", OUT)

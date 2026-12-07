"""Figures for the end-semester report (7 Dec 2026). Every number is an official KernelBench result or a logged,
properly sized experiment from docs/research/2026-12-05-vast-results.md."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


def bars_l1():
    names = ["Base model\n(1 try)", "After GRPO\n(1 try)", "v3b\n(1 try)", "Agent\n(5 tries)"]
    correct = [38, 42, 41, 49]
    fast = [3, 3, 6, 9]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = range(len(names)); w = 0.36
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], correct, w, color=BLUE, label="Correct (fast_0)")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], fast, w, color=ORANGE, label="Faster than torch.compile (fast_1)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.0f}%", ha="center", color=INK, fontsize=10)
    ax.set_xticks(list(x)); ax.set_xticklabels(names)
    ax.set_ylabel("% of 100 KernelBench L1 problems"); ax.set_ylim(0, 58)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Official KernelBench Level 1 (H100 SXM, fp32, tolerance 1e-4)", color=INK, fontsize=12)
    save(fig, "f_l1.png")


def bars_l2():
    names = ["Round 2\nmodel", "+ prompt\nrule", "v1: full\nfine-tune", "v2: LoRA\n+ replay", "v3a", "v3b", "v3b\n+ GRPO"]
    vals = [1, 1, 16, 6, 6, 7, 7]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bs = ax.bar(range(len(names)), vals, 0.6, color=[BLUE if v != 16 else ORANGE for v in vals])
    for b in bs:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.0f}/25", ha="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_ylabel("Correct kernels (problems 1-25)"); ax.set_ylim(0, 19)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Official KernelBench Level 2: teaching the fusion strategy by example", color=INK, fontsize=12)
    ax.text(2, 17.6, "L1 fell to 8%", ha="center", color=MUTED, fontsize=9)
    save(fig, "f_l2.png")


def interp():
    lam = [0, 0.25, 0.5, 0.75, 1.0]
    l1 = [70, 72.5, 52.5, 16.25, 17.5]
    l2 = [30, 26.7, 93.3, 100, 93.3]          # tasks with a correct kernel, of 30 held-out L2-style problems
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lam, l1, color=BLUE, lw=2, marker="o", ms=7, label="Single-op skill (L1-style selection tasks, pass@1)")
    ax.plot(lam, l2, color=ORANGE, lw=2, marker="o", ms=7, label="Fusion skill (held-out L2-style tasks solved)")
    ax.set_xlabel("λ  (share of the fusion-trained weights)"); ax.set_ylabel("%"); ax.set_ylim(0, 108)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title("Weight interpolation: a smooth trade-off between the two skills", color=INK, fontsize=12)
    save(fig, "f_interp.png")


def layerscan():
    acc = [0.573, 0.567, 0.592, 0.58, 0.573, 0.65, 0.656, 0.65, 0.656, 0.618, 0.643, 0.535, 0.554, 0.573, 0.611, 0.637,
           0.605, 0.605, 0.586, 0.573, 0.573, 0.573, 0.561, 0.567, 0.599, 0.605, 0.58, 0.618]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(range(1, 29), [a * 100 for a in acc], color=BLUE, lw=2, marker="o", ms=5)
    ax.axhline(43.3, color=MUTED, lw=1.2, ls="--"); ax.text(27.6, 45, "majority baseline 43.3%", ha="right", color=MUTED, fontsize=9)
    ax.axvspan(5.5, 11.5, color=BLUE, alpha=0.08)
    ax.text(8.5, 68.5, "layers 6-11", ha="center", color=INK, fontsize=9)
    ax.set_xlabel("Decoder layer"); ax.set_ylabel("Probe accuracy (%)"); ax.set_ylim(38, 72)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("Where the model 'knows' a kernel will be correct (157 held-out kernels)", color=INK, fontsize=12)
    save(fig, "f_layerscan.png")


def rsi():
    names = ["Current\nmodel", "Full\nupdate", "Pruned by\ncontribution", "Grown", "Layers from\nlayer scan", "GLM\nteacher"]
    vals = [42.8, 42.2, 40.9, 40.6, 44.4, 33.1]
    fig, ax = plt.subplots(figsize=(8, 4))
    bs = ax.bar(range(len(names)), vals, 0.6, color=[MUTED] + [BLUE] * 4 + [ORANGE])
    for b, v in zip(bs, vals):
        ax.text(b.get_x() + b.get_width() / 2, v - 3.2, f"{v:.1f}%", ha="center", color="white", fontsize=10, fontweight="bold")
    ax.axhline(42.8, color=MUTED, lw=1, ls="--")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
    ax.set_ylabel("Correct, decision test (320 kernels)"); ax.set_ylim(0, 52)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.set_title("RSI round 1 candidates: none significantly better; teacher significantly worse (p = 0.0045)", color=INK, fontsize=11)
    save(fig, "f_rsi.png")


if __name__ == "__main__":
    bars_l1(); bars_l2(); interp(); layerscan(); rsi()
    print("figures written")

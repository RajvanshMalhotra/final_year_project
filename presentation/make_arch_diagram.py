"""System architecture figures, research-poster style, split over two slides so nothing is cramped:
  arch_agents.png: A. goodput mode (cluster agent) above B. MFU mode (kernel agent), and how they connect
  arch_rsi.png:    C. self-improvement loop
Glyph plots are schematic (no axis numbers), except the layer-probe curve and the gate bars, which are measured.
Everything drawn exists in the code: demo/ (cluster agent), kernel_agent/ (generator, checker, mfu_demo, expit gate)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_charts")
INK, MUTED, GREEN, RED = "#1B1B1B", "#55554F", "#0B6E4F", "#C0504D"
PAN = {"A": ("#EEF3FA", "#2F5D8C"), "B": ("#EBF5F0", "#0B6E4F"), "C": ("#F8F2E7", "#9A6A1E")}
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})
rng = np.random.default_rng(1)


class Fig:
    def __init__(self, w=11.6, h=5.57):
        self.fig = plt.figure(figsize=(w, h), dpi=220)
        self.ax = self.fig.add_axes([0, 0, 1, 1]); self.ax.set_xlim(0, 1); self.ax.set_ylim(0, 1); self.ax.axis("off")

    def panel(self, x, y, w, h, key, title, sub, tx=0.014):
        fill, edge = PAN[key]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fill, ec=edge, lw=1.3))
        self.ax.text(x + tx, y + h - 0.03, f"{key}.  {title}", ha="left", va="top", fontsize=14, fontweight="bold", color=edge)
        self.ax.text(x + w - 0.014, y + h - 0.035, sub, ha="right", va="top", fontsize=10.5, color=MUTED, style="italic")

    def box(self, x, y, w, h, title, sub=None, key="A", hi=False):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.01",
                                         fc="#FFFDF5" if hi else "#FFFFFF", ec=PAN[key][1], lw=2.0 if hi else 1.1))
        self.ax.text(x + w / 2, y + h - 0.03, title, ha="center", va="top", fontsize=12, fontweight="bold", color=INK)
        if sub:
            self.ax.text(x + w / 2, y + 0.025, sub, ha="center", va="bottom", fontsize=9.6, color=MUTED, linespacing=1.3)

    def arrow(self, p, q, color="#4A4A46", ls="-", rad=0.0, lw=1.8):
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, color=color, lw=lw, linestyle=ls,
                                          connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))

    def label(self, x, y, s, color=MUTED, ha="center", fs=10):
        self.ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color, style="italic")

    def inset(self, x, y, w, h):
        a = self.fig.add_axes([x, y, w, h]); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color("#C9C9C3"); s.set_linewidth(0.6)
        return a

    def save(self, name):
        self.fig.savefig(os.path.join(HERE, name), dpi=220, facecolor="white")
        plt.close(self.fig)


# ============================================================ slide 1: the two agents
f = Fig()
ax = f.ax
# ---- A. goodput mode (top band)
AY, AH = 0.545, 0.445
f.panel(0.008, AY, 0.984, AH, "A", "GOODPUT MODE: cluster agent", "runs every training step", tx=0.03)
by, bh = AY + 0.075, 0.27
X = {"cl": 0.03, "de": 0.255, "ag": 0.48, "ac": 0.705}
W = 0.18
f.box(X["cl"], by, W, bh, "Mixed-GPU cluster", "data parallel, all-reduce", "A")
for i, (lab, c) in enumerate([("GPU A", "#2F5D8C"), ("GPU B", "#6B97C6"), ("GPU C   slowing", RED)]):
    yy = by + 0.148 - i * 0.045
    ax.add_patch(FancyBboxPatch((X["cl"] + 0.025, yy), W - 0.05, 0.034, boxstyle="round,pad=0,rounding_size=0.006", fc=c, ec="none"))
    ax.text(X["cl"] + W / 2, yy + 0.017, lab, ha="center", va="center", fontsize=9.5, color="white", fontweight="bold")
f.box(X["de"], by, W, bh, "Detector", "each node vs its own normal", "A")
a = f.inset(X["de"] + 0.02, by + 0.075, W - 0.04, 0.11)
t = np.linspace(0, 1, 60)
for c, drift in [("#2F5D8C", 0), ("#6B97C6", 0), (RED, 1)]:
    a.plot(t, 1 + 0.025 * rng.standard_normal(60) + drift * 0.6 * np.clip((t - 0.55) * 3, 0, 1), color=c, lw=1.2)
a.axhline(1.1, color="#999", ls="--", lw=0.8); a.set_ylim(0.88, 1.72)
a.text(0.02, 1.6, "step time", fontsize=8, color=MUTED)
f.box(X["ag"], by, W, bh, "Cluster agent (RL)", "Maskable-PPO · 0.17 ms", "A", hi=True)
layers = [(X["ag"] + 0.05, 4), (X["ag"] + 0.09, 5), (X["ag"] + 0.13, 3)]
for li, (xx, n) in enumerate(layers):
    for k in range(n):
        yy = by + 0.128 - (n - 1) * 0.0135 + k * 0.027
        if li < 2:
            x2, n2 = layers[li + 1]
            for m in range(n2):
                ax.plot([xx, x2], [yy, by + 0.128 - (n2 - 1) * 0.0135 + m * 0.027], color="#B5C7DB", lw=0.5, zorder=1)
        ax.add_patch(Circle((xx, yy), 0.0065, fc=GREEN if li == 2 else PAN["A"][1], ec="white", lw=0.6, zorder=2))
f.box(X["ac"], by, 0.265, bh, "Actions", "chosen every step", "A")
for i, (lab, hi) in enumerate([("wait", 0), ("rebalance", 0), ("compensate", 1), ("evict", 0), ("readmit", 0)]):
    col, row = i % 2, i // 2
    xx, yy = X["ac"] + 0.02 + col * 0.118, by + 0.152 - row * 0.045
    ax.add_patch(FancyBboxPatch((xx, yy), 0.106, 0.038, boxstyle="round,pad=0,rounding_size=0.01", fc=GREEN if hi else "#DCE7F3", ec="none"))
    ax.text(xx + 0.053, yy + 0.019, lab, ha="center", va="center", fontsize=9.5, color="white" if hi else INK, fontweight="bold" if hi else None)
mid = by + bh / 2
f.arrow((X["cl"] + W, mid), (X["de"], mid)); f.arrow((X["de"] + W, mid), (X["ag"], mid)); f.arrow((X["ag"] + W, mid), (X["ac"], mid))
f.label((X["ag"] + W + X["ac"]) / 2, mid + 0.025, "action")
ax.plot([X["ac"] + 0.1, X["ac"] + 0.1, X["cl"] + 0.13], [by, by - 0.025, by - 0.025], color="#4A4A46", lw=1.8)
f.arrow((X["cl"] + 0.13, by - 0.025), (X["cl"] + 0.13, by))
f.label(0.45, by - 0.047, "applied to the running job; training continues", fs=9.5)

# ---- B. MFU mode (bottom band); flows right to left, so Profiler sits under Actions and Hot-swap under the cluster
BY, BH = 0.01, 0.445
fill, edge = PAN["B"]
ax.add_patch(FancyBboxPatch((0.008, BY), 0.984, BH, boxstyle="round,pad=0,rounding_size=0.012", fc=fill, ec=edge, lw=1.3))
ax.text(0.038, BY + 0.045, "B.  MFU MODE: kernel agent", ha="left", va="center", fontsize=14, fontweight="bold", color=edge)
ax.text(0.978, BY + 0.045, "runs on demand, when the agent chooses compensate", ha="right", va="center", fontsize=10.5,
        color=MUTED, style="italic")
by2, bh2 = BY + 0.09, 0.27
W2, G2 = 0.14, 0.0225
xb = [0.03 + i * (W2 + G2) for i in range(6)]
P = {"hs": 0, "be": 1, "ch": 2, "ge": 3, "ta": 4, "pr": 5}
x = lambda k: xb[P[k]]
f.box(x("pr"), by2, W2, bh2, "Profiler", "slowest op in the job", "B")
a = f.inset(x("pr") + 0.015, by2 + 0.075, W2 - 0.03, 0.11)
vals = [0.5, 0.14, 0.22, 0.08]
a.barh(range(4), vals, color=["#A9C7BB", GREEN, "#A9C7BB", "#A9C7BB"], height=0.6)
for k, (lab, v) in enumerate(zip(["matmul", "bias + GELU", "attention", "norm"], vals)):
    a.text(v + 0.03, k, lab, va="center", fontsize=7.5, color=INK, fontweight="bold" if k == 1 else None)
a.set_xlim(0, 1); a.invert_yaxis()
f.box(x("ta"), by2, W2, bh2, "Task builder", "op -> PyTorch reference", "B")
ax.add_patch(Rectangle((x("ta") + 0.015, by2 + 0.085), W2 - 0.03, 0.095, fc="#1E2A26", ec="none"))
ax.text(x("ta") + 0.024, by2 + 0.163, "class Model:", fontsize=8.5, color="#9FE0C4", family="monospace", va="top")
ax.text(x("ta") + 0.024, by2 + 0.128, "  gelu(x + b)", fontsize=8.5, color="#FFFFFF", family="monospace", va="top")
f.box(x("ge"), by2, W2, bh2, "Kernel generator", "Qwen3-1.7B + LoRA", "B", hi=True)
for k in range(4):
    ax.add_patch(FancyBboxPatch((x("ge") + 0.015 + k * 0.004, by2 + 0.08 + k * 0.025), 0.06, 0.016,
                                boxstyle="round,pad=0,rounding_size=0.003", fc=GREEN, alpha=0.35 + 0.17 * k, ec="none"))
ax.text(x("ge") + 0.112, by2 + 0.12, "Triton\nkernels", ha="center", va="center", fontsize=9, color=GREEN, fontweight="bold")
f.box(x("ch"), by2, W2, bh2, "Strict checker", "9/9 planted cheats caught", "B")
for k, lab in enumerate(["hidden inputs", "two shapes", "train + eval", "launch count", "banned code"]):
    ax.text(x("ch") + 0.025, by2 + 0.178 - k * 0.026, "✓  " + lab, fontsize=9, va="center", color=INK)
f.box(x("be"), by2, W2, bh2, "Benchmark", "vs torch.compile", "B")
a = f.inset(x("be") + 0.025, by2 + 0.09, W2 - 0.05, 0.095)
a.bar([0, 1, 2], [1.0, 0.7, 0.45], color=["#BDBDB7", "#8FA9A0", GREEN], width=0.6); a.set_ylim(0, 1.25)
a.set_xticks([0, 1, 2]); a.set_xticklabels(["eager", "compile", "ours"], fontsize=8); a.tick_params(length=0, pad=2)
a.set_title("kernel time", fontsize=7.5, color=MUTED, pad=2)
f.box(x("hs"), by2, W2, bh2, "Hot-swap", "into the running job", "B", hi=True)
a = f.inset(x("hs") + 0.015, by2 + 0.075, W2 - 0.03, 0.11)
st = np.r_[np.full(30, 1.0), np.full(30, 0.8)] + 0.02 * rng.standard_normal(60)
a.plot(st, color=GREEN, lw=1.2); a.axvline(30, color=RED, ls="--", lw=0.9); a.set_ylim(0.7, 1.15)
a.text(32, 1.08, "swap", fontsize=7.5, color=RED); a.text(1, 0.74, "step time", fontsize=7.5, color=MUTED)
mid2 = by2 + bh2 / 2
for i in range(5, 0, -1):                      # profiler -> ... -> hot-swap, right to left
    f.arrow((xb[i], mid2), (xb[i - 1] + W2, mid2))
# make it faster: benchmark -> generator, above the boxes
top2 = by2 + bh2
ax.plot([x("be") + W2 / 2, x("be") + W2 / 2, x("ge") + W2 / 2], [top2, top2 + 0.022, top2 + 0.022], color=GREEN, lw=1.6, ls="--")
f.arrow((x("ge") + W2 / 2, top2 + 0.022), (x("ge") + W2 / 2, top2), color=GREEN, ls="--", lw=1.6)
f.label(x("ch") + W2 / 2, top2 + 0.042, "make it faster: measured speed fed back, 2 more tries", color=GREEN, fs=9)

# ---- where the two agents meet: two straight vertical arrows
cx = x("pr") + W2 / 2                           # under Actions
f.arrow((cx, by), (cx, top2), color=GREEN, lw=2.4)
f.label(cx - 0.012, 0.5 * (by + top2), "compensate:\nprofile the job", color=GREEN, ha="right", fs=10)
sx = X["cl"] + 0.05                             # hot-swap up into the cluster
f.arrow((sx, top2), (sx, by), color=GREEN, lw=2.4)
f.label(sx + 0.012, 0.5 * (by + top2), "faster kernel swapped in;\nmeasured speed-up reported", color=GREEN, ha="left", fs=10)
f.save("arch_agents.png")

# ============================================================ slide 2: self-improvement
f = Fig()
ax = f.ax
f.panel(0.008, 0.01, 0.984, 0.98, "C", "SELF-IMPROVEMENT (RSI) of the kernel generator",
        "offline, between rounds: learn only from verified kernels, keep only real gains")
cy, ch = 0.2, 0.56
W3, G3 = 0.16, 0.03
xc = [0.04 + i * (W3 + G3) for i in range(5)]
f.box(xc[0], cy, W3, ch, "Verified kernels", "every run's checked\nkernels and timings", "C")
for r in range(3):
    for c in range(3):
        ax.add_patch(Rectangle((xc[0] + 0.025 + c * 0.04, cy + 0.2 + r * 0.075), 0.032, 0.055, fc="#EEDFC2", ec="#9A6A1E", lw=0.6))
        ax.text(xc[0] + 0.041 + c * 0.04, cy + 0.2275 + r * 0.075, "✓", ha="center", va="center", fontsize=10, color=GREEN)
f.box(xc[1], cy, W3, ch, "Training set", "fastest correct kernel per task,\nmodel's own reply format,\nreplay of old skills", "C")
for k in range(4):
    ax.add_patch(Rectangle((xc[1] + 0.025, cy + 0.22 + k * 0.055), W3 - 0.05, 0.035, fc="#EEDFC2" if k % 2 else "#F4E9D5", ec="none"))
f.box(xc[2], cy, W3, ch, "Candidate updates", "LoRA on the generator", "C")
for k, lab in enumerate(["full update", "pruned by contribution", "grown (more rank)", "layer-selected (L6-11)"]):
    ax.add_patch(FancyBboxPatch((xc[2] + 0.015, cy + 0.38 - k * 0.07), W3 - 0.03, 0.05, boxstyle="round,pad=0,rounding_size=0.008",
                                fc="#F4E9D5", ec="#9A6A1E", lw=0.7))
    ax.text(xc[2] + W3 / 2, cy + 0.405 - k * 0.07, lab, ha="center", va="center", fontsize=9.5)
f.box(xc[3], cy, W3, ch, "Gate", "320 kernels, paired test;\nmore tasks must improve\nthan worsen", "C", hi=True)
a = f.inset(xc[3] + 0.035, cy + 0.2, W3 - 0.07, 0.24)
a.bar([0, 1], [42.8, 44.4], color=["#BDBDB7", "#9A6A1E"], width=0.6); a.set_ylim(30, 48)
a.set_xticks([0, 1]); a.set_xticklabels(["current", "candidate"], fontsize=8.5); a.tick_params(length=0, pad=3)
for k, v in enumerate([42.8, 44.4]):
    a.text(k, v + 0.4, f"{v}%", ha="center", fontsize=9, fontweight="bold")
f.box(xc[4], cy, W3, ch, "Accept or roll back", "official KernelBench check", "C")
ax.text(xc[4] + W3 / 2, cy + 0.36, "✓  accept", ha="center", va="center", fontsize=15, color=GREEN, fontweight="bold")
ax.text(xc[4] + W3 / 2, cy + 0.24, "↺  roll back", ha="center", va="center", fontsize=15, color=RED, fontweight="bold")
for i in range(4):
    f.arrow((xc[i] + W3, cy + ch / 2), (xc[i + 1], cy + ch / 2))
f.arrow((xc[0] + W3 / 2, 0.86), (xc[0] + W3 / 2, cy + ch), color="#9A6A1E", ls="--")
f.label(xc[0] + W3 / 2 + 0.01, 0.875, "from MFU mode: verified kernels of every run", color="#9A6A1E", ha="left", fs=10)
f.arrow((xc[4] + W3 / 2, cy), (xc[4] + W3 / 2, 0.07), color=GREEN, lw=2.2)
f.label(xc[4] + W3 / 2 - 0.01, 0.075, "accepted weights become the next kernel generator", color=GREEN, ha="right", fs=10)
f.save("arch_rsi.png")
print("wrote arch_agents.png, arch_rsi.png")

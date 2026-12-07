"""'System at a glance' figure: nested circles (setting -> our system -> cluster agent -> kernel agent -> self-improvement),
each with a one-line explanation on the left. Shown near the start of the talk."""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "deck_charts", "overview.png")
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"]})
W, H = 11.6, 5.57
fig = plt.figure(figsize=(W, H), dpi=220)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

LEVELS = [  # (ring label, left title, left description, fill, text colour)
    ("Distributed training", "Distributed GPU training",
     "Many GPUs train one model together; one slow or\ncrashed GPU makes all the others wait.", "#EDF3F0", "#1B1B1B"),
    ("Our system", "Autonomous GPU cluster optimization",
     "Our system: agents watch the training job and fix\nproblems by themselves, without a human.", "#CFE2DA", "#1B1B1B"),
    ("Goodput mode", "Goodput mode: cluster agent (RL)",
     "Keeps every GPU useful: wait, rebalance, evict,\nreadmit, or compensate with a faster kernel.", "#98C4B3", "#1B1B1B"),
    ("MFU mode", "MFU mode: kernel agent",
     "Makes each GPU compute faster: a 1.7B model writes\nTriton kernels; a strict checker verifies them.", "#4E9A80", "#FFFFFF"),
    ("Self-\nimprovement", "Self-improvement (RSI)",
     "The kernel model learns from its own verified\nkernels; a 320-kernel gate keeps only real gains.", "#0B6E4F", "#FFFFFF"),
]
cx, base = 8.55, 0.18
radii = [2.62, 2.17, 1.72, 1.27, 0.8]
label_y = []
for (ring, _, _, fill, tc), r in zip(LEVELS, radii):
    ax.add_patch(Circle((cx, base + r), r, fc=fill, ec="white", lw=2.5))
for i, ((ring, _, _, fill, tc), r) in enumerate(zip(LEVELS, radii)):
    y = base + 2 * r - (0.26 if i < 4 else r)        # in the band at the top of each ring; innermost: centred
    label_y.append(y)
    ax.text(cx, y, ring, ha="center", va="center", fontsize=12.5 if i < 4 else 12, fontweight="bold", color=tc,
            linespacing=1.1)

rows = [4.95, 3.95, 2.95, 1.95, 0.95]
for i, ((ring, title, desc, fill, tc), y) in enumerate(zip(LEVELS, rows)):
    ax.add_patch(Circle((0.38, y + 0.03), 0.13, fc=fill if i else "#CFE2DA", ec="#0B6E4F", lw=1.2))
    ax.text(0.38, y + 0.03, str(i + 1), ha="center", va="center", fontsize=10, fontweight="bold",
            color="#FFFFFF" if i >= 3 else "#0B6E4F")
    ax.text(0.65, y + 0.17, title, ha="left", va="center", fontsize=13.5, fontweight="bold", color="#0B6E4F")
    ax.text(0.65, y - 0.25, desc, ha="left", va="center", fontsize=10.5, color="#3E3E3A", linespacing=1.3)
    # leader line from the text block to the ring label
    r = radii[i]
    lx = cx - (r * r - (label_y[i] - base - r) ** 2) ** 0.5 + 0.06      # on the ring's own edge
    ax.plot([5.05, 5.35, lx], [y + 0.17, y + 0.17, label_y[i]], color="#0B6E4F", lw=1.0, alpha=0.7)
    ax.add_patch(Circle((lx, label_y[i]), 0.035, fc="#0B6E4F", ec="none"))
fig.savefig(OUT, dpi=220, facecolor="white")
print("wrote", OUT)

"""System architecture figure (systems-paper style): SVG drawn here, rendered to a 2x PNG with headless Chrome.
Three regions: goodput mode (cluster agent, every step), MFU mode (kernel agent, on demand), self-improvement (offline).
Everything drawn exists in the code: demo/ (cluster agent), kernel_agent/ (generator, checker, mfu_demo, expit gate)."""
import html
import os
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "deck_charts", "architecture.png")
W, H = 1600, 720
INK, MUTED, LINE, FILL, GREEN, GREENF = "#141414", "#5E5E5A", "#8A8A86", "#F4F4F2", "#0B6E4F", "#E8F1EE"
svg = []


def box(x, y, w, h, title, lines=(), accent=False, fill=None):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill or (GREENF if accent else "#FFFFFF")}" '
               f'stroke="{GREEN if accent else LINE}" stroke-width="{1.6 if accent else 1.2}"/>')
    ty = y + 24
    svg.append(f'<text x="{x + 12}" y="{ty}" font-size="15.5" font-weight="700" fill="{GREEN if accent else INK}">{html.escape(title)}</text>')
    for i, l in enumerate(lines):
        svg.append(f'<text x="{x + 12}" y="{ty + 21 + i * 18}" font-size="13" fill="{MUTED}">{html.escape(l)}</text>')


def region(x, y, w, h, label, sub):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="none" stroke="{LINE}" stroke-dasharray="6 5" stroke-width="1.2"/>')
    svg.append(f'<text x="{x + 16}" y="{y + 26}" font-size="17" font-weight="700" fill="{INK}" font-family="Georgia, serif">{html.escape(label)}'
               f'<tspan font-size="13" font-weight="400" fill="{MUTED}" font-family="Arial">   {html.escape(sub)}</tspan></text>')


def arrow(pts, label=None, lx=None, ly=None, color=LINE, dashed=False, anchor="middle"):
    d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
    mk = "ag" if color == GREEN else "a"
    svg.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6" {"stroke-dasharray=\"5 4\"" if dashed else ""} marker-end="url(#{mk})"/>')
    if label:
        for i, l in enumerate(label.split("\n")):
            svg.append(f'<text x="{lx}" y="{ly + i * 15}" font-size="12" fill="{GREEN if color == GREEN else MUTED}" text-anchor="{anchor}" '
                       f'font-style="italic">{html.escape(l)}</text>')


# ---------------- goodput mode
region(20, 20, 760, 400, "Goodput mode", "cluster agent, every training step")
svg.append(f'<rect x="40" y="62" width="230" height="330" rx="6" fill="{FILL}" stroke="{LINE}" stroke-width="1.2"/>')
svg.append(f'<text x="52" y="86" font-size="15.5" font-weight="700" fill="{INK}">Heterogeneous cluster</text>')
svg.append(f'<text x="52" y="106" font-size="13" fill="{MUTED}">data parallel, all-reduce (gloo/NCCL)</text>')
for i, (n, g) in enumerate([("Node 1", "GPU type A"), ("Node 2", "GPU type B"), ("Node 3", "GPU type C")]):
    y = 122 + i * 86
    box(58, y, 194, 70, n, [g + " · share of batch"], fill="#FFFFFF")
box(310, 75, 190, 125, "Detector", ["per node, against its", "own normal: step time,", "heartbeat age, network"])
box(540, 75, 220, 125, "Cluster agent (RL)", ["Maskable-PPO, 33 inputs", "MPC fallback", "0.17 ms per decision"], accent=True)
box(540, 245, 220, 150, "Actions", ["wait (fail-slow may pass)", "rebalance batch shares", "compensate (faster kernel)", "evict / readmit a node"])
arrow([(270, 137), (308, 137)])
arrow([(500, 137), (538, 137)], "state", 519, 128)
arrow([(650, 200), (650, 243)])
arrow([(540, 320), (272, 320)], "applied; training continues", 405, 312)

# ---------------- MFU mode
region(800, 20, 780, 400, "MFU mode", "kernel agent, on demand")
box(830, 75, 205, 125, "Profiler", ["torch.profiler on the", "running training job:", "slowest operation"])
box(1070, 75, 205, 125, "Task builder", ["slow op -> PyTorch", "reference + input", "shapes (spec)"])
box(1310, 75, 245, 125, "Kernel generator", ["Qwen3-1.7B + LoRA", "writes Triton kernels:", "1 greedy + 2 sampled"], accent=True)
box(1310, 245, 245, 150, "Strict checker", ["hidden inputs x1, x3, x0.01, -x", "two shapes, train + eval", "launch count, banned code", "9/9 planted cheats caught"])
box(1070, 245, 205, 150, "Benchmark", ["speed vs torch.compile", "% of HBM bandwidth", "interleaved timing"])
box(830, 245, 205, 150, "Hot-swap", ["fastest verified kernel", "replaces the op in the", "running training", "(autograd.Function)"], accent=True)
arrow([(1035, 137), (1068, 137)])
arrow([(1275, 137), (1308, 137)])
arrow([(1432, 200), (1432, 243)], "k candidates", 1440, 226, anchor="start")
arrow([(1310, 320), (1277, 320)])
arrow([(1070, 320), (1037, 320)])
arrow([(1172, 245), (1172, 222), (1340, 222), (1340, 202)], "refine: measured speed\nfed back, 2 more tries", 1163, 216, dashed=True, anchor="end")

# ---------------- the two agents meet
arrow([(760, 110), (828, 110)], "trigger", 794, 102, color=GREEN)
arrow([(830, 360), (762, 360)], "measured\nspeed-up", 796, 338, color=GREEN)

# ---------------- self-improvement
region(20, 450, 1560, 255, "Self-improvement (RSI)", "offline, between rounds")
box(60, 520, 225, 135, "Verified kernels", ["every run's checked", "kernels and timings"])
box(330, 520, 240, 135, "Training set", ["fastest correct per task,", "model's own reply format,", "replay of old skills"])
box(615, 520, 300, 135, "Candidate updates (LoRA)", ["full · pruned by contribution", "grown (more rank where it helps)", "layer-selected (probe: L6-11)", "steering directions"])
box(960, 520, 265, 135, "Gate", ["320 kernels, paired test", "score must not drop and", "more tasks improve than", "worsen"], accent=True)
box(1270, 520, 270, 135, "Accept or roll back", ["accepted weights become", "the next generator", "official KernelBench check"])
for a, b in [(285, 330), (570, 615), (915, 960), (1225, 1270)]:
    arrow([(a, 587), (b - 2, 587)])
arrow([(1432, 395), (1432, 435), (172, 435), (172, 518)], "verified kernels from every run", 800, 428, dashed=True)
arrow([(1540, 587), (1568, 587), (1568, 137), (1557, 137)], None, color=GREEN)
svg.append(f'<text x="1574" y="360" font-size="12" fill="{GREEN}" font-style="italic" transform="rotate(90 1574 360)" text-anchor="middle">new weights</text>')

doc = f'''<!doctype html><html><head><meta charset="utf-8"><style>body{{margin:0;background:#fff}}</style></head><body>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Arial, Helvetica, sans-serif">
<defs>
<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{LINE}"/></marker>
<marker id="ag" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{GREEN}"/></marker>
</defs>
<rect width="{W}" height="{H}" fill="#fff"/>
{"".join(svg)}
</svg></body></html>'''
tmp = tempfile.mkdtemp()
open(os.path.join(tmp, "a.html"), "w").write(doc)
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                f"--user-data-dir={tmp}/c", "--hide-scrollbars", "--force-device-scale-factor=2",
                f"--window-size={W},{H}", f"--screenshot={OUT}", "file://" + os.path.join(tmp, "a.html")],
               timeout=90, capture_output=True)
print("wrote", OUT)

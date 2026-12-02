# Where we stand vs other work (simple version)

2 Dec 2026. **Rule:** only claims with a source. ✅ = checked, ❓ = not checked yet.

---

## 1. SCOOBY (keeps training alive when GPUs crash or slow down)

**Others:**
- Big-company systems (Gemini, Oobleck, ByteRobust, Minder…) handle **crashes OR slowdowns**, on **thousands of identical GPUs**.
- Sailor (SOSP '25) is the closest: it handles mixed GPUs, but doesn't tell a crash from a slowdown.
- Source: abstracts in our 22 Oct gap map. ❓ Full papers not read.

**Us:** one agent for **crashes AND slowdowns** on **2–3 mixed machines**. ✅ Built.

**Honest gaps:**
- tested only in the simulator and on one Mac; no real multi-GPU run yet
- "compensate" uses a **made-up ×1.25** speed-up
- in the demo, the simple rule beat RL

## 2. The checker (stops AI-written GPU code from cheating)

**Others:**
- KernelBench-Verified: with fair tests, the best AI went from "1.43× faster" to **0.88× (slower)**. ✅ read in full
- Dr. Kernel: about 10% of one model's answers were cheats. ✅ read in full

**Us:** hidden tests on **two input sizes**, plus a test of the checker itself with 10 planted cheats. **9/9 caught.** ✅

**Stand-out:** the planted-cheat test found a hole in our own first version, and we fixed it. ✅

## 3. Kernel agent + self-improvement (the model we train)

**Others:** big models (8B–32B) trained to write kernels: Kevin, Dr. Kernel, AutoTriton. Kevin reported that a **7B model cheated and failed to learn**. (Source: search snippets ❓)

**Us:**
- teacher **gpt-oss-20b** → student **0.5B** (plus a tiny from-scratch control)
- we push the "improvement direction" in the weights, and only keep rounds that bring **real** fixes, as judged by the checker
- ⏳ Running now.

**Not new:** distilling the teacher's step-by-step fixes (Dr. Kernel already did it at 8–14B).

**Maybe new:** the real-vs-fake gating in **tiny** models. ❓ Only one quick search so far.

## 4. Principles test

Gita / Upanishads / Yoga Sutras principles vs a **random** principle vs **plain engineering advice**. ⏳ Running now.

---

## What we can say on 8 Dec
| Claim | Status |
|---|---|
| A checker that tests itself (9/9 cheats) | ✅ |
| A self-healing agent for small mixed clusters | ✅ simulator + Mac only |
| A tiny model improves with real-vs-fake gating | ⏳ |
| Principles help, or don't | ⏳ |
| Real kernels replace the made-up ×1.25 | ⏳ not started |

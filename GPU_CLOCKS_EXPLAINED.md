# GPU Clocks Explained (simple)

The full, deeper version (crystal → transistors → GPU → memory → links) is in `COMPUTER_ARCHITECTURE_101.md`.

Written 28 Nov 2026 for the whole team. Hardware numbers are from memory: **check the spec sheets before using them in the report.**

## What the clock is for (one line)
**Synchronization.** It makes billions of parts move together, says when an answer is finished (so half-finished, flickering values are never used), and holds values still between steps. The transistors do the work; the clock decides *when* each step counts. Details: `COMPUTER_ARCHITECTURE_101.md` §15.

## Why we need this
We don't program the clock, but we must understand it:
1. **MFU is built on it.** "Full power" is calculated from the clock.
2. **It explains slowdowns.** A warm GPU gets slower, and the agent might think that's a fault.
3. **Fair benchmarks.** Cool GPU vs hot GPU can look like "method A is faster".
4. **Kernel work.** Is a job limited by maths or by memory? That decides what a better kernel should do.

## A. What a clock is
- A tiny crystal + circuit makes **electrical pulses**, like a drum: beat, beat, beat. One beat = one **cycle**.
- On each beat, billions of tiny switches (transistors) flip, and that's how maths gets done.
- Beats can't be infinitely fast: after each beat the signal needs time to travel through the circuit.
- To beat faster safely, the chip needs **more voltage** → much more power → more **heat**.

## B. Clock → speed
RTX 3090: ~10,500 small workers (CUDA cores). Each beat, each does one multiply-and-add = **2 operations**.

**Maximum = workers × 2 × beats per second** = 10,496 × 2 × 1.7 billion ≈ **35.7 TFLOPS** (matches NVIDIA's ~35.6 for 32-bit maths; tensor cores do much more per beat for AI maths).

**MFU example:** a step achieves 12 TFLOPS → MFU = 12 ÷ 35.7 = **34%**.
If heat drops the clock to 1.4 GHz, the maximum becomes ~29.4 TFLOPS, and the same job runs slower **without any change in our code**.
→ Reports must say **which clock** MFU uses (the official one), and log the real clock.

## C. The GPU chooses its own clock (many times a second)
| Check | Example |
|---|---|
| Temperature | 45 °C at the start → 1.9 GHz; 75 °C after 10 min → 1.75 GHz |
| Power cap | A job wants 380 W but the cap is ~350 W → the clock drops until it's under 350 W |
| Chip luck | Two "identical" cards boost to slightly different clocks |

**In our project:** a step takes 100 ms in minute 1 and 110 ms after warming up → the agent sees "91% speed" and may wrongly act. So:
- simulator v3 must include a **warm-up effect**;
- logging temperature lets us tell **heat** from a **real fault** or **our attack**.

## D. The second drum: memory
Memory has its **own clock** → data speed ~**936 GB/s** on a 3090.
**A job is limited by whichever is slower: maths or data delivery** (the "roofline" idea).

| Job | Maths time | Data time | Limited by | Clock matters? |
|---|---|---|---|---|
| Big matrix multiply 4096×4096 | ~4 ms | ~0.1 ms | maths | **yes**, about one-to-one |
| RMSNorm 8192×3072 | tiny | ~0.1 ms | memory | **barely** |

**For the kernel agent:**
- Memory-limited job → move less data (do two steps in one pass, "fusing"). That's what FlashAttention does.
- Maths-limited job → keep the workers busier (use tensor cores).

## E. Measuring and controlling it
- Log every second: `nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -l 1`
- Lock for fair tests: `nvidia-smi -lgc 1500,1500` (usually needs admin rights; check on the rented machine)
- Mac: `sudo powermetrics` (Apple hides clocks), which is one more reason real benchmarks run on NVIDIA.

## Rules this gives us
1. Every GPU run logs clock, memory clock, temperature and power (W1 evals).
2. Warm up before timing anything (run a few minutes first).
3. Report MFU with the official clock, and say so.
4. Simulator v3 includes a measured warm-up effect.

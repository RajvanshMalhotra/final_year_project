# Computer Architecture 101 — from a crystal to training on a GPU

Written 28 Nov 2026. A clear, step-by-step explanation for the team.
**Numbers:** hardware numbers are from memory and marked ≈. Check NVIDIA's / Apple's spec sheets before using them in the report.

We go bottom-up:
1. The crystal (where the beat comes from)
2. Transistors (the switches)
3. Gates and adders (switches → maths)
4. The clock edge (why there's a speed limit)
5. Power and heat (why faster = hotter)
6. CPU vs GPU (two different designs)
7. Inside an RTX 3090
8. Memory: the real bottleneck
9. The roofline: maths-limited or memory-limited?
10. How the GPU picks its clock (boost)
11. Between GPUs: the slowest link
12. The Mac M2
13. What this means for our project
14. Walkthrough: following `5 + 3` all the way down
15. Why we need a clock at all

---

## 1. The crystal: where the beat comes from

**What it is:** a tiny slice of **quartz** (the same mineral as sand, grown as a pure crystal), sealed in a small metal can on the circuit board.

**The trick, piezoelectricity:** quartz has a special property.
- **Squeeze or bend it → it makes a small voltage.**
- **Put a voltage on it → it bends a tiny bit.**

**How that makes a beat:**
1. A small circuit puts a voltage on the crystal → it bends.
2. It springs back → that creates a voltage.
3. The circuit amplifies that voltage and feeds it back → it bends again.
4. This repeats, and the crystal **vibrates like a tuning fork**.

A tuning fork always rings at the same note, decided by its size and shape. A quartz crystal is the same: **its size and cut decide its frequency**, and it is extremely stable (it barely changes with time or temperature).

**Real example you own: a quartz wristwatch.** Its crystal vibrates exactly **32,768 times per second**. That's 2¹⁵, chosen because a chip can halve it 15 times to get exactly 1 tick per second.

**But a GPU needs ~1.7 billion beats per second**, and a crystal can't vibrate that fast. Computer crystals usually run at **tens of millions of beats per second** (≈ 25–100 MHz). So there's a second circuit:

**The PLL (phase-locked loop): the multiplier.**
- It has its own fast, adjustable oscillator.
- It keeps comparing that fast beat to the crystal's steady beat, and corrects itself to stay **exactly** N times faster.
- Example: crystal 27 MHz × 63 ≈ **1.7 GHz**.
- **Changing N changes the clock speed.** That's how the GPU speeds up or slows down in a fraction of a second (§10).

The final beat is then sent through the whole chip on a network of wires (the "clock tree"), so billions of parts all receive it at almost the same instant.

## 2. Transistors: the switches

**A transistor is an electrical switch with no moving parts.** It has 3 connections:
- **source** (in) and **drain** (out): where current can flow;
- **gate**: the control.

**Voltage on the gate → the switch is ON (current flows). No voltage → OFF.**
So one wire's voltage controls another wire. That's the whole magic: **switches controlling switches**.

Modern transistors are tiny. The RTX 3090's chip (GA102) has **≈ 28 billion** of them, made on an ≈ 8 nm process. Each one is smaller than a virus.

**On = 1, off = 0.** That's where binary comes from.

## 3. Gates and adders: from switches to maths

**Logic gates** are a few transistors wired together:
- **NOT:** output is the opposite of the input (1 → 0).
- **AND:** output 1 only if both inputs are 1.
- **OR:** output 1 if either input is 1.
- **XOR:** output 1 if the inputs are different.

**Adding two bits with gates (a "half adder"):**
| A | B | Sum (A XOR B) | Carry (A AND B) |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 |
| 1 | 0 | 1 | 0 |
| 1 | 1 | 0 | 1 |

That's binary 1 + 1 = 10 (sum 0, carry 1). Chain 32 of these (with carries passed along) and you can add 32-bit numbers. **Multiplying is many additions arranged cleverly.**

A GPU core's main unit does an **FMA (fused multiply-add):** `a × b + c` in one go. That's exactly what AI needs, because a matrix multiply is millions of "multiply and add to a running total".
**One FMA = 2 operations** (one multiply + one add). Remember this for §7.

## 4. The clock edge: why there's a speed limit

Two kinds of circuit exist inside a chip:
- **Logic** (gates, adders): computes an answer, but the answer takes a little time to "settle" as signals travel through the gates.
- **Registers (flip-flops):** tiny memory cells that **capture** a value **only at the moment the clock beat rises** (the "clock edge"), then hold it steady.

**One beat, step by step:**
1. **Beat (edge):** the registers grab their new inputs and hold them.
2. **Between beats:** those values flow through the logic (an adder, say). The signal ripples through gate after gate.
3. **Next beat:** the next registers grab the result.

**The rule:** the result must be **settled before the next beat**. Otherwise the registers grab a half-finished, wrong answer.

**So the slowest path decides the maximum clock speed:**
- If the longest chain of gates takes **0.5 nanoseconds** to settle,
- then beats can be at most every 0.5 ns,
- so the maximum clock is 1 ÷ 0.5 ns = **2 GHz**.

**Pipelining** is the classic fix: cut a long job into short stages with registers between them, like a factory assembly line. Each stage is short, so the clock can be fast, and a new job enters every beat.

**Higher voltage makes transistors switch faster** → signals settle sooner → a faster clock is possible. That leads straight to heat.

## 5. Power and heat: why faster means hotter

Every time a transistor switches, it fills or empties a tiny amount of electric charge on the wires (like filling a tiny bucket). Moving that charge costs energy, which turns into **heat**.

**The key formula (dynamic power):**
> **Power ≈ C × V² × f**

- **C** = how much charge gets moved (more transistors switching = bigger),
- **V** = voltage (**squared!**),
- **f** = clock speed.

**Why this hurts:** to raise **f** you must also raise **V** (§4). So power grows much faster than speed.
- Example: **+10% clock** typically needs **~+5–10% voltage**. Power ≈ 1.10 × (1.07)² ≈ **1.26×**: about **+26% power for +10% speed** (rough illustration).
- The reverse is why power caps work so well: drop the clock a little, save a lot of power.

**Heat must leave the chip** through the heat sink and fans. If heat comes in faster than it leaves, the chip gets hotter. Hot transistors also **leak** current even when "off" (more waste heat), and past ~90 °C the chip can be damaged. So the GPU **protects itself by lowering its clock** (§10).

## 6. CPU vs GPU: two different designs

| | CPU (e.g. a laptop chip) | GPU (e.g. RTX 3090) |
|---|---|---|
| Number of cores | Few, ≈ 4–16 | Thousands of simple lanes (≈ 10,500) |
| Each core | Big and clever: guesses which way code will branch, reorders instructions, big caches | Small and simple |
| Built for | Doing **one** thing **as fast as possible** (low latency) | Doing **many** things **at once** (high throughput) |
| Analogy | A few expert chefs, each cooking a full complex dish quickly | A huge kitchen of helpers, each chopping onions in sync |

**AI training is mostly the same simple maths on millions of numbers** (matrix multiplies), so the GPU's "many simple helpers" design wins by far.

## 7. Inside an RTX 3090 (≈ numbers, check the spec)

**Organisation, from big to small:**
- **The GPU chip** (GA102) contains **82 SMs** ("streaming multiprocessors"). Think of an SM as **one workshop**.
- **Each SM** has:
  - **128 FP32 lanes** ("CUDA cores"): the simple maths helpers. 82 × 128 = **10,496** in total.
  - **4 tensor cores**: special units that do a whole small **matrix multiply** per step, built for AI.
  - **4 warp schedulers**: the foremen that decide what runs each beat.
  - A **register file** (≈ 256 KB): the fastest storage, each lane's own scratch paper.
  - **Shared memory / L1 cache** (≈ 128 KB): a small, very fast shared workbench for the workshop.
- **L2 cache** (≈ 6 MB): shared by all SMs.
- **Main memory**: **24 GB GDDR6X** (§8).

**How work is organised (the CUDA model):**
1. You launch a **kernel** (one GPU program) with a **grid** of many **thread blocks**. Each block has many **threads**.
2. Each **block** is sent to one **SM** (workshop).
3. Inside the SM, threads are grouped in **warps of 32**. **A warp's 32 threads do the same instruction at the same time** on different data (called SIMT). Like 32 helpers all told "chop" at once, each with their own onion.
4. **Each beat, each scheduler picks a warp that's ready and runs its next instruction.**

**The clever part, hiding waiting time:**
- Fetching data from main memory takes **hundreds of beats** (§8).
- A CPU would mostly sit and wait. A GPU **keeps many warps in each SM**: when one warp is waiting for data, the scheduler instantly switches to another that's ready.
- Like a chef with 20 pots: while one boils, stir another.
- That's why GPUs need **lots of parallel work** to be fast, and why small batches waste them (low MFU).

**Peak speed, worked out:**
> peak = lanes × 2 ops per FMA × clock
> = 10,496 × 2 × 1.70 GHz ≈ **35.7 TFLOPS** (32-bit)

NVIDIA lists ≈ 35.6 TFLOPS, so it matches. Tensor cores give several times more for 16-bit AI maths.

**MFU (model FLOPs utilisation)** = useful maths per second we really achieve ÷ that peak.
Example: 12 TFLOPS achieved → 12 ÷ 35.7 ≈ **34%**. Typical real training is ≈ 30–60%. The rest of this page explains where the missing part goes.

## 8. Memory: the real bottleneck

**The memory hierarchy:** fast and tiny near the cores; big and slow far away.

| Level | Size (3090, ≈) | Time to get data (≈ beats) | Analogy |
|---|---|---|---|
| Registers | 256 KB per SM | ~1 | In your hand |
| Shared memory / L1 | 128 KB per SM | ~20–30 | On your desk |
| L2 cache | 6 MB total | ~200 | In the next room |
| Main memory (GDDR6X) | 24 GB | ~400–600 | In a warehouse across town |

**Main memory speed (bandwidth):** a 384-bit-wide connection × ≈ 19.5 Gbit/s per wire ≈ **936 GB/s**.
That sounds fast, but compare it with the maths: the GPU can do ~35.7 **trillion** operations per second, yet only bring in ~936 **billion** bytes per second.

**For every byte that arrives, the GPU could do ≈ 38 operations.** If a job does fewer operations per byte than that, the cores sit idle, waiting for deliveries.

**Memory has its own clock**, separate from the cores' clock. So when the core clock drops, memory-limited jobs barely slow down.

## 9. The roofline: is a job limited by maths or by memory?

**Arithmetic intensity** = operations ÷ bytes moved.
**Turning point (the "ridge")** = peak ops ÷ bandwidth ≈ 35.7 T ÷ 936 G ≈ **38 operations per byte** (3090, 32-bit).
- Intensity **below 38** → **memory-limited**: speed = bytes ÷ 936 GB/s.
- Intensity **above 38** → **maths-limited**: speed = ops ÷ 35.7 TFLOPS.

**Example 1: adding two lists of 1 million numbers (32-bit)**
- Maths: 1 million additions.
- Bytes: read 2 × 4 MB + write 4 MB = **12 MB**.
- Intensity = 1 M ÷ 12 M ≈ **0.08** → far below 38 → **memory-limited**.
- Time ≈ 12 MB ÷ 936 GB/s ≈ **13 microseconds**. The maths alone would take 0.03 µs, so the cores are idle 99.8% of the time.

**Example 2: multiplying two 4096 × 4096 matrices (32-bit)**
- Maths: 2 × 4096³ ≈ **137 billion** operations.
- Bytes (at minimum): read A and B, write C = 3 × 4096² × 4 bytes ≈ **201 MB**.
- Intensity ≈ 137 G ÷ 201 M ≈ **680** → far above 38 → **maths-limited**.
- Time ≈ 137 G ÷ 35.7 T ≈ **3.8 ms** (at full power).

**Example 3: RMSNorm** (one of our kernel-agent targets) reads each number once, does a few operations, and writes it once → intensity ≈ 1–2 → **memory-limited**.

**What this means for writing kernels (W4):**
- **Memory-limited job → move less data.** "Fusing" does two steps in one pass, so the data goes to memory once instead of twice. FlashAttention's whole trick is keeping blocks of data in fast shared memory instead of going back to the 24 GB "warehouse".
- **Maths-limited job → keep the lanes busy.** Use tensor cores, and use **tiling**: load a block of each matrix into shared memory once, reuse it many times.

## 10. How the GPU picks its clock (boost / DVFS)

**DVFS = dynamic voltage and frequency scaling.** The GPU has a built-in table of safe (voltage, clock) pairs: the **V–F curve**. Its firmware checks, many times per second:
1. **Temperature**: too hot? Step down.
2. **Power**: above the cap (≈ 350 W for a 3090)? Step down.
3. **Voltage limit / chip quality**: each chip's best curve differs slightly.

If there's room on all three, it **steps up** (boost). It changes speed by changing the PLL's multiplier (§1) and the voltage (§5).

**3090 (≈):** base clock 1.40 GHz, advertised boost 1.70 GHz. A cool card often goes **above** 1.70.

**What a long training run looks like (illustration):**
| Time | Temperature | Clock | Step time |
|---|---|---|---|
| Minute 0 | 45 °C | 1.90 GHz | 100 ms |
| Minute 5 | 70 °C | 1.80 GHz | 105 ms |
| Minute 15 | 78 °C, at the power cap | 1.72 GHz | 110 ms |

**Nothing broke**, but the step got 10% slower. Our agent would see "speed 91% of normal". That's why we log clocks and temperature, why we warm up before timing, and why simulator v3 has a warm-up effect.

**Measure it:** `nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv -l 1`
**Lock it (fair tests):** `nvidia-smi -lgc 1500,1500` (usually needs admin rights).

## 11. Between GPUs: the slowest link

For training on 2+ GPUs, they must share results every step (the all-reduce). The connection between GPUs is **much slower** than each GPU's own memory:

| Link | Speed (≈, one direction) | vs the 3090's own memory |
|---|---|---|
| GPU's own memory (GDDR6X) | ~936 GB/s | 1× |
| NVLink bridge (3090 supports it; rented machines often don't have it) | ~56 GB/s | ~17× slower |
| **PCIe 4.0 x16** (normal slot; likely on rented 3090s) | ~25–32 GB/s | ~30–37× slower |
| 10 Gbit Ethernet between machines | ~1.25 GB/s | ~750× slower |
| Our assumed Wi-Fi | ~0.005 GB/s (5 MB/s) | ~190,000× slower |

**Example:** our LoRA gradients are **20.1 MB** per step.
- Over PCIe (~25 GB/s): ≈ **0.8 ms**.
- Over Wi-Fi (5 MB/s): ≈ **4 seconds**.

That's why, on Wi-Fi, one good GPU beats three laptops, and why the parallelism methods (W2) differ so much. Some (like tensor parallel) share data **inside** every layer, which only works on fast links.

## 12. The Mac M2 (≈, check)
- **Unified memory:** the CPU and GPU share the **same 8 GB**, ≈ 100 GB/s. No copying between them is good. But if the GPU fills it, the **whole Mac** runs out, which is why the attack caps memory at 50% on the Mac.
- The GPU has ≈ 8–10 cores, ≈ 3.6 TFLOPS (32-bit): about a tenth of a 3090.
- Apple hides live clock numbers; `sudo powermetrics` shows some.
- The 3B model needed more memory than was free → **swapping** to the SSD, which is far slower than memory → 4.2 tokens/s instead of ~100.

## 13. What this means for our project
| Concept | Where it shows up |
|---|---|
| Clock changes with heat and power (§10) | Real GPUs wobble and slow down as they warm up. Simulator v3 must model it; the agent must not panic about it. |
| Peak = lanes × 2 × clock (§7) | MFU. Report which clock we used. |
| Memory vs maths limits (§8–9) | Kernel agent: fuse memory-limited ops, tile maths-limited ones. Explains why FlashAttention is fast. |
| Hiding waiting time needs lots of work (§7) | Small batches → low MFU. Why the "gpu" model size in the demo is bigger. |
| Links are slow (§11) | Why sharing time decides parallelism choices, and when to shrink the group |
| Power ≈ C·V²·f (§5) | Why our attack heats the GPU and slows it, and why power caps exist |
| Unified memory (§12) | Why the Mac attack must be gentle |

## 14. Walkthrough: following `5 + 3` all the way down

> **Watch it:** open `visuals/crystal_to_sum.html` (in the zip): a picture-book explainer in 10 scenes. Each step moves a little, stops, and labels what happened right on the drawing; you press Next (or turn on Auto). **Make a video:** `visuals/notebooklm_video_script.md` has a ready-to-paste NotebookLM source + instruction.

We type `c = 5 + 3` and follow it from Python to the transistors, then do the same on a GPU.

### Level 1: Python (what we type)
```python
c = 5 + 3
```
Python turns this into **bytecode**, small instructions for the Python interpreter, roughly:
```
LOAD_CONST 5
LOAD_CONST 3
BINARY_OP  +      # add
STORE_NAME c
```
(For literals, Python actually pre-computes `8` when it compiles. We pretend it doesn't, to follow a real add.)

### Level 2: the Python interpreter (C code on the CPU)
`BINARY_OP +` runs C code inside Python that:
1. checks "are both numbers ints?";
2. reads the actual values out of the two Python objects;
3. does the add;
4. checks for overflow (Python ints can be any size);
5. creates a **new Python object** for 8 (asks for memory, sets its type and count).

**That's often a few hundred CPU instructions for one `+`.** Only one of them is the actual addition.
→ This is why Python loops are slow, and why "batch maths" (numpy, PyTorch) is so much faster: one call adds a million numbers, so this overhead is paid **once**, not a million times. It's the same reason the gym gets faster with arrays (simulator v3 §12).

### Level 3: one CPU instruction
Deep inside, the real add is one machine instruction, for example on an x86 CPU:
```
ADD  eax, ebx      ; eax = eax + ebx   (eax holds 5, ebx holds 3)
```
(On the M2 Mac it's an ARM instruction, `ADD w0, w0, w1`. Same idea.)

The CPU handles every instruction in **stages**, like an assembly line (pipelining, §4), one stage per clock beat or so:
| Stage | What happens |
|---|---|
| **Fetch** | Read the instruction's bytes from memory (usually from the fast instruction cache) |
| **Decode** | Work out "this is an ADD, from registers eax and ebx" |
| **Execute** | Send 5 and 3 into the **adder** (the ALU, arithmetic logic unit) |
| **Write back** | Store 8 in register eax |

Registers are the tiny storage cells inside the CPU core (§4, §8). The 5 and the 3 are already sitting in two of them.

### Level 4: binary
Inside the adder there are no "5" or "3", only bits (on/off wires). Using 4 bits:
- 5 = **0101** (0×8 + 1×4 + 0×2 + 1×1)
- 3 = **0011** (0×8 + 0×4 + 1×2 + 1×1)

### Level 5: the adder, bit by bit (with carries)
The adder is a chain of **full adders**, one per bit. Each takes 3 inputs (bit A, bit B, carry-in) and gives 2 outputs (sum bit, carry-out):
- **Sum** = A XOR B XOR Carry-in
- **Carry-out** = (A AND B) OR (Carry-in AND (A XOR B))

Start from the right-most bit (bit 0):
| Bit | A (5) | B (3) | Carry in | A+B+carry | **Sum bit** | Carry out |
|---|---|---|---|---|---|---|
| 0 | 1 | 1 | 0 | 2 | **0** | 1 |
| 1 | 0 | 1 | 1 | 2 | **0** | 1 |
| 2 | 1 | 0 | 1 | 2 | **0** | 1 |
| 3 | 0 | 0 | 1 | 1 | **1** | 0 |

Read the sum bits from bit 3 down to bit 0: **1000** = 8. ✅

Each carry "ripples" to the next bit, like doing column addition on paper and carrying the 1.
This simple version is called a **ripple-carry adder**. Real 32/64-bit adders don't wait for a carry to ripple through all 64 bits, because that would be too slow for the clock (§4). They use **carry-lookahead** tricks that work out the carries in parallel.

### Level 6: gates (AND, OR, XOR)
Bit 0 in detail: A = 1, B = 1, carry-in = 0.
- A XOR B = 1 XOR 1 = **0**
- Sum = 0 XOR 0 (carry-in) = **0** ✅
- A AND B = 1 AND 1 = **1**
- Carry-in AND (A XOR B) = 0 AND 0 = 0
- Carry-out = 1 OR 0 = **1** ✅

So one full adder is ~5 gates: 2 XOR, 2 AND, 1 OR.

### Level 7: transistors (how a gate is built)
Chips are built mostly from one gate type, **NAND** ("NOT AND": output 0 only when both inputs are 1), because **any** other gate can be made from NANDs.

**A NAND gate = 4 transistors** (the standard "CMOS" design):
- Two **"pull-up"** transistors connect the output to power (1). They turn **on when their input is 0**, and they sit side by side (in parallel).
- Two **"pull-down"** transistors connect the output to ground (0). They turn **on when their input is 1**, and they sit in a line (in series).

| A | B | Pull-down path (both must be on) | Pull-up path (either on) | Output |
|---|---|---|---|---|
| 0 | 0 | off | on | **1** |
| 0 | 1 | off | on | **1** |
| 1 | 0 | off | on | **1** |
| 1 | 1 | **on → output connected to 0** | off | **0** |

That's NAND. A full adder needs **about 28 transistors** in the standard design. A 32-bit adder needs roughly a thousand. The 3090 has ~28 billion transistors, room for a lot of adders.

**Each time a transistor's output flips** (0→1 or 1→0), a tiny amount of charge moves, and that becomes **heat** (§5). Adding 5 + 3 flips a few dozen of them. A GPU doing 35 trillion operations a second flips **unimaginably many**, and that's the 350 W.

### Level 8: the clock beats
At 1.7 GHz, one beat lasts **1 ÷ 1.7 billion ≈ 0.59 nanoseconds**.
1. **Beat 1:** the input registers grab 0101 and 0011 and hold them steady.
2. **Between beats:** the signals flow through the gates of the adder. Each gate takes a few to tens of **picoseconds** (trillionths of a second). The carries ripple (or look ahead). The wires settle to 1000.
3. **Beat 2:** the output register grabs 1000 and holds it. Done.

The result **must settle within 0.59 ns**. That's the speed limit from §4. If the GPU raises its clock and the adder can't settle in time, it would grab a wrong answer, so the voltage must go up too (§5), which means more heat.

### The same add on a GPU, for a million numbers at once
```python
import torch
a = torch.rand(1_000_000, device="cuda")
b = torch.rand(1_000_000, device="cuda")
c = a + b
```
1. **Python → PyTorch:** `a + b` calls PyTorch's C++ code, which picks the right GPU program (kernel) for "add, float32, on CUDA".
2. **Kernel launch:** the CPU tells the GPU "run the add kernel with 1,000,000 threads". This costs **~5–10 microseconds** of CPU time per launch (≈), which is why many tiny kernels are slow, and why fusing helps (§9).
3. **Grid → blocks → warps:** e.g. blocks of 256 threads → 3,907 blocks, spread over the 82 SMs. Each block = 8 warps of 32 threads.
4. **Each thread** (one number each) does:
   - load `a[i]` from main memory (**~500 beats** of waiting);
   - load `b[i]`;
   - **one float add** (a few beats);
   - store `c[i]`.
5. **Hiding the wait:** while warps wait ~500 beats for memory, the schedulers run other warps (§7).
6. **Total:** 12 MB moved ÷ 936 GB/s ≈ **13 µs**. The adds themselves would take only ~0.03 µs. **This job is memory-limited** (§9): the adders are idle almost all the time.

### One twist: decimals (floats) aren't added like whole numbers
GPUs add `float32` numbers, stored like scientific notation in binary: **sign × 1.xxxx × 2^exponent**.

**5.0 + 3.0 in float:**
1. 5.0 = 1.01 (binary) × 2² (= 1.25 × 4)
2. 3.0 = 1.1 (binary) × 2¹ (= 1.5 × 2)
3. **Line up the exponents:** 3.0 = 0.11 × 2²
4. **Add:** 1.01 + 0.11 = 10.00 (binary), so 10.00 × 2²
5. **Tidy up (normalise):** 1.000 × 2³ = **8.0** ✅
6. **Round** to the 23 bits a float32 has after the point. Here nothing is lost, but often a tiny bit is.

**Why this matters for us:**
- Rounding means **(a + b) + c can differ slightly from a + (b + c)**. Adding the same numbers in a different order gives slightly different answers.
- So two GPUs, or a GPU and a CPU, adding the same gradients in a different order can end up with **slightly different weights**.
- That's why our demo does the optimizer step with **identical maths on the CPU on every node**, and checks a **checksum** to prove the weights are identical.
- It's also why idea N6 (spotting a GPU that silently gives wrong numbers) is hard on mixed hardware: **small honest differences are normal**.

### The whole journey on one line
`c = 5 + 3` → Python bytecode → hundreds of interpreter instructions → **one `ADD` instruction** → fetch / decode / execute / write back → 0101 + 0011 → 4 full adders with carries → ~20 gates → ~100 transistors flipping → captured on the next clock beat, 0.59 ns later → **1000 = 8**.

## 15. Why do we need a clock at all, if transistors already switch on and off?

The transistors switching **is** the computing; the clock doesn't compute anything. It solves a different problem: **when is the answer ready, and when does the next step start?**

### In short: the clock is there for synchronization
It does **three jobs**, and they're all part of synchronizing:
1. **Everyone moves together.** Billions of parts act on the same beat, like rowers following one caller.
2. **It says when an answer is finished.** Between beats the wires flicker through wrong values (6, 4, 0 …). "Only read on the beat" means a half-finished answer is never used.
3. **It holds things still.** On each beat, registers grab a value and keep it steady, so the next step starts from a fixed point instead of a moving one.

**The transistors do the work; the clock only decides *when* each step counts.**

### Problem 1: signals don't arrive at the same time
Gates take time, and different paths have different lengths, so outputs **flicker through wrong values** before settling. Our 5 + 3 adder, slowed down (the carry ripples from bit 0 up to bit 3):

| Moment | What has happened | Output wires | Reads as |
|---|---|---|---|
| Right away | Each bit adds A + B, no carry yet | 0110 | **6** ❌ |
| A moment later | Carry reaches bit 1 | 0100 | **4** ❌ |
| A bit later | Carry reaches bit 2 | 0000 | **0** ❌ |
| Settled | Carry reaches bit 3 | 1000 | **8** ✅ |

Read too early and you get 6, 4 or 0. **The rule "only read on the next beat"** (with beats spaced so even the slowest path has settled) means half-finished answers are never used.

### Problem 2: computers do steps in a chain
`x = x + 1` in a loop feeds the adder's output back into its input.
- **No clock:** output changes → input changes → output changes... It adds uncontrollably fast, and you get garbage.
- **With a clock:** a register **holds** x steady while the adder works; **on the beat** it grabs x + 1. Exactly one step per beat.

Registers + clock give the chip a stable "now" to work from, and a clear moment to move on.

### Analogy
A rowing team: strong rowers (transistors), but without a caller shouting "stroke... stroke...", they pull at random moments and the boat spins. The caller (clock) doesn't row. They make everyone move **together**, so each pull builds on the last one.

### Clockless computers exist, but are rare
**Asynchronous circuits:** each part sends a "done!" signal to the next, like passing a relay baton.
- ✅ No clock power; each part goes as fast as it really can.
- ❌ Extra wires and circuits for the handshakes; much harder to design and test; chip tools are built for clocked designs.
- Examples: research chips such as Manchester's AMULET clockless ARM processors (1990s, from memory). Nearly every CPU and GPU sold is clocked.

**In one line:** transistors do the work; the clock says when the work is finished and when the next step begins.

## Further reading (simple to deeper)
- **"Computer Organization and Design"**, Patterson & Hennessy: the standard textbook (chapters 1, 4, 5)
- **NVIDIA "CUDA C++ Programming Guide"**: chapters on the programming model and the hardware
- **NVIDIA Ampere GA102 white paper**: the 3090's chip, all the real numbers
- **"Making Deep Learning Go Brrrr From First Principles"** (Horace He): compute vs memory vs overhead, very readable
- **Roofline model**, Williams, Waterman & Patterson (Communications of the ACM, 2009)
- **"Programming Massively Parallel Processors"**, Kirk & Hwu: the GPU textbook

(All from memory; titles are standard but check editions.)

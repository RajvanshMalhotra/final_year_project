"""8 Dec: make the deck self-explanatory for presenters who did not build the system.
Inserts plain-language explainer slides into build_final_deck.js and replaces every speaker note with a full script.
Every number is one already in the deck / report (official KernelBench or logged experiments)."""
import json
import re

P = "build_final_deck.js"
s = open(P).read()
s = s.replace("function stat(", """function ecard(slide, x, y, w, h, head, body, name) {   // explainer block: larger body text
  slide.addText(head, { isTextBox: true, x: x, y: y + 0.05, w: w - 0.2, h: 0.5, fontSize: 18, bold: true, color: HEX.blue, margin: 0, objectName: name + " head" });
  slide.addText(body, { isTextBox: true, x: x, y: y + 0.62, w: w - 0.2, h: h - 0.67, fontSize: 16, color: HEX.ink, valign: "top", margin: 0, objectName: name + " body" });
}
function stat(""", 1)


def js(x):
    return json.dumps(x, ensure_ascii=False)


def slide(section, title, cards, notes, bullets_list=None, bullets_box=None):
    """cards: list of (x, y, w, h, head, body)."""
    out = [f's = contentSlide({js(section)});', f's.addText({js(title)}, {{ placeholder: "title" }});']
    for i, (x, y, w, h, head, body) in enumerate(cards):
        out.append(f'ecard(s, {x}, {y}, {w}, {h}, {js(head)}, {js(body)}, {js(title[:20] + str(i))});')
    if bullets_list:
        bx, by, bw, bh = bullets_box
        out.append(f'bullets(s, {js(bullets_list)}, {{ x: {bx}, y: {by}, w: {bw}, h: {bh}, fontSize: 18, paraSpaceAfter: 14 }});')
    out.append(f's.addNotes({js(notes)});')
    return "\n".join(out) + "\n\n"


def insert_before(anchor, block):
    global s
    assert anchor in s, anchor[:60]
    s = s.replace(anchor, block + anchor, 1)


PO, MP, IR, CF = ("Problem Identification and Objectives", "Methodology / Proposed Approach",
                  "Implementation and Results", "Conclusion and Future Work")

# ---------------------------------------------------------------- A. glossary
glossary = slide(PO, "Key terms, in plain words", [
    (0.6, 1.45, 3.9, 2.6, "GPU kernel", "A small program that runs on the GPU and does one job, e.g. add two tensors. PyTorch calls one kernel per operation."),
    (4.7, 1.45, 3.9, 2.6, "Triton", "A Python-like language for writing GPU kernels. Our model writes kernels in Triton."),
    (8.8, 1.45, 3.9, 2.6, "Goodput and MFU", "Goodput: share of time the cluster does useful training. MFU: share of a GPU's peak arithmetic actually used."),
    (0.6, 4.25, 3.9, 2.6, "KernelBench", "Public benchmark of PyTorch problems. Level 1 = 100 single operations; Level 2 = 100 chains (e.g. conv + bias + ReLU)."),
    (4.7, 4.25, 3.9, 2.6, "torch.compile", "PyTorch's own compiler: it fuses operations automatically. Beating it is the hard bar; beating plain PyTorch (eager) is easier."),
    (8.8, 4.25, 3.9, 2.6, "LoRA, GRPO, RSI", "LoRA: train small add-on weights only. GRPO: reinforcement learning from rewards. RSI: the model improves from its own verified work."),
], "Before the details, six words we use all the time. A kernel is the actual GPU program behind each PyTorch operation. Triton is the language our model writes kernels in. Goodput is how much of the cluster's time is useful training; MFU is how much of one GPU's arithmetic power is used. KernelBench is the public benchmark we report on: Level 1 has 100 single operations, Level 2 has 100 chains of operations. torch.compile is PyTorch's own optimising compiler, so 'faster than torch.compile' is the hardest speed bar. LoRA, GRPO and RSI are the three training methods we use; each gets its own slide later.")
insert_before('pres.addSection({ title: "Literature Review" });', glossary)

# ---------------------------------------------------------------- B. cluster agent example + why kernels matter
cluster = slide(MP, "Cluster agent: how it decides, with an example", [
    (0.6, 1.45, 5.9, 2.5, "What it sees every training step (33 numbers)", "For each machine: its step time compared with its OWN normal speed, time since its last heartbeat, its share of the batch, and network speed. Comparing a machine with itself works on mixed hardware, where a fast and a slow GPU are both 'normal'."),
    (6.8, 1.45, 5.9, 2.5, "What it can do (11 actions)", "Wait (most slowdowns pass) · rebalance the batch so slow machines get less work · compensate a machine with a faster kernel · evict a broken machine · readmit it when healthy. Impossible actions are masked out."),
    (0.6, 4.15, 5.9, 2.6, "Example", "GPU C suddenly takes 1.6x its normal step time. Evicting at once loses a third of the cluster; waiting too long wastes everyone's time. The agent learned when each pays off: short slowdown -> wait; long one -> rebalance; crash -> evict, later readmit."),
    (6.8, 4.15, 5.9, 2.6, "How it learned", "Maskable-PPO reinforcement learning in a simulator calibrated on real measurements, rewarded for goodput. Tested on 30 unseen fault scenarios x 3 training seeds against fixed rules and an Oracle that knows the future."),
], "This is the first half of the project, from the mid-semester. Every training step the agent reads 33 numbers: for each machine, how slow it is compared with its own normal speed, how long since its last heartbeat, its share of the batch, and the network speed. Comparing each machine with its own normal is what makes it work on mixed hardware. It then chooses one of 11 actions: wait, rebalance, compensate, evict or readmit a machine. Example: GPU C becomes 1.6 times slower. If the slowdown is short, waiting is best; if it lasts, moving work away is best; if the machine crashes, evict it and readmit it later. The agent learned this trade-off with reinforcement learning in a simulator calibrated on real measurements.")
kernels = slide(MP, "Why kernels matter: a worked example", [
    (0.6, 1.45, 5.9, 2.7, "What PyTorch does for y = gelu(x + b)", "Two separate kernels. Kernel 1 reads x and b, writes x + b to memory. Kernel 2 reads that back, writes gelu. For a 4096 x 4096 tensor that is four trips of 64 MB through GPU memory."),
    (6.8, 1.45, 5.9, 2.7, "What a fused kernel does", "One kernel: read x and b once, compute x + b and gelu in fast on-chip registers, write the result once. Two trips instead of four, so about half the memory traffic."),
    (0.6, 4.35, 12.1, 2.3, "Why this is the bottleneck", "Most operations do very little arithmetic per byte, so the GPU waits on memory, not on maths (memory-bound). Removing memory trips is how hand-written kernels such as FlashAttention get large speed-ups. Writing them needs rare expertise: our goal is a small model that writes them for us, checked automatically."),
], "Here is why kernels matter, with the exact operation from our live demo. PyTorch computes gelu of x plus b with two kernels: the first writes x plus b to memory, the second reads it back and writes the result. That is four trips of 64 megabytes through GPU memory. A fused kernel reads once, does both steps in registers, and writes once: half the traffic. Because most operations are limited by memory, not arithmetic, this is where the speed is. Experts write such kernels by hand; we want a small language model to write them, with a strict checker making sure they are correct.")
insert_before('s = contentSlide("Methodology / Proposed Approach");\ns.addText("Kernel agent: write, verify, speed up"', cluster + kernels)

# ---------------------------------------------------------------- C. one problem end to end
e2e = slide(MP, "Kernel agent: one problem, end to end", [
    (0.6, 1.45, 3.9, 2.6, "1. Input", "A PyTorch reference program, e.g. 'class Model: return gelu(x + bias)', with input shapes. This is the KernelBench format."),
    (4.7, 1.45, 3.9, 2.6, "2. Write", "The 1.7B model writes a Triton kernel and a ModelNew class that calls it: one greedy answer and two sampled ones."),
    (8.8, 1.45, 3.9, 2.6, "3. Check", "Each kernel runs in a separate process against the reference on hidden inputs and two shapes. Wrong, crashing or cheating kernels are rejected."),
    (0.6, 4.25, 3.9, 2.6, "4. Measure", "Correct kernels are timed against PyTorch and torch.compile; we also compute how much of the H100's 3.35 TB/s memory bandwidth they use."),
    (4.7, 4.25, 3.9, 2.6, "5. Make it faster", "The fastest correct kernel goes back to the model with its measured speed: 'this runs at 0.7x torch.compile, make it faster'. Two more tries."),
    (8.8, 4.25, 3.9, 2.6, "6. Keep the best", "The fastest correct kernel is kept and scored with KernelBench's own official evaluation script."),
], "Let me walk through one problem. The input is a small PyTorch program, exactly as KernelBench gives it. The model writes three Triton kernels. Each one goes to our checker, which runs it in a separate process on hidden inputs and two shapes; anything wrong, crashing or cheating is rejected. Correct kernels are timed against PyTorch and torch.compile. The best one goes back to the model with its measured speed and the request to make it faster, two more times. The fastest correct kernel is kept, and the official KernelBench script scores it. That loop took the model from 42 to 49 percent correct on Level 1.")
insert_before('s = contentSlide("Methodology / Proposed Approach");\ns.addText("Teach the strategy by example', e2e)

# ---------------------------------------------------------------- D. training methods
train = slide(MP, "How we trained the model", [
    (0.6, 1.45, 3.9, 5.2, "GRPO (reinforcement learning)", "For each training task the model writes several kernels. Each gets a reward: 0 if wrong, 1 if correct, more if faster than torch.compile. The model is pushed towards answers that beat the group average.\n\nResult: official Level 1 went from 38% to 42%."),
    (4.7, 1.45, 3.9, 5.2, "Teaching by example (SFT)", "We show the model complete, verified solutions in its own reply format. For Level 2 these follow torch.compile's strategy: keep the heavy conv/matmul in PyTorch, fuse the rest into one Triton kernel.\n\nResult: Level 2 went from 1 to 16 of 25."),
    (8.8, 1.45, 3.9, 5.2, "LoRA + replay (keep old skills)", "Full training on the new examples made the model forget Level 1 (42% -> 8%). LoRA trains only small add-on matrices; replay mixes in the model's own old correct answers.\n\nResult: Level 1 kept at 40-41%."),
], "Three training methods. GRPO is reinforcement learning: the model writes several kernels per task, the correct and fast ones are rewarded, and the model shifts towards them; it took Level 1 from 38 to 42 percent. Teaching by example shows the model verified solutions; for Level 2 they follow the compiler's strategy, and that took Level 2 from 1 to 16 of 25. But training on narrow new data made the model forget Level 1, down to 8 percent. LoRA, which trains only small add-on weights, plus replay of the model's own old answers, kept Level 1 at 40 to 41 percent. Combining both skills in one model is the open problem we are working on.")
insert_before('s = contentSlide("Methodology / Proposed Approach");\ns.addText("Self-improvement (RSI) loop', train)

# ---------------------------------------------------------------- E. one RSI round with numbers
rsi_round = slide(MP, "One self-improvement round, with real numbers", [], "This is one real round, with its numbers. The model searched 144 training tasks and wrote 720 kernels; 339 were correct, and 72 tasks had at least one correct kernel. The fastest correct kernel of each of those 72 tasks became the training data. From it we built four candidate updates: the full update, a pruned one keeping only the parts that measurably help, a grown one with more capacity where it helps, and one restricted to layers 6 to 11, where the model's internal correctness signal is strongest. Each candidate was tested on 320 kernels against the current model. The layer-selected one scored 50.3 against 45.0 percent and was accepted. On the official benchmark it scored 32 against 42 percent, so the gate's tasks did not represent the benchmark well enough; that is the next thing to fix.",
    ["Search: 144 training tasks, 720 kernels written; 339 correct; 72 tasks with at least one correct kernel",
     "Learn: the fastest correct kernel of each of the 72 tasks becomes a training example (LoRA)",
     "Candidates: full update · pruned (31 of 56 parts kept) · grown · only layers 6-11 (where the model 'knows' correctness)",
     "Gate: each candidate writes 320 kernels on 80 decision tasks; compared kernel by kernel with the current model",
     "Result: layer-selected 50.3% vs 45.0% on the gate (p = 0.02), accepted",
     "Official check: 32% vs 42% on KernelBench L1, so the gate's generated tasks must be closer to the benchmark (next step)"],
    (0.6, 1.5, 12.1, 5.2))
insert_before('pres.addSection({ title: "Implementation and Results" });', rsi_round)

# ---------------------------------------------------------------- F. how to read the results
read = slide(IR, "How to read the results", [
    (0.6, 1.45, 5.9, 2.5, "Correct (fast_0)", "Share of problems where the kernel gives the same output as PyTorch on 5 random inputs, within 1e-4. This is KernelBench's official correctness."),
    (6.8, 1.45, 5.9, 2.5, "Faster (fast_1)", "Share of problems where the kernel is correct AND faster than the baseline (PyTorch eager, or torch.compile), timed over 100 runs on the same GPU."),
    (0.6, 4.15, 5.9, 2.5, "Held-out problems", "We never train on KernelBench. 80 of the 100 Level 1 problems were also never used to pick models, so results on them cannot be tuned to the test."),
    (6.8, 4.15, 5.9, 2.5, "Significance (p-value)", "When we compare two models, we pair them kernel by kernel or task by task. p < 0.05 means the difference is very unlikely to be luck."),
], "How to read the numbers that follow. Correct means the kernel matches PyTorch on five random inputs within one ten-thousandth; that is KernelBench's official definition. Faster means correct and quicker than the baseline over one hundred timed runs. We never train on KernelBench, and 80 of the Level 1 problems were never even used to choose between models. When we compare two models we pair them problem by problem, and we only call something an effect when the p-value is below 0.05.")
insert_before('s = contentSlide("Implementation and Results");\ns.addText("Cluster agent: better under heavy faults"', read)

# ---------------------------------------------------------------- G. live demo
demo = slide(IR, "Live demo: what you will see", [
    (0.6, 1.45, 5.9, 5.2, "Goodput mode (on the laptop)", "Three real training processes train one small GPT together and average their gradients every step.\n\nWe slow one down or kill it (a real process kill). The page shows each machine's speed against its own normal, the RL agent's decision and why, and training continuing.\n\nThe machines' different speeds are emulated on one laptop; the training, crashes and agent are real."),
    (6.8, 1.45, 5.9, 5.2, "MFU mode (recorded H100 run, 7 Dec)", "A 118M-parameter GPT trains on the H100. The profiler shows where time goes (matrix multiplies 85%).\n\nThe bias + GELU operation becomes a task; our model writes 6 kernels and all 6 pass the checker.\n\nThe fastest is swapped into the running training; outputs match PyTorch to 5e-7. Replayed from the recording, step by step."),
], "The demo has two parts. In goodput mode three real training processes train a small GPT together. We slow one down or kill it, and you see the agent notice it, decide, and keep training going. On one laptop the different machine speeds are emulated, but the training, the crashes and the agent are real. In MFU mode we replay a real run from the H100 last night: a 118-million-parameter GPT is profiled, the bias plus GELU operation becomes a task, our model writes six kernels, all six pass the checker, and the fastest is swapped into the running training with outputs matching PyTorch. A clean speed measurement of that swap is the next step.")
insert_before('pres.addSection({ title: "Conclusion and Future Work" });', demo)

# ---------------------------------------------------------------- steering slide: final paired speed test
s = s.replace("Steering at layer 8 made correct kernels faster: 0.31-0.33x vs 0.24x of torch.compile. A paired speed test is queued.",
              "Steering at layer 8: correctness unchanged; paired speed test on 32-33 tasks: 1.03x (plain) and 1.09x (conditional) faster on average, not yet significant (p = 0.42-0.48).")

# ---------------------------------------------------------------- full speaker scripts for existing slides
NOTES = {
    "Autonomous GPU Cluster Optimization": "Good morning. We are group CO-45. Our project makes AI training on GPUs more efficient, automatically. Training wastes GPU time in two ways: machines crash or slow down, and even healthy GPUs run inefficient code. We built one agent for each problem: a cluster agent that keeps training going when machines fail, and a kernel agent, a small language model that writes faster GPU code and checks it. All kernel results are on the official KernelBench benchmark.",
    "Outline": "We follow the six parts from the department notice: the problem and objectives, the literature, the gaps, our approach, implementation and results, and conclusion with future work. After the approach there is a short live demo.",
    "Problem: GPU time is wasted in two ways": "First waste: goodput. In synchronous training every step waits for the slowest machine, and a crash freezes everyone. Meta reported 419 interruptions in 54 days while training Llama 3. Second waste: MFU. Even healthy GPUs spend most of their time moving data, because PyTorch runs one kernel per operation and each reads and writes the whole tensor. Fused kernels fix that, but writing them is expert work. When we started, our 1.7-billion-parameter model solved 1 of 25 fused problems and beat torch.compile on only 3 percent of single operations.",
    "Objectives and status": "Five objectives. One: a self-healing agent for a small mixed cluster, done in simulation with confidence intervals. Two: a strict checker that rejects fake kernels, done, it catches all nine cheat types we planted. Three: a kernel agent on official KernelBench, done, 49 percent correct and 9 percent faster than torch.compile. Four: harder fused problems without contaminating the test, done, 1 to 16 of 25. Five: self-improvement: the full loop is built and runs; its accepted update did not yet improve the official score, which tells us what to fix next.",
    "Literature review": "Two areas meet in this project. Fault-tolerant training systems such as GREYHOUND, Minder, Unicron and Sailor work at large scale on identical machines and compare machines with each other, which breaks on small mixed clusters. On kernels, KernelBench defines the official rules; KernelLLM and Kevin use much larger models. Self-improvement methods like expert iteration and STaR plateau after a few rounds, and LoRA, interpolation and expert mixtures are known ways to limit forgetting. Steering methods change a model's hidden states; a 2025 study found they detect bad code well but fix only 4 percent of bugs while breaking 14.7 percent.",
    "Research gaps": "Six gaps follow from that. No wait-or-act decision exists for small mixed clusters. Nobody has shown how far a small 1.7B model can go under official rules with search and verification. Small models pick the wrong strategy for fused problems, and teaching it without contaminating the test is open. Self-training plateaus and causes forgetting. It is unknown whether internal directions can turn failed kernels into correct ones. And evaluation must be trustworthy: fake kernels pass one-shape checks.",
    "The system at a glance": "This picture shows how the parts nest, from the outside in. Many GPUs train one model; one slow or crashed GPU makes all the others wait. Our system watches that training job. Its cluster agent keeps every GPU useful. When a GPU is slow, one of its options is to call the kernel agent, which makes that GPU compute faster. And at the centre, the kernel agent improves itself from its own verified kernels.",
    "System architecture: two agents": "Now the real architecture. Top row, goodput mode, every training step: the cluster, a detector that compares each machine with its own normal speed, the RL agent, and its actions, which are applied to the running job. When the agent chooses compensate, the bottom row runs: the profiler finds the slowest operation, the task builder turns it into a PyTorch reference, the kernel generator writes candidates, the strict checker and the benchmark keep the fastest correct one, and it is hot-swapped into the running training. The measured speed-up goes back to the cluster.",
    "System architecture: self-improvement": "Between rounds, the kernel generator learns from its own work. Every verified kernel from every run is collected; the fastest correct one per task becomes training data; we build several candidate updates; each candidate is tested on 320 kernels against the current model, and only a winner is accepted, otherwise we roll back. Accepted weights become the next generator.",
    "One system, two agents": "In short: the cluster agent reads 33 numbers per step and picks one of 11 actions in 0.17 milliseconds; work is split by speed and gradients weighted by share, so the result equals one big machine. The kernel agent is Qwen3-1.7B, further trained by us, writing Triton kernels that a strict checker verifies. Verified kernels replace the simulator's assumed 1.25 times speed-up for the compensate action.",
    "Kernel agent: write, verify, speed up": "The harness in five steps: one greedy and two sampled kernels; every kernel checked; feedback with the measured speed and how much memory bandwidth it uses; two make-it-faster tries; keep the fastest correct one and score it officially. The checker is why our numbers can be trusted: separate process, hidden inputs at four scales, two shapes, training and evaluation mode, it counts Triton launches, flags kernels that secretly call PyTorch, and scans for banned code. It caught all nine planted cheats, and on our logs a standard one-shape check would have accepted 2.7 percent fake kernels.",
    "Teach the strategy by example (compiler idea)": "This was the team's idea: learn from what the compiler does. We read torch.compile's output and found its strategy: keep the convolution on cuDNN and fuse everything after it. Its raw code is unusable as training data, so we generated 240 new Level-2-style problems, wrote clean fused solutions automatically, kept only the ones our checker verified, and trained the model on them in its own reply format. Why examples: a prompt rule saying 'keep the conv in PyTorch' was ignored in 70 of 75 tries. Any generated problem that matches a KernelBench Level 2 or 3 problem was removed, so the test stays clean.",
    "Self-improvement (RSI) loop with a trustworthy gate": "The self-improvement loop, AlphaZero-style: search on training tasks, learn from the fastest correct kernels, build candidate updates, gate them, accept or roll back, then check officially. The candidates carry the team's ideas: prune-and-grow removes each of the 56 update parts on its own and keeps only those that measurably help, and gives more capacity where the update helps; layer selection uses a probe to find the layers where the model internally separates correct from failed kernels; and steering and a mixture of experts work on the model's hidden states.",
    "Setup: official rules, dedicated GPU for speed": "All kernel results use the official KernelBench code at a fixed commit, its own prompt, extraction and evaluation, fp32 with tolerance one ten-thousandth, 5 correctness and 100 timing runs. Speed comes from a rented, dedicated H100; the department H100 is shared, so we use it for correctness only. We report all 100 Level 1 problems and the 80 never used to choose models.",
    "Cluster agent: better under heavy faults": "The cluster agent, tested on 30 unseen fault scenarios at each difficulty with 3 training seeds. Under mild faults it matches the best fixed rule; under heavy faults it wins by 3.3 and 12.2 points of goodput, with 95 percent confidence intervals above zero. It decides in 0.17 milliseconds, fast enough for every step. Next is validation on real NVIDIA GPUs; a two-GPU Kaggle run is prepared.",
    "Official KernelBench Level 1": "Official Level 1. The model we started from: 38 percent correct, 3 percent faster than torch.compile. After our GRPO training: 42 percent. With the agent, which samples, verifies and refines: 49 percent correct and 9 percent faster than torch.compile. We read the fastest kernels by hand to make sure they are genuine: a depthwise convolution at 1.74 times torch.compile, and a fused GELU at 9 times plain PyTorch.",
    "Level 2: teaching by example, 1 → 16 of 25": "Level 2 is harder: a heavy operation followed by several cheap ones. Before: 1 of 25 correct. After training on 117 verified fused solutions: 16 of 25 correct and 11 of 25 faster than PyTorch, including 11 of the 18 problems never seen in any training. That full training made the model forget Level 1; LoRA with replay keeps Level 1 at 40 to 41 percent, and a mixture of experts to keep both skills is queued.",
    "Self-improvement: the loop runs end to end": "Results of the larger self-improvement round. On the 320-kernel gate, the update restricted to layers 6 to 11 scored 50.3 against 45.0 percent: 34 kernels gained, 17 lost, p equals 0.02, so it was accepted. On official KernelBench Level 1 it scored 32 against 42 percent. The gate's tasks are generated variants of single operations, not benchmark problems, so the gain did not transfer. The loop itself works end to end and safely rolls back; the fix is a gate built from benchmark-like held-out tasks. Earlier, the same gate correctly caught a weaker teacher model.",
    "Layers 6-11 know a kernel will be correct": "We trained a small probe on each of the model's 28 layers to predict, from the hidden state, whether a kernel will be correct, crash, or be wrong. Accuracy peaks at layers 6 to 11, 65 to 66 percent against a 43 percent baseline: the model carries an internal signal of correctness there. Steering, adding a direction to the hidden state at layer 8, did not change correctness, matching the literature; the paired speed test gave 1.03 and 1.09 times faster on average, not yet significant. Learned edits at these layers, ReFT and LoFiT, are the next step.",
    "Key results": "To summarise the results. Kernel agent: 49 percent correct and 9 percent faster than torch.compile on official Level 1, up from 38 and 3; Level 2 from 1 to 16 of 25; LoRA with replay keeps old skills; hand-checked fastest kernels are genuine. Cluster agent: plus 3.3 and 12.2 points of goodput under heavy faults. Trust: the checker caught all nine planted cheats. The self-improvement loop runs end to end, and its official check told us exactly what to fix.",
    "Conclusion": "In one sentence: a small 1.7B model, with verification, writes correct GPU kernels for half of KernelBench Level 1 and beats torch.compile on 9 percent, and teaching it by verified examples took fused problems from 1 to 16 of 25. Examples change a small model's behaviour where instructions do not.",
    "Future work": "Next steps. Build the self-improvement gate from benchmark-like tasks; finish the paired tests that are queued, the learned bad-to-correct edits and the mixture of experts; one model with both skills; beating torch.compile with the 173 full-fusion solutions and tile tuning; a clean speed measurement for the live pipeline so the measured speed-up replaces the assumed 1.25; learned representation edits; and real multi-GPU runs, prepared on Kaggle.",
    "Thank you": "Thank you. We are happy to take questions.",
}
for title, note in NOTES.items():
    m = re.search(re.escape(f's.addText({js(title)}, {{ placeholder: "title" }});'), s)
    if not m:
        m = re.search(re.escape(f's.addText("{title}", {{ placeholder: "title" }});'), s)
    assert m, title
    nxt = s.find("s.addNotes(", m.end())
    nxt_slide = s.find("addSlide(", m.end()); nxt_cs = s.find("contentSlide(", m.end())
    bound = min(x for x in (nxt_slide, nxt_cs, len(s)) if x != -1)
    if nxt != -1 and nxt < bound:
        end = s.find(");\n", nxt) + 3
        s = s[:nxt] + f"s.addNotes({js(note)});\n" + s[end:]
    else:
        line_end = s.find("\n", m.end()) + 1
        s = s[:line_end] + f"s.addNotes({js(note)});\n" + s[line_end:]
open(P, "w").write(s)
json.dump(NOTES, open("speaker_notes.json", "w"), indent=1, ensure_ascii=False)
print("ok")

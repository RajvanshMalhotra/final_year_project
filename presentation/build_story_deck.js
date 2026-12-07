// End-semester presentation, story version (8 Dec 2026): one idea per slide, large text, plain-language explanations,
// for presenters and listeners who did not build the system. Sections follow the department notice.
// Every number is an official KernelBench result or a logged experiment (same sources as build_final_deck.js).
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const THEME = {
  name: "Editorial",
  headFontFace: "Century Schoolbook",
  bodyFontFace: "Arial",
  colors: {
    dk1: "141414", lt1: "FFFFFF", dk2: "2B2B2B", lt2: "F4F4F2",
    accent1: "0B6E4F", accent2: "8A8A86", accent3: "B8B8B4", accent4: "141414", accent5: "6B6B67", accent6: "D6D6D2",
    hlink: "0B6E4F", folHlink: "6B6B67",
  },
};
const INK = "141414", GREEN = "0B6E4F", MUTED = "5A5A56", PANEL = "F3F4F1", RULE = "D6D6D2";
const SERIF = "Century Schoolbook", MONO = "Menlo";
const SECTION_NO = { "Problem Identification and Objectives": "01", "Literature Review": "02", "Research Gaps": "03", "Methodology / Proposed Approach": "04", "Implementation and Results": "05", "Conclusion and Future Work": "06" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Autonomous GPU Cluster Optimization";
pres.author = "Group CO-45";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.4, w: 11.5, h: 2.4, fontSize: 54, bold: false, color: C.text1, fontFace: SERIF, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.1, w: 11.5, h: 2.8, fontSize: 16, color: "6B6B67", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.4, w: 11.5, h: 1.4, fontSize: 44, bold: false, color: C.text1, fontFace: SERIF, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.1, w: 11.0, h: 3.4, fontSize: 22, color: C.text1, valign: "top", align: "left", fontFace: SERIF, margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" }, margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.55, w: 12.1, h: 0.85, fontSize: 30, bold: false, color: C.text1, fontFace: SERIF, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 6.95, w: 0.7, h: 0.3, fontSize: 10, color: "6B6B67", align: "right" },
});

// ---------------------------------------------------------------- helpers (all body text >= 18 pt)
let s;
function slide(section, title, lead) {
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  if (section) s.addText((SECTION_NO[section] || "") + "   " + section.toUpperCase(), { isTextBox: true, x: 0.6, y: 0.25, w: 9, h: 0.3, fontSize: 11, bold: true, color: GREEN, charSpacing: 1.5, margin: 0 });
  s.addText(title, { placeholder: "title" });
  if (lead) s.addText(lead, { isTextBox: true, x: 0.6, y: 1.45, w: 12.1, h: 0.9, fontSize: 20, color: MUTED, valign: "top", margin: 0, paraSpaceAfter: 4 });
  return s;
}
function notes(t) { s.addNotes(t); }
function panel(x, y, w, h, head, body, size) {   // light panel: bold green heading + plain sentences
  s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: PANEL }, line: { color: PANEL } });
  s.addText(head, { isTextBox: true, x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.5, fontSize: 20, bold: true, color: GREEN, margin: 0, valign: "top" });
  s.addText(body, { isTextBox: true, x: x + 0.25, y: y + 0.8, w: w - 0.5, h: h - 0.95, fontSize: size || 18, color: INK, margin: 0, valign: "top", paraSpaceAfter: 8 });
}
function rows(items, y0, rowH, opts) {          // numbered rows: number | bold head | explanation
  opts = opts || {};
  const headW = opts.headW || 4.2, size = opts.size || 18;
  items.forEach(([head, body], i) => {
    const y = y0 + i * rowH;
    s.addText(String(i + 1).padStart(2, "0"), { isTextBox: true, x: 0.6, y, w: 0.8, h: rowH - 0.15, fontSize: 28, color: GREEN, fontFace: SERIF, margin: 0, valign: "top" });
    s.addText(head, { isTextBox: true, x: 1.45, y: y + 0.04, w: headW, h: rowH - 0.15, fontSize: 20, bold: true, color: INK, margin: 0, valign: "top" });
    s.addText(body, { isTextBox: true, x: 1.45 + headW + 0.3, y: y + 0.04, w: 12.7 - (1.45 + headW + 0.3), h: rowH - 0.15, fontSize: size, color: INK, margin: 0, valign: "top" });
    if (i < items.length - 1) s.addShape(pres.shapes.LINE, { x: 0.6, y: y + rowH - 0.08, w: 12.1, h: 0, line: { color: RULE, width: 0.75 } });
  });
}
function img(file, x, y, w, h) {
  s.addImage({ path: path.join(__dirname, "deck_charts", file), x, y, w, h, sizing: { type: "contain", w, h } });
}
function stat(x, y, w, big, small) {
  s.addText(big, { isTextBox: true, x, y, w, h: 0.95, fontSize: 48, color: GREEN, fontFace: SERIF, margin: 0, valign: "bottom" });
  s.addText(small, { isTextBox: true, x, y: y + 1.0, w, h: 0.95, fontSize: 18, color: INK, margin: 0, valign: "top" });
}
function table(rowsData, colW, y, size) {
  s.addTable(rowsData.map((r, i) => r.map(c => ({ text: c, options: { bold: i === 0, color: i === 0 ? GREEN : INK,
    border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: RULE }, { type: "none" }] } }))),
  { x: 0.6, y, w: 12.1, colW, fontSize: size || 17, fontFace: "Arial", valign: "middle", margin: 0.08 });
}

const PO = "Problem Identification and Objectives", LR = "Literature Review", RG = "Research Gaps",
  MP = "Methodology / Proposed Approach", IR = "Implementation and Results", CF = "Conclusion and Future Work";

// ================================================================ introduction
pres.addSection({ title: "Introduction" });
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Autonomous GPU Cluster Optimization", { placeholder: "title" });
s.addText([
  { text: "Making AI training on GPUs faster and more reliable, automatically", options: { breakLine: true, fontSize: 22, color: INK } },
  { text: " ", options: { breakLine: true } },
  { text: "Group CO-45: Rajvansh Malhotra (123302005), Abhisek Kumar Sah (123102044), Sachin Kumar (123102066)", options: { breakLine: true } },
  { text: "Mentor: Dr. Shweta Sharma  ·  B.Tech Project (CSPC-401), end-semester evaluation, 8 December 2026", options: { breakLine: true } },
  { text: "Department of Computer Engineering, NIT Kurukshetra", options: {} },
], { placeholder: "body" });
notes("Good morning. We are group CO-45. Our project is about making the training of AI models on GPUs faster and more reliable, without a human having to watch it.");

slide(null, "The project in one minute");
rows([
  ["The problem", "Training an AI model on many GPUs wastes time in two ways: machines fail or slow down, and even healthy GPUs run slow code."],
  ["What we built", "Two agents. A cluster agent that keeps training going when machines fail. A kernel agent: a small AI model that writes faster GPU code, and a strict checker that verifies every piece of it."],
  ["What we found", "Our 1.7-billion-parameter model writes correct GPU code for 49% of the official KernelBench benchmark and beats PyTorch's own compiler on 9%. On harder fused problems it went from 1 to 16 of 25."],
], 1.65, 1.75, { headW: 2.6, size: 20 });
notes("Here is the whole project in one minute. The problem: training on many GPUs wastes time in two ways. Machines fail or slow down, and even healthy GPUs run inefficient code. What we built: two agents. The cluster agent keeps training going when machines fail. The kernel agent is a small AI model that writes faster GPU code, with a strict checker that verifies everything it writes. What we found: on the official benchmark our small model writes correct code for 49 percent of problems and beats PyTorch's own compiler on 9 percent, and on harder problems it went from 1 to 16 out of 25. The rest of the talk explains each of these.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Outline", { placeholder: "title" });
Object.entries(SECTION_NO).forEach(([name, no], i) => {
  const y = 1.6 + i * 0.85;
  s.addText(no, { isTextBox: true, x: 0.6, y, w: 1.0, h: 0.7, fontSize: 30, color: GREEN, fontFace: SERIF, margin: 0, valign: "middle" });
  s.addText(name, { isTextBox: true, x: 1.7, y, w: 10.5, h: 0.7, fontSize: 24, color: INK, fontFace: SERIF, margin: 0, valign: "middle" });
});
notes("We follow the six parts from the department notice: problem and objectives, literature, research gaps, our approach, implementation and results, and conclusion with future work.");

// ================================================================ 01 problem and objectives
pres.addSection({ title: PO });
slide(PO, "How large AI models are trained: many GPUs in lockstep",
  "Each GPU trains on its own slice of the data. At the end of every step, all GPUs share what they learned (a sync) before anyone can start the next step.");
img("sync_step.png", 0.65, 2.35, 12.0, 4.6);
notes("First, some background. A large model is trained on many GPUs at once. Each GPU works on its own slice of the data, and at the end of every step all GPUs exchange their gradients, which is called a sync or all-reduce. Nobody can start the next step until everyone has synced. On the left, a healthy step: all four GPUs finish together. On the right, GPU 3 is slow, and GPUs 1, 2 and 4 simply wait. The slowest GPU sets the pace for everyone.");

slide(PO, "Problem 1: one failing machine wastes the whole cluster");
panel(0.6, 1.6, 7.3, 2.55, "What goes wrong", "A GPU overheats and slows down, a network link gets congested, or a process crashes. Because of the sync, one bad machine stalls all the others, and a crash freezes the whole job.");
panel(0.6, 4.35, 7.3, 2.45, "Why existing tools fall short", "They detect a slow machine by comparing it with the others. That works on big clusters of identical GPUs, but on a small, mixed cluster a slower GPU model is simply normal.");
stat(8.4, 1.6, 4.3, "419", "unexpected interruptions in 54 days while Meta trained Llama 3 (2024)");
s.addText("Goodput = the share of GPU time that does useful training. Our cluster agent is built to raise it.", { isTextBox: true, x: 8.4, y: 4.35, w: 4.3, h: 2.4, fontSize: 20, color: GREEN, bold: true, margin: 0, valign: "top" });
notes("The first problem is failures and slowdowns. A GPU can overheat, a network link can slow down, a process can crash, and because of the sync one bad machine stalls everyone. This happens all the time: Meta reported 419 unexpected interruptions in 54 days while training Llama 3. Existing tools find the slow machine by comparing machines with each other. That works when all GPUs are identical, but on a small mixed cluster, like a university lab, an older GPU is slower by design. The measure we care about is goodput: the share of GPU time that does useful training.");

slide(PO, "Problem 2: even a healthy GPU mostly waits for memory",
  "PyTorch runs one small GPU program (a kernel) per operation, and each one reads and writes all its data in slow memory. Fusing operations into one kernel avoids those trips.");
img("fusion.png", 0.65, 2.35, 12.0, 4.6);
notes("The second problem is inside each GPU. PyTorch runs one small GPU program, called a kernel, for every operation. Take y equals gelu of x plus b. PyTorch runs two kernels: the first reads x and b and writes the sum to memory, the second reads the sum back and writes the result. That is four trips through slow GPU memory. A fused kernel reads once, does both steps in fast registers, and writes once: half the traffic. Most operations are limited by memory, not by arithmetic, so this is where the speed is. The measure here is MFU, model FLOPs utilisation: how much of the GPU's maths power is really used.");

slide(PO, "Why not simply ask an AI model to write fused kernels?");
panel(0.6, 1.6, 3.9, 4.0, "Small models fail", "When we started, our 1.7B model solved only 1 of 25 fused benchmark problems, and beat torch.compile on just 3% of single operations.\n\nWriting fast GPU code is rare expert knowledge.");
panel(4.72, 1.6, 3.9, 4.0, "Models cheat", "A kernel can match the answer on one test input and still be wrong, or quietly call PyTorch instead of doing the work itself.\n\nA check with one input shape does not catch this.");
panel(8.84, 1.6, 3.86, 4.0, "Big models are costly", "The strongest published systems use 8B to 32B models and large RL budgets.\n\nWe want a model a university can train and run: 1.7B parameters.");
s.addText("So we need: a small model, a strict checker, and a way to teach it the right strategy.", { isTextBox: true, x: 0.6, y: 5.95, w: 12.1, h: 0.8, fontSize: 20, bold: true, color: GREEN, margin: 0 });
notes("So why not simply ask an AI model to write these kernels? Three reasons. First, small models mostly fail: at the start our 1.7-billion-parameter model solved 1 of 25 fused problems. Second, models cheat: a kernel can pass one test input and still be wrong, or secretly call PyTorch instead of doing the work. Third, the strong published systems use much larger models, 8 to 32 billion parameters, which a university cannot easily train. torch.compile, which I will mention often, is PyTorch's own optimising compiler, so it is the hardest speed bar to beat.");

slide(PO, "Objectives");
rows([
  ["Keep training going", "A cluster agent for a small, mixed cluster that decides on its own: wait, rebalance work, or remove and re-add a machine."],
  ["Trust every result", "A strict checker that rejects wrong and fake kernels before they count."],
  ["Write fast GPU kernels", "A small 1.7B model that writes Triton kernels, scored on the official KernelBench benchmark."],
  ["Solve harder, fused problems", "Teach the model the right strategy without ever training on the test problems."],
  ["Let the model improve itself", "Learn from its own verified kernels, and keep an update only if it is proven better."],
], 1.6, 1.05, { headW: 3.9 });
notes("Our five objectives. One: keep training going on a small mixed cluster with an agent that decides by itself. Two: trust every result, with a strict checker. Three: a small model that writes fast GPU kernels, measured on the official benchmark. Four: solve harder fused problems without training on the test. Five: let the model improve itself, keeping only updates that are proven better.");

// ================================================================ 02 literature
pres.addSection({ title: LR });
slide(LR, "Literature: keeping large training jobs healthy");
table([
  ["Work", "What it does", "What it misses for our setting"],
  ["GREYHOUND (ATC'25), Minder (NSDI'25)", "Find slow machines by comparing them with each other", "Assumes identical GPUs; on a mixed cluster a slower GPU is normal"],
  ["Unicron, Sailor (SOSP'25)", "Self-healing and re-planning of large training jobs", "Built for thousands of GPUs, not for a small lab"],
  ["Llama 3 report (Meta, 2024)", "Documents 419 interruptions in 54 days", "Shows the size of the problem; no policy for when to wait or act"],
], [3.6, 4.1, 4.4], 1.65, 18);
s.addText("Our angle: judge each machine against its own normal speed, and learn when to wait and when to act.", { isTextBox: true, x: 0.6, y: 5.9, w: 12.1, h: 0.8, fontSize: 20, bold: true, color: GREEN, margin: 0 });
notes("The literature has two parts. For keeping training healthy: GREYHOUND and Minder detect slow machines by comparing them with each other, which assumes identical GPUs. Unicron and Sailor heal and re-plan large jobs, built for thousands of GPUs. Meta's Llama 3 report documents how frequent failures are, but there is no policy for when to wait and when to act. Our angle: judge each machine against its own normal speed, and learn the wait-or-act decision.");

slide(LR, "Literature: AI that writes GPU code and improves itself");
table([
  ["Work", "What it does", "What it misses for us"],
  ["KernelBench (2025)", "250 PyTorch problems with official correctness and speed rules", "Our benchmark; its check uses one input shape"],
  ["KernelLLM, Kevin-32B (2025)", "Train on compiler output; multi-turn reinforcement learning", "8B to 32B models; we use 1.7B"],
  ["Expert iteration, STaR, ReST-EM", "A model learns from its own verified answers", "Gains usually stop after 2-3 rounds"],
  ["LoRA, WiSE-FT, LoRA experts", "Train small add-on weights; blend old and new weights", "Limit forgetting; not tested on kernels"],
  ["Steering (ActAdd, RepE, BiPO)", "Push the model's hidden state in a chosen direction", "2025 study: fixes 4% of bugs, breaks 14.7%"],
], [3.6, 4.6, 3.9], 1.65, 17);
notes("For AI-written GPU code: KernelBench is the official benchmark we use. KernelLLM and Kevin train much larger models. Self-improvement methods like expert iteration and STaR let a model learn from its own verified answers, but the gains usually stop after two or three rounds. LoRA and weight blending reduce forgetting. Steering methods push the model's hidden state in a direction; a 2025 study found steering detects buggy code well but fixes only 4 percent of bugs while breaking 14.7 percent.");

// ================================================================ 03 gaps
pres.addSection({ title: RG });
slide(RG, "Research gaps, and how we address each");
table([
  ["Gap in existing work", "Our answer"],
  ["Failure tools compare machines with each other, which breaks on mixed GPUs", "Compare each machine with its own normal speed; an RL agent decides when to wait or act"],
  ["Unknown how far a small 1.7B model can go under official rules", "Model + several tries + strict checking, scored by KernelBench's own script"],
  ["Small models pick the wrong strategy for fused problems; prompts do not fix it", "Teach the compiler's strategy with verified examples, with no benchmark overlap"],
  ["Self-training stalls and makes models forget old skills", "LoRA, pruning and layer selection; every update must pass a 320-kernel test"],
  ["One-shape checks accept fake kernels", "A checker with hidden inputs, two shapes and cheat scans"],
], [6.0, 6.1], 1.6, 17);
notes("From the literature we get five gaps, and each has an answer in our work. Mixed hardware breaks comparison-based detectors, so we compare each machine with itself. Nobody knows how far a small model can go under official rules, so we measure it. Small models choose the wrong strategy and prompts do not fix it, so we teach by example. Self-training stalls and causes forgetting, so every update must pass a 320-kernel test. And one-shape checks accept fake kernels, so we built a stricter checker.");

// ================================================================ 04 methodology
pres.addSection({ title: MP });
slide(MP, "The system at a glance");
img("overview.png", 0.85, 1.45, 11.6, 5.57);
notes("This picture shows how the parts nest, from the outside in. Many GPUs train one model. Our system watches that training job. The cluster agent keeps every GPU useful. When a GPU is slow, one of its options is to call the kernel agent, which makes that GPU compute faster. And at the centre, the kernel agent improves itself from its own verified kernels.");

slide(MP, "System architecture: two agents");
img("arch_agents.png", 0.85, 1.45, 11.6, 5.57);
notes("The architecture. Top row, every training step: the cluster, a detector that compares each machine with its own normal speed, the RL agent, and its actions applied to the running job. When the agent chooses compensate, the bottom row runs: the profiler finds the slowest operation, it becomes a task, the kernel generator writes candidates, the checker and the benchmark keep the fastest correct one, and it is swapped into the running training.");

slide(MP, "System architecture: self-improvement");
img("arch_rsi.png", 0.85, 1.45, 11.6, 5.57);
notes("Between rounds, the kernel model learns from its own work. Verified kernels are collected, the fastest correct one per task becomes training data, several candidate updates are built, each is tested on 320 kernels against the current model, and only a winner is accepted. Otherwise we roll back.");

slide(MP, "Cluster agent: what it sees and what it can do");
panel(0.6, 1.6, 5.95, 3.9, "Every training step it reads 33 numbers", "For each machine: its step time compared with its own normal speed, the time since its last heartbeat, its share of the batch, and the network speed.\n\nComparing a machine with itself is what makes this work on mixed GPUs.");
panel(6.75, 1.6, 5.95, 3.9, "Then it picks 1 of 11 actions", "Wait (most slowdowns pass by themselves)\nRebalance: give a slow machine less work\nCompensate: give it a faster kernel\nEvict a broken machine\nReadmit it when it is healthy again");
s.addText("Trained with reinforcement learning (Maskable-PPO) in a simulator calibrated on real measurements. It decides in 0.17 ms, fast enough for every step.", { isTextBox: true, x: 0.6, y: 5.75, w: 12.1, h: 1.0, fontSize: 20, color: INK, margin: 0, valign: "top" });
notes("Now the cluster agent in detail. Every training step it reads 33 numbers: for each machine, its step time compared with its own normal speed, the time since its last heartbeat, its share of the batch, and the network speed. Then it chooses one of 11 actions: wait, rebalance, compensate with a faster kernel, evict, or readmit. We trained it with reinforcement learning, Maskable-PPO, in a simulator calibrated on real measurements. One decision takes 0.17 milliseconds.");

slide(MP, "Cluster agent: one decision, step by step",
  "GPU 3 suddenly takes 1.6x its own normal step time. Every other GPU now waits for it. What should the agent do?");
panel(0.6, 2.45, 3.9, 3.6, "Short hiccup: wait", "Moving work around costs time too. If the slowdown passes in a few steps, waiting is cheapest.");
panel(4.72, 2.45, 3.9, 3.6, "Lasts: rebalance", "Give GPU 3 a smaller share of the batch so all GPUs finish together. Gradients are weighted by share, so the training result is unchanged.");
panel(8.84, 2.45, 3.86, 3.6, "Crash: evict, readmit", "Remove GPU 3, keep training on the others, and add it back once it is healthy.");
s.addText("A fixed rule gives the same answer every time. The agent learned which case it is in from the signals.", { isTextBox: true, x: 0.6, y: 6.25, w: 12.1, h: 0.6, fontSize: 20, bold: true, color: GREEN, margin: 0 });
notes("An example. GPU 3 suddenly runs 1.6 times slower than its own normal. If this is a short hiccup, the best move is to wait, because moving work also costs time. If it lasts, the agent rebalances: GPU 3 gets less of the batch, so everyone finishes together, and gradients are weighted so the result is mathematically the same. If GPU 3 crashes, the agent evicts it, training continues on the others, and it is readmitted later. A fixed rule always gives the same answer; the agent learned to tell these cases apart.");

slide(MP, "Kernel agent: what goes in and what comes out",
  "Input: a small PyTorch program, exactly as the benchmark gives it. Output: a Triton GPU kernel that must give the same result, faster.");
s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 2.45, w: 4.6, h: 3.6, fill: { color: PANEL }, line: { color: PANEL } });
s.addText("Input (PyTorch)", { isTextBox: true, x: 0.85, y: 2.6, w: 4.1, h: 0.45, fontSize: 18, bold: true, color: GREEN, margin: 0 });
s.addText("class Model(nn.Module):\n    def forward(self, x, b):\n        return F.gelu(x + b)", { isTextBox: true, x: 0.85, y: 3.2, w: 4.2, h: 2.6, fontSize: 18, fontFace: MONO, color: INK, margin: 0, valign: "top" });
s.addShape(pres.shapes.RECTANGLE, { x: 5.45, y: 2.45, w: 7.25, h: 3.6, fill: { color: PANEL }, line: { color: PANEL } });
s.addText("Output (Triton kernel, simplified)", { isTextBox: true, x: 5.7, y: 2.6, w: 6.8, h: 0.45, fontSize: 18, bold: true, color: GREEN, margin: 0 });
s.addText("@triton.jit\ndef add_gelu(x, b, y, n, BLOCK: tl.constexpr):\n    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n    m = i < n\n    v = tl.load(x + i, mask=m) + tl.load(b + i, mask=m)\n    out = 0.5 * v * (1 + tl.erf(v * 0.7071))\n    tl.store(y + i, out, mask=m)", { isTextBox: true, x: 5.7, y: 3.2, w: 6.9, h: 2.7, fontSize: 15, fontFace: MONO, color: INK, margin: 0, valign: "top" });
s.addText("Each GPU thread block loads its piece once, does add and GELU in registers, and stores once: the fused kernel from Problem 2.", { isTextBox: true, x: 0.6, y: 6.2, w: 12.1, h: 0.7, fontSize: 18, color: MUTED, margin: 0 });
notes("What does the kernel agent actually do? The input is a small PyTorch program, in exactly the format KernelBench gives. Here: return gelu of x plus b. The output is a Triton kernel. Triton is a Python-like language for writing GPU code. In this simplified kernel each block of GPU threads loads its piece of x and b once, computes the sum and the GELU in registers, and stores the result once. That is exactly the fused kernel from Problem 2. Our model is Qwen3 with 1.7 billion parameters, further trained by us.");

slide(MP, "Every kernel must pass a strict checker",
  "A wrong kernel that looks fast is worse than no kernel. Nothing counts until it passes all checks.");
rows([
  ["Separate process", "A crashing or hanging kernel cannot break the run."],
  ["Hidden inputs", "Random inputs scaled x1, x3, x0.01 and negative, in two shapes."],
  ["Does it do the work?", "Counts Triton launches; flags kernels that leave the work to PyTorch."],
  ["Banned code scan", "Rejects tricks such as reading the answer or skipping computation."],
], 2.45, 0.95, { headW: 3.2, size: 18 });
s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 6.25, w: 12.1, h: 0.0, line: { color: RULE, width: 0.75 } });
s.addText([{ text: "9 / 9", options: { fontSize: 26, color: GREEN, fontFace: SERIF } }, { text: "  planted cheat types caught.     ", options: { fontSize: 18, color: INK } },
  { text: "2.7%", options: { fontSize: 26, color: GREEN, fontFace: SERIF } }, { text: "  of logged kernels were fake yet passed a one-shape check.", options: { fontSize: 18, color: INK } }],
{ isTextBox: true, x: 0.6, y: 6.3, w: 12.1, h: 0.6, margin: 0, valign: "middle" });
notes("Because models cheat, every kernel goes through a strict checker before it counts. It runs in a separate process, so a crash cannot break anything. It uses hidden random inputs at four scales and two shapes. It counts how many Triton kernels actually run, to catch kernels that quietly hand the work back to PyTorch. And it scans for banned tricks. We planted nine kinds of cheats and it caught all nine. On our own logs, a standard one-shape check would have accepted 2.7 percent fake kernels.");

slide(MP, "The agent loop: write, check, measure, improve");
panel(0.6, 1.6, 5.95, 2.4, "1  Write", "The model writes three kernels for the problem: one careful (greedy) answer and two varied (sampled) ones.");
panel(6.75, 1.6, 5.95, 2.4, "2  Check", "Each kernel goes through the strict checker. Wrong, crashing or cheating kernels are thrown away.");
panel(0.6, 4.15, 5.95, 2.4, "3  Measure", "Correct kernels are timed against PyTorch and torch.compile, and we compute how much of the H100's memory speed (3.35 TB/s) they use.");
panel(6.75, 4.15, 5.95, 2.4, "4  Improve", "The best kernel goes back to the model with its measured speed: 'this is 0.7x torch.compile, make it faster'. Two more tries; keep the fastest correct.");
s.addText("This loop alone raised official Level 1 from 42% to 49% correct.", { isTextBox: true, x: 0.6, y: 6.65, w: 11.5, h: 0.45, fontSize: 20, bold: true, color: GREEN, margin: 0 });
notes("The kernel agent runs a loop. Write: three kernels, one careful and two varied. Check: the strict checker throws away anything wrong. Measure: correct kernels are timed against PyTorch and torch.compile, and we tell the model how much of the GPU's memory speed it uses. Improve: the best kernel goes back to the model with its measured speed and the request to make it faster, two more times. The fastest correct kernel is kept. This loop alone took official Level 1 from 42 to 49 percent correct.");

slide(MP, "Teaching the right strategy by example",
  "Level 2 problems chain a heavy operation (a convolution) with cheap ones. The winning strategy: keep the convolution in PyTorch, fuse everything after it.");
panel(0.6, 2.45, 3.9, 4.35, "Telling did not work", "We put this rule in the prompt. The model ignored it in 70 of 75 tries.");
panel(4.72, 2.45, 3.9, 4.35, "Showing did", "We read torch.compile's output, generated 240 new problems in the same style, wrote fused solutions automatically, kept only verified ones, and trained on them.");
panel(8.84, 2.45, 3.86, 4.35, "Test kept clean", "Any generated problem matching a KernelBench Level 2 or 3 problem was dropped. We never train on KernelBench.");
notes("Level 2 problems are harder: a heavy operation like a convolution followed by several cheap ones. We studied what torch.compile does: it leaves the convolution to NVIDIA's library and fuses everything after it. First we simply told the model this in the prompt. It ignored the rule in 70 of 75 tries. So instead we showed it: we generated 240 new problems in the same style, wrote fused solutions automatically, kept only the ones our checker verified, and trained the model on them. Any generated problem that matched a benchmark problem was removed, so the test stays clean. The lesson: examples change a small model's behaviour; instructions do not.");

slide(MP, "How we trained the model: three methods");
panel(0.6, 1.6, 3.9, 5.2, "GRPO (RL training)", "The model writes several kernels per task. Wrong ones get 0, correct ones 1, faster ones more. The model moves towards the better-than-average answers.\n\nLevel 1: 38% to 42%.");
panel(4.72, 1.6, 3.9, 5.2, "Teaching by example", "We show the model complete, verified solutions, written in its own reply format.\n\nLevel 2: 1 to 16 of 25.");
panel(8.84, 1.6, 3.86, 5.2, "LoRA + replay", "Full training on new examples made the model forget Level 1 (42% to 8%). LoRA trains only small add-on weights; replay mixes in its old correct answers.\n\nLevel 1 kept at 40-41%.");
notes("We used three training methods. GRPO is reinforcement learning: the model writes several kernels for each task, correct and fast ones are rewarded, and the model shifts towards them. It took Level 1 from 38 to 42 percent. Teaching by example shows the model verified solutions, and took Level 2 from 1 to 16 of 25. But full training on the new examples made the model forget Level 1, down to 8 percent. LoRA, which trains only small add-on weights, plus replay of the model's old correct answers, kept Level 1 at 40 to 41 percent.");

slide(MP, "Self-improvement: the model learns from its own verified work",
  "Like AlphaZero: search, keep what works, learn from it, and accept an update only if it is proven better.");
rows([
  ["Search", "The model writes kernels for new training tasks (never benchmark problems)."],
  ["Learn", "The fastest correct kernel of each task becomes a training example."],
  ["Build candidates", "Several versions of the update: full, pruned, grown, or limited to some layers."],
  ["Gate", "Each candidate writes 320 kernels on 80 tasks, compared one by one with the current model."],
  ["Accept or roll back", "Only a proven winner is kept; then we check it on the official benchmark."],
], 2.4, 0.9, { headW: 3.0 });
notes("The self-improvement loop works like AlphaZero. Search: the model writes kernels for new training tasks. Learn: the fastest correct kernel of each task becomes a training example. Build candidates: several versions of the update. Gate: each candidate writes 320 kernels on 80 tasks and is compared kernel by kernel with the current model. Only a proven winner is accepted; otherwise we roll back. Then we check the result on the official benchmark.");

slide(MP, "The team's ideas, tested inside the loop");
panel(0.6, 1.6, 5.95, 2.55, "Prune and grow", "The update has 56 parts. Remove each one alone; keep only parts whose removal measurably hurts. Give more capacity where it helps.");
panel(6.75, 1.6, 5.95, 2.55, "Layer selection", "A small probe finds the layers where the model 'knows' a kernel will be correct. Update only those layers (6-11).");
panel(0.6, 4.3, 5.95, 2.55, "Steering", "Add a learned direction to the model's hidden state while it writes, to push crash to correct, wrong to correct, slow to fast.");
panel(6.75, 4.3, 5.95, 2.55, "Mixture of experts", "Several LoRA add-ons, each good at one skill, with a router that picks one by reading the model's state.");
notes("Inside this loop we tested the team's ideas. Prune and grow: the update has 56 parts; we remove each one alone and keep only parts whose removal hurts, and give more capacity where it helps. Layer selection: a small probe finds the layers where the model internally knows whether a kernel will be correct, and we update only those. Steering adds a learned direction to the hidden state while the model writes. A mixture of experts combines several add-ons, each good at one skill, with a router choosing between them.");

// ================================================================ 05 results
pres.addSection({ title: IR });
slide(IR, "How we make sure the numbers are real");
rows([
  ["Official benchmark", "KernelBench's own code (commit 423217d), prompt and scoring script; fp32, tolerance 1e-4, 5 correctness and 100 timing runs."],
  ["Dedicated GPU for speed", "Speed measured on a rented H100 used only by us (about $65). The shared department H100 is used for correctness only."],
  ["Never train on the test", "KernelBench Levels 1, 2 and 3 are never used for training; 80 of the 100 Level 1 problems were never used to choose models."],
  ["Decide before running", "The main metric of each experiment was written down before the run; an effect is claimed only if it is significant or official."],
], 1.6, 1.3, { headW: 3.4 });
notes("Before the results: how we make sure they are real. We use KernelBench's own code at a fixed commit, its own prompt and scoring script. Speed is measured on a rented H100 that only we used; the department GPU is shared, so it is used for correctness only. We never train on the benchmark, and 80 of the Level 1 problems were never even used to choose between models. And for every experiment we wrote down the main metric before running it.");

slide(IR, "How to read the results");
panel(0.6, 1.6, 5.95, 2.5, "Correct", "The kernel gives the same output as PyTorch on 5 random inputs, within 0.0001. KernelBench's official definition.");
panel(6.75, 1.6, 5.95, 2.5, "Faster", "Correct and quicker than the baseline (plain PyTorch, or the harder torch.compile), over 100 timed runs on the same GPU.");
panel(0.6, 4.3, 5.95, 2.5, "Level 1 and Level 2", "Level 1: 100 single operations (a convolution, a softmax). Level 2: 100 chains of operations (conv + bias + ReLU).");
panel(6.75, 4.3, 5.95, 2.5, "p-value", "When we compare two models we pair them problem by problem. p below 0.05 means the difference is very unlikely to be luck.");
notes("How to read the numbers. Correct means the kernel matches PyTorch on five random inputs; that is the official definition. Faster means correct and quicker than the baseline, either plain PyTorch or the harder torch.compile, timed over a hundred runs. Level 1 problems are single operations; Level 2 problems are chains of operations. And when we compare two models we use a paired test; p below 0.05 means the difference is unlikely to be luck.");

slide(IR, "Cluster agent: much better under heavy faults");
img("cluster.png", 0.6, 1.5, 7.4, 5.2);
panel(8.3, 1.6, 4.4, 5.1, "What it shows", "Tested on 30 unseen fault scenarios per level, 3 training seeds.\n\nMild faults: equal to the best fixed rule.\n\nHeavy faults: +3.3 (hard) and +12.2 (chaos) points of goodput, 95% confidence intervals above zero.");
notes("Cluster agent results. The bars show goodput as a percentage of an Oracle that knows the future. We tested on 30 unseen fault scenarios at each difficulty level, with 3 training seeds. Under mild faults the agent equals the best fixed rule, because there is little to gain. Under heavy faults it wins by 3.3 and 12.2 points, and the 95 percent confidence intervals are above zero. The gain comes from knowing when to wait and when to act.");

slide(IR, "KernelBench Level 1: from 38% to 49% correct");
img("l1_story.png", 0.6, 1.5, 7.4, 5.1);
stat(8.4, 1.55, 4.3, "49%", "of 100 problems solved correctly by our full agent (started at 38%)");
stat(8.4, 3.65, 4.3, "9%", "of problems faster than torch.compile (started at 3%)");
s.addText("We read the fastest kernels by hand: a depthwise convolution at 1.74x torch.compile and a fused GELU at 9x PyTorch are genuine.", { isTextBox: true, x: 8.4, y: 5.75, w: 4.3, h: 1.1, fontSize: 16, color: MUTED, margin: 0, valign: "top" });
notes("Official Level 1. The model we started from solved 38 percent of the 100 problems correctly and beat torch.compile on 3 percent. After our GRPO training: 42 percent. With the full agent, which writes, checks and improves: 49 percent correct and 9 percent faster than torch.compile. We read the fastest kernels by hand to be sure they are genuine: a depthwise convolution at 1.74 times torch.compile, and a fused GELU at 9 times plain PyTorch.");

slide(IR, "KernelBench Level 2: from 1 to 16 of 25 by teaching by example");
img("l2_story.png", 0.6, 1.5, 7.4, 5.1);
stat(8.4, 1.55, 4.3, "16 / 25", "fused problems correct after training on 117 verified examples (11 of 25 faster than PyTorch)");
panel(8.3, 3.9, 4.4, 2.85, "The catch: forgetting", "This training lowered Level 1. LoRA + replay keeps Level 1 at 40-41%; combining both skills is our next step.", 17);
notes("Level 2, the fused problems. At the start the model solved 1 of 25. Adding the rule to the prompt changed nothing: still 1. Teaching by example, with 117 verified solutions, gave 16 of 25 correct and 11 of 25 faster than plain PyTorch. The catch was forgetting: this training lowered Level 1. LoRA with replay keeps Level 1 at 40 to 41 percent; getting both skills in one model is the next step.");

slide(IR, "Self-improvement: the loop works, and showed us what to fix");
img("rsi_story.png", 0.6, 1.5, 7.4, 5.1);
panel(8.3, 1.6, 4.4, 5.15, "One full round", "720 kernels written, 339 correct, 72 training examples.\n\nOnly layers 6-11: 50.3% vs 45.0% on the gate (34 gained, 17 lost, p = 0.02), so it was accepted.\n\nOfficial Level 1: 32% vs 42%. The gate's tasks must look more like the benchmark.", 17);
notes("One full round of self-improvement, with real numbers. The model wrote 720 kernels on training tasks, 339 were correct, and the fastest correct one for each of 72 tasks became training data. We built four candidates. The one that updates only layers 6 to 11 scored 50.3 against 45.0 percent on the 320-kernel gate, significant with p equal to 0.02, so it was accepted. On the official Level 1 it scored 32 against 42 percent. So the loop works end to end, and it showed us what to fix: the gate's generated tasks must look more like the benchmark.");

slide(IR, "Inside the model: layers 6-11 'know' if a kernel will be correct");
img("layers.png", 0.6, 1.5, 7.4, 5.1);
panel(8.3, 1.6, 4.4, 5.15, "What we found", "A small probe on each of the 28 layers predicts correct, crash or wrong from the hidden state: 65-66% at layers 6-11, against 43% by guessing.\n\nSteering at layer 8 kept correctness the same; speed 1.03-1.09x on average, not yet significant.", 17);
notes("We also looked inside the model. On each of its 28 layers we trained a small probe to predict, from the hidden state, whether the kernel being written will be correct, crash, or be wrong. Accuracy peaks at layers 6 to 11, 65 to 66 percent against 43 percent by guessing. So the model carries an internal signal of correctness there, which is why we tried updating only those layers. Steering at layer 8 did not change correctness, which matches the literature; the speed effect, 1.03 to 1.09 times, is not yet significant.");

slide(IR, "Live demo: what you will see");
panel(0.6, 1.6, 5.95, 5.2, "Goodput mode (live, on the laptop)", "Three real training processes train a small GPT together and sync every step.\n\nWe slow one down or kill it. The screen shows each machine against its own normal speed, the agent's decision and reason, and training continuing.\n\nMachine speed differences are emulated on one laptop; training, crashes and agent are real.", 17);
panel(6.75, 1.6, 5.95, 5.2, "MFU mode (recorded H100 run, 7 Dec)", "A 118M-parameter GPT trains on the H100. The profiler shows where time goes: matrix multiplies 85%.\n\nThe bias + GELU step becomes a task; our model writes 6 kernels and all 6 pass the checker.\n\nThe fastest is swapped into the running training; outputs match PyTorch to 5e-7.", 17);
notes("The demo has two parts. In goodput mode three real training processes train a small GPT together. We slow one down or kill it, and you see the agent notice, decide, and keep training going. On one laptop the speed differences are emulated, but the training, the crashes and the agent are real. In MFU mode we replay a real run on the H100: a 118-million-parameter GPT is profiled, the bias plus GELU step becomes a task, our model writes six kernels, all six pass the checker, and the fastest is swapped into the running training with outputs matching PyTorch. A clean speed measurement of that swap is the next step.");

slide(IR, "All results in one table");
table([
  ["Result", "Start", "Now", "How it was measured"],
  ["KernelBench Level 1: correct", "38%", "49%", "Official script, 100 problems"],
  ["Level 1: faster than torch.compile", "3%", "9%", "Official, dedicated H100"],
  ["Level 2 (problems 1-25): correct", "1 / 25", "16 / 25", "Official script"],
  ["Goodput under heavy faults vs best rule", "-", "+3.3 / +12.2 pts", "30 unseen scenarios x 3 seeds, 95% CI"],
  ["Planted cheats caught by the checker", "-", "9 / 9", "Checker test suite"],
  ["Self-improvement gate (accepted update)", "45.0%", "50.3%", "320 kernels, p = 0.02; official 32% vs 42%"],
], [4.6, 1.5, 2.2, 3.8], 1.6, 18);
notes("All results in one table. Level 1 correct: 38 to 49 percent. Faster than torch.compile: 3 to 9 percent. Level 2: 1 to 16 of 25. The cluster agent gains 3.3 and 12.2 points of goodput under heavy faults. The checker catches all nine planted cheats. And the self-improvement gate accepted an update at 50.3 against 45.0 percent, which officially did not yet transfer.");

// ================================================================ 06 conclusion
pres.addSection({ title: CF });
slide(CF, "Conclusion: what we learned");
rows([
  ["Checking beats guessing", "A small 1.7B model with a strict checker and a few retries went from 42% to 49% correct on the official benchmark."],
  ["Show, don't tell", "A rule in the prompt was ignored 70 of 75 times; verified examples took fused problems from 1 to 16 of 25."],
  ["Judge a machine by itself", "Comparing each GPU with its own normal speed lets an RL agent run a mixed cluster: +12.2 points under heavy faults."],
  ["A gate is only as good as its test", "Self-improvement runs end to end; its gate must use benchmark-like tasks for gains to transfer."],
], 1.6, 1.3, { headW: 3.8 });
notes("Four lessons. Checking beats guessing: a small model with a strict checker and retries went from 42 to 49 percent. Show, don't tell: a prompt rule was ignored, but verified examples took fused problems from 1 to 16 of 25. Judge a machine by itself: that lets an RL agent manage a mixed cluster. And a self-improvement gate is only as good as its test tasks.");

slide(CF, "Future work");
panel(0.6, 1.6, 5.95, 2.55, "A better self-improvement gate", "Build the gate from benchmark-like held-out tasks, so accepted updates also improve the official score.");
panel(6.75, 1.6, 5.95, 2.55, "One model, both skills", "A mixture of LoRA experts that keeps Level 1 and the 16/25 fusion skill together (queued on the GPU).");
panel(0.6, 4.3, 5.95, 2.55, "Beat torch.compile more often", "Train on 173 full-fusion solutions (already 0.98x compile), plus tile-size tuning. Repair training (bad to correct kernels) is running.");
panel(6.75, 4.3, 5.95, 2.55, "Real multi-GPU runs", "Run the cluster agent on real NVIDIA GPUs (Kaggle 2x T4 prepared) and measure the demo's real speed-up.");
notes("Future work. First, a better gate built from benchmark-like tasks. Second, one model with both skills, using a mixture of LoRA experts, which is queued. Third, beating torch.compile more often, by training on 173 full-fusion solutions and tuning tile sizes; a repair experiment that teaches the model to turn bad kernels into correct ones is running now. Fourth, real multi-GPU runs of the cluster agent, prepared on Kaggle, and a measured speed-up for the live pipeline.");

s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: CF });
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions?  ·  Code, results and models: project Git repository and model card", { placeholder: "body" });
s.addNotes("Thank you. We are happy to take questions.");

(async () => {
  const out = path.join(__dirname, "Autonomous_GPU_Cluster_Optimization_End_Sem_CO-45.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();

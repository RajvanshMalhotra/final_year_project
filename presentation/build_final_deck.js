// End-semester presentation (CO-45, 8 Dec 2026). Sections follow the department notice:
// Problem & Objectives, Literature Review, Research Gaps, Methodology, Implementation & Results, Conclusion & Future Work.
// Every number is an official KernelBench result or a logged experiment (docs/research/2026-12-05-vast-results.md).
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
// editorial minimal: ink on white, ONE accent (forest green); every former colour role maps to ink, accent or grey
const HEX = { ink: "141414", dark: "FFFFFF", light: "FFFFFF", blue: "0B6E4F", orange: "0B6E4F", green: "0B6E4F", muted: "6B6B67", grid: "E6E6E2", white: "FFFFFF", grey: "B8B8B4" };
const SECTION_NO = { "Problem Identification and Objectives": "01", "Literature Review": "02", "Research Gaps": "03", "Methodology / Proposed Approach": "04", "Implementation and Results": "05", "Conclusion and Future Work": "06" };

// charts are images (make_deck_charts.py): Keynote and PDF converters drop native PowerPoint charts
function addChartImage(slide, file, x, y, w, h) {
  slide.addImage({ path: path.join(__dirname, "deck_charts", file), x, y, w, h, sizing: { type: "contain", w, h }, objectName: file });
}

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Autonomous GPU Cluster Optimization";
pres.author = "Group CO-45";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.6, w: 11.5, h: 2.4, fontSize: 54, bold: false, color: C.text1, fontFace: "Century Schoolbook", valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.3, w: 11.5, h: 2.4, fontSize: 16, color: "6B6B67", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.4, w: 11.5, h: 1.4, fontSize: 44, bold: false, color: C.text1, fontFace: "Century Schoolbook", valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.1, w: 11.0, h: 3.4, fontSize: 22, color: C.text1, valign: "top", align: "left", fontFace: "Century Schoolbook", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.8, fontSize: 30, bold: false, color: C.text1, fontFace: "Century Schoolbook", valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.2, y: 6.95, w: 0.7, h: 0.3, fontSize: 10, color: "6B6B67", align: "right" },
});
function contentSlide(section) {
  const sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  sl.addText((SECTION_NO[section] || "") + "   " + section.toUpperCase(), { isTextBox: true, x: 0.6, y: 0.3, w: 8, h: 0.3, fontSize: 11, bold: true, color: HEX.blue, charSpacing: 1.5, margin: 0, objectName: "section marker" });
  return sl;
}
function bullets(slide, items, opt) {
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    Object.assign({ isTextBox: true, fontSize: 16, color: HEX.ink, paraSpaceAfter: 8, valign: "top", margin: 0.05 }, opt));
}
function card(slide, x, y, w, h, head, body, color, name) {   // editorial block: accent lead line + text, no box
  slide.addText(head, { isTextBox: true, x: x, y: y + 0.05, w: w - 0.2, h: 0.5, fontSize: 16, bold: true, color: HEX.blue, margin: 0, objectName: name + " head" });
  slide.addText(body, { isTextBox: true, x: x, y: y + 0.6, w: w - 0.2, h: h - 0.65, fontSize: 14, color: HEX.ink, valign: "top", margin: 0, objectName: name + " body" });
}
function ecard(slide, x, y, w, h, head, body, name) {   // explainer block: larger body text
  slide.addText(head, { isTextBox: true, x: x, y: y + 0.05, w: w - 0.2, h: 0.5, fontSize: 18, bold: true, color: HEX.blue, margin: 0, objectName: name + " head" });
  slide.addText(body, { isTextBox: true, x: x, y: y + 0.62, w: w - 0.2, h: h - 0.67, fontSize: 16, color: HEX.ink, valign: "top", margin: 0, objectName: name + " body" });
}
function stat(slide, x, y, w, big, small, color, name) {
  slide.addText(big, { isTextBox: true, x, y, w, h: 1.0, fontSize: 50, bold: false, color: HEX.blue, fontFace: "Century Schoolbook", margin: 0, objectName: name + " number" });
  slide.addText(small, { isTextBox: true, x, y: y + 1.0, w, h: 0.8, fontSize: 14, color: HEX.muted, margin: 0, valign: "top", objectName: name + " label" });
}
function circleStep(slide, x, y, n, label, color, name) {   // big serif numeral + label, left-aligned
  slide.addText("0" + n, { isTextBox: true, x: x - 0.5, y: y - 0.1, w: 1.2, h: 0.75, fontSize: 34, color: HEX.blue, fontFace: "Century Schoolbook", margin: 0, objectName: name + " number" });
  slide.addText(label, { isTextBox: true, x: x - 0.5, y: y + 0.7, w: 2.15, h: 1.3, fontSize: 13, color: HEX.ink, align: "left", valign: "top", margin: 0, objectName: name + " label" });
}
const chartBase = { catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt", valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 12, dataLabelColor: HEX.ink, titleFontSize: 14, titleColor: HEX.ink };

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Autonomous GPU Cluster Optimization", { placeholder: "title" });
s.addText([
  { text: "A self-healing cluster agent and a self-improving GPU-kernel agent", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Group CO-45: Rajvansh Malhotra (123302005), Abhisek Kumar Sah (123102044), Sachin Kumar (123102066)", options: { breakLine: true } },
  { text: "Mentor: Dr. Shweta Sharma  ·  B.Tech Project (CSPC-401), end-semester evaluation, 8 December 2026", options: { breakLine: true } },
  { text: "Department of Computer Engineering, NIT Kurukshetra", options: {} },
], { placeholder: "body" });
s.addNotes("Good morning. We are group CO-45. Our project makes AI training on GPUs more efficient, automatically. Training wastes GPU time in two ways: machines crash or slow down, and even healthy GPUs run inefficient code. We built one agent for each problem: a cluster agent that keeps training going when machines fail, and a kernel agent, a small language model that writes faster GPU code and checks it. All kernel results are on the official KernelBench benchmark.");

// ---------------------------------------------------------------- outline (department notice, 27 Nov 2026)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Outline", { placeholder: "title" });
Object.entries(SECTION_NO).forEach(([name, no], i) => {
  const y = 1.55 + i * 0.85;
  s.addText(no, { isTextBox: true, x: 0.6, y, w: 1.0, h: 0.7, fontSize: 30, color: HEX.blue, fontFace: "Century Schoolbook", margin: 0, valign: "middle", objectName: "outline no " + no });
  s.addText(name, { isTextBox: true, x: 1.7, y, w: 10.5, h: 0.7, fontSize: 22, color: HEX.ink, fontFace: "Century Schoolbook", margin: 0, valign: "middle", objectName: "outline " + no });
});
s.addNotes("We follow the six parts from the department notice: the problem and objectives, the literature, the gaps, our approach, implementation and results, and conclusion with future work. After the approach there is a short live demo.");

// ---------------------------------------------------------------- 2 problem
pres.addSection({ title: "Problem Identification and Objectives" });
s = contentSlide("Problem Identification and Objectives");
s.addText("Problem: GPU time is wasted in two ways", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 2.6, "1. Machines stop or slow down (goodput)", "Every synchronous step waits for the slowest machine; a crash freezes the all-reduce. Meta saw 419 interruptions in 54 days training Llama 3. Detectors assume identical machines.", HEX.blue, "goodput");
card(s, 6.8, 1.5, 5.9, 2.6, "2. Each GPU computes slowly (MFU)", "Most operations are memory-bound and PyTorch reads and writes the whole tensor per operation. Fused kernels fix this, but writing them needs rare expertise; small LLMs mostly fail.", HEX.orange, "mfu");
stat(s, 0.6, 4.5, 3.8, "419", "interruptions in 54 days (Llama 3 training, Meta 2024)", HEX.blue, "interruptions");
stat(s, 4.75, 4.5, 3.8, "1 / 25", "fused KernelBench L2 problems our 1.7B model solved at first", HEX.orange, "l2 start");
stat(s, 8.9, 4.5, 3.8, "3%", "of L1 problems where it beat torch.compile at first", HEX.orange, "l1 start");
s.addNotes("First waste: goodput. In synchronous training every step waits for the slowest machine, and a crash freezes everyone. Meta reported 419 interruptions in 54 days while training Llama 3. Second waste: MFU. Even healthy GPUs spend most of their time moving data, because PyTorch runs one kernel per operation and each reads and writes the whole tensor. Fused kernels fix that, but writing them is expert work. When we started, our 1.7-billion-parameter model solved 1 of 25 fused problems and beat torch.compile on only 3 percent of single operations.");

s = contentSlide("Problem Identification and Objectives");
s.addText("Objectives and status", { placeholder: "title" });
const objs = [
  ["Self-healing cluster agent for a small mixed cluster", "Done: RL beats best rule by 3-12 points under heavy faults (simulation)"],
  ["A strict verifier that rejects fake kernels", "Done: 9/9 planted cheats caught"],
  ["Kernel agent on official KernelBench", "Done: L1 49% correct, 9% faster than torch.compile"],
  ["Harder fused problems (L2) without contaminating the test", "Done: 1/25 to 16/25"],
  ["Test self-improvement (RSI) and the team's ideas with trustworthy tests", "Built: full loop with prune-and-grow, layer selection, steering and a 320-kernel gate; layer-selected update +5.3 points on the gate test; official check: 32% vs 42%, not yet adopted"],
];
objs.forEach((o, i) => {
  const y = 1.45 + i * 1.08;
  s.addText("0" + (i + 1), { isTextBox: true, x: 0.6, y: y, w: 0.8, h: 0.75, fontSize: 26, color: HEX.blue, fontFace: "Century Schoolbook", valign: "middle", margin: 0, objectName: "objective " + (i + 1) + " number" });
  s.addText(o[0], { isTextBox: true, x: 1.45, y: y, w: 6.2, h: 0.75, fontSize: 17, bold: true, color: HEX.ink, valign: "middle", margin: 0, objectName: "objective " + (i + 1) + " text" });
  s.addText(o[1], { isTextBox: true, x: 7.8, y: y, w: 4.9, h: 0.75, fontSize: 15, color: HEX.muted, valign: "middle", margin: 0, objectName: "objective " + (i + 1) + " status" });
});
s.addNotes("Five objectives. One: a self-healing agent for a small mixed cluster, done in simulation with confidence intervals. Two: a strict checker that rejects fake kernels, done, it catches all nine cheat types we planted. Three: a kernel agent on official KernelBench, done, 49 percent correct and 9 percent faster than torch.compile. Four: harder fused problems without contaminating the test, done, 1 to 16 of 25. Five: self-improvement: the full loop is built and runs; its accepted update did not yet improve the official score, which tells us what to fix next.");

// ---------------------------------------------------------------- literature
s = contentSlide("Problem Identification and Objectives");
s.addText("Key terms, in plain words", { placeholder: "title" });
ecard(s, 0.6, 1.45, 3.9, 2.6, "GPU kernel", "A small program that runs on the GPU and does one job, e.g. add two tensors. PyTorch calls one kernel per operation.", "Key terms, in plain 0");
ecard(s, 4.7, 1.45, 3.9, 2.6, "Triton", "A Python-like language for writing GPU kernels. Our model writes kernels in Triton.", "Key terms, in plain 1");
ecard(s, 8.8, 1.45, 3.9, 2.6, "Goodput and MFU", "Goodput: share of time the cluster does useful training. MFU: share of a GPU's peak arithmetic actually used.", "Key terms, in plain 2");
ecard(s, 0.6, 4.25, 3.9, 2.6, "KernelBench", "Public benchmark of PyTorch problems. Level 1 = 100 single operations; Level 2 = 100 chains (e.g. conv + bias + ReLU).", "Key terms, in plain 3");
ecard(s, 4.7, 4.25, 3.9, 2.6, "torch.compile", "PyTorch's own compiler: it fuses operations automatically. Beating it is the hard bar; beating plain PyTorch (eager) is easier.", "Key terms, in plain 4");
ecard(s, 8.8, 4.25, 3.9, 2.6, "LoRA, GRPO, RSI", "LoRA: train small add-on weights only. GRPO: reinforcement learning from rewards. RSI: the model improves from its own verified work.", "Key terms, in plain 5");
s.addNotes("Before the details, six words we use all the time. A kernel is the actual GPU program behind each PyTorch operation. Triton is the language our model writes kernels in. Goodput is how much of the cluster's time is useful training; MFU is how much of one GPU's arithmetic power is used. KernelBench is the public benchmark we report on: Level 1 has 100 single operations, Level 2 has 100 chains of operations. torch.compile is PyTorch's own optimising compiler, so 'faster than torch.compile' is the hardest speed bar. LoRA, GRPO and RSI are the three training methods we use; each gets its own slide later.");

pres.addSection({ title: "Literature Review" });
s = contentSlide("Literature Review");
s.addText("Literature review", { placeholder: "title" });
const lit = [
  ["Work", "What it does", "Gap for us"],
  ["GREYHOUND (ATC'25), Minder (NSDI'25), Unicron, Sailor (SOSP'25)", "Fail-slow detection, self-healing, re-planning at scale", "Big identical clusters; compare machines with each other"],
  ["KernelBench (2025)", "250 PyTorch problems, official correctness + speed rules", "Our benchmark; one check shape, TF32 reference convolutions"],
  ["KernelBook / KernelLLM, Kevin-32B (2025)", "torch.compile training data; multi-turn RL with a 32B model", "Large models; kernels compiled for one shape"],
  ["Expert iteration, AlphaZero, STaR, ReST-EM", "Search improves the policy, train on its results", "Plateaus after 2-3 rounds"],
  ["GRPO, DPO, PIE (ICLR'24)", "RL and preference training; slow-to-fast code edits", "Need many verified examples"],
  ["LoRA, WiSE-FT, TIES, LoRAMoE / MixLoRA", "Low-rank updates, weight interpolation, trimming, routed experts", "Forgetting controls; not tested for kernels"],
  ["ActAdd, RepE, ITI, ReFT, LoFiT, BiPO; SAE code-correctness (2025)", "Steer or edit hidden states", "Detection of bad code works; steering fixes 4%, breaks 14.7%"],
];
s.addTable(lit.map((r, i) => r.map(c => ({ text: c, options: { bold: i === 0, color: i === 0 ? HEX.blue : HEX.ink, border: [{ type: "none" }, { type: "none" }, { pt: 0.5, color: "D6D6D2" }, { type: "none" }] } }))),
  { x: 0.6, y: 1.55, w: 12.1, colW: [3.9, 4.4, 3.8], fontSize: 12, fontFace: "Arial", valign: "middle", rowH: 0.6, objectName: "literature table" });
s.addNotes("Two areas meet in this project. Fault-tolerant training systems such as GREYHOUND, Minder, Unicron and Sailor work at large scale on identical machines and compare machines with each other, which breaks on small mixed clusters. On kernels, KernelBench defines the official rules; KernelLLM and Kevin use much larger models. Self-improvement methods like expert iteration and STaR plateau after a few rounds, and LoRA, interpolation and expert mixtures are known ways to limit forgetting. Steering methods change a model's hidden states; a 2025 study found they detect bad code well but fix only 4 percent of bugs while breaking 14.7 percent.");

// ---------------------------------------------------------------- gaps
pres.addSection({ title: "Research Gaps" });
s = contentSlide("Research Gaps");
s.addText("Research gaps", { placeholder: "title" });
const gaps = [
  ["Mixed hardware", "Detectors compare machines; no wait-vs-act decision for small mixed clusters", HEX.blue],
  ["Small kernel models", "How far can a 1.7B model + search + verification go under official rules?", HEX.blue],
  ["Strategy, not syntax", "Small models pick the wrong strategy; how to teach it without contaminating the test?", HEX.orange],
  ["Improve without damage", "Self-training plateaus; narrow training causes forgetting; which part of an update to keep?", HEX.orange],
  ["Representation control", "Can internal directions turn failed or slow kernels into correct or fast ones?", HEX.green],
  ["Trustworthy evaluation", "Fake kernels pass one-shape checks; contamination must be accounted for", HEX.green],
];
gaps.forEach((g, i) => card(s, 0.6 + (i % 3) * 4.07, 1.5 + Math.floor(i / 3) * 2.75, 3.85, 2.5, g[0], g[1], g[2], "gap " + (i + 1)));
s.addNotes("Six gaps follow from that. No wait-or-act decision exists for small mixed clusters. Nobody has shown how far a small 1.7B model can go under official rules with search and verification. Small models pick the wrong strategy for fused problems, and teaching it without contaminating the test is open. Self-training plateaus and causes forgetting. It is unknown whether internal directions can turn failed kernels into correct ones. And evaluation must be trustworthy: fake kernels pass one-shape checks.");

// ---------------------------------------------------------------- methodology
pres.addSection({ title: "Methodology / Proposed Approach" });
// ---------------------------------------------------------------- the system at a glance (nested view)
s = contentSlide("Methodology / Proposed Approach");
s.addText("The system at a glance", { placeholder: "title" });
s.addImage({ path: path.join(__dirname, "deck_charts", "overview.png"), x: 0.85, y: 1.38, w: 11.6, h: 5.57, objectName: "overview" });
s.addNotes("This picture shows how the parts nest, from the outside in. Many GPUs train one model; one slow or crashed GPU makes all the others wait. Our system watches that training job. Its cluster agent keeps every GPU useful. When a GPU is slow, one of its options is to call the kernel agent, which makes that GPU compute faster. And at the centre, the kernel agent improves itself from its own verified kernels.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("System architecture: two agents", { placeholder: "title" });
s.addImage({ path: path.join(__dirname, "deck_charts", "arch_agents.png"), x: 0.85, y: 1.38, w: 11.6, h: 5.57, objectName: "architecture agents" });
s.addNotes("Now the real architecture. Top row, goodput mode, every training step: the cluster, a detector that compares each machine with its own normal speed, the RL agent, and its actions, which are applied to the running job. When the agent chooses compensate, the bottom row runs: the profiler finds the slowest operation, the task builder turns it into a PyTorch reference, the kernel generator writes candidates, the strict checker and the benchmark keep the fastest correct one, and it is hot-swapped into the running training. The measured speed-up goes back to the cluster.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("System architecture: self-improvement", { placeholder: "title" });
s.addImage({ path: path.join(__dirname, "deck_charts", "arch_rsi.png"), x: 0.85, y: 1.38, w: 11.6, h: 5.57, objectName: "architecture rsi" });
s.addNotes("Between rounds, the kernel generator learns from its own work. Every verified kernel from every run is collected; the fastest correct one per task becomes training data; we build several candidate updates; each candidate is tested on 320 kernels against the current model, and only a winner is accepted, otherwise we roll back. Accepted weights become the next generator.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("One system, two agents", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 4.7, "Goodput mode: cluster agent", "Every training step: per-machine speed vs its own normal, heartbeat age, batch share, network speed (33 inputs).\n\nMaskable-PPO chooses 1 of 11 actions: wait, rebalance, compensate, evict or readmit a machine. 0.17 ms per decision.\n\nWork split by speed; gradients weighted by share, so the result equals one big machine.", HEX.blue, "cluster agent");
card(s, 6.8, 1.5, 5.9, 4.7, "MFU mode: kernel agent", "A 1.7B model (Qwen3-1.7B, further trained by us) writes Triton GPU kernels.\n\nA strict checker verifies every kernel; the fastest correct one is kept.\n\nThe model tries to improve itself from its own verified kernels (RSI).\n\nVerified kernels are meant to replace the simulator's assumed 1.25x 'compensate' speed-up.", HEX.orange, "kernel agent");
s.addNotes("In short: the cluster agent reads 33 numbers per step and picks one of 11 actions in 0.17 milliseconds; work is split by speed and gradients weighted by share, so the result equals one big machine. The kernel agent is Qwen3-1.7B, further trained by us, writing Triton kernels that a strict checker verifies. Verified kernels replace the simulator's assumed 1.25 times speed-up for the compensate action.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Cluster agent: how it decides, with an example", { placeholder: "title" });
ecard(s, 0.6, 1.45, 5.9, 2.5, "What it sees every training step (33 numbers)", "For each machine: its step time compared with its OWN normal speed, time since its last heartbeat, its share of the batch, and network speed. Comparing a machine with itself works on mixed hardware, where a fast and a slow GPU are both 'normal'.", "Cluster agent: how i0");
ecard(s, 6.8, 1.45, 5.9, 2.5, "What it can do (11 actions)", "Wait (most slowdowns pass) · rebalance the batch so slow machines get less work · compensate a machine with a faster kernel · evict a broken machine · readmit it when healthy. Impossible actions are masked out.", "Cluster agent: how i1");
ecard(s, 0.6, 4.15, 5.9, 2.6, "Example", "GPU C suddenly takes 1.6x its normal step time. Evicting at once loses a third of the cluster; waiting too long wastes everyone's time. The agent learned when each pays off: short slowdown -> wait; long one -> rebalance; crash -> evict, later readmit.", "Cluster agent: how i2");
ecard(s, 6.8, 4.15, 5.9, 2.6, "How it learned", "Maskable-PPO reinforcement learning in a simulator calibrated on real measurements, rewarded for goodput. Tested on 30 unseen fault scenarios x 3 training seeds against fixed rules and an Oracle that knows the future.", "Cluster agent: how i3");
s.addNotes("This is the first half of the project, from the mid-semester. Every training step the agent reads 33 numbers: for each machine, how slow it is compared with its own normal speed, how long since its last heartbeat, its share of the batch, and the network speed. Comparing each machine with its own normal is what makes it work on mixed hardware. It then chooses one of 11 actions: wait, rebalance, compensate, evict or readmit a machine. Example: GPU C becomes 1.6 times slower. If the slowdown is short, waiting is best; if it lasts, moving work away is best; if the machine crashes, evict it and readmit it later. The agent learned this trade-off with reinforcement learning in a simulator calibrated on real measurements.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Why kernels matter: a worked example", { placeholder: "title" });
ecard(s, 0.6, 1.45, 5.9, 2.7, "What PyTorch does for y = gelu(x + b)", "Two separate kernels. Kernel 1 reads x and b, writes x + b to memory. Kernel 2 reads that back, writes gelu. For a 4096 x 4096 tensor that is four trips of 64 MB through GPU memory.", "Why kernels matter: 0");
ecard(s, 6.8, 1.45, 5.9, 2.7, "What a fused kernel does", "One kernel: read x and b once, compute x + b and gelu in fast on-chip registers, write the result once. Two trips instead of four, so about half the memory traffic.", "Why kernels matter: 1");
ecard(s, 0.6, 4.35, 12.1, 2.3, "Why this is the bottleneck", "Most operations do very little arithmetic per byte, so the GPU waits on memory, not on maths (memory-bound). Removing memory trips is how hand-written kernels such as FlashAttention get large speed-ups. Writing them needs rare expertise: our goal is a small model that writes them for us, checked automatically.", "Why kernels matter: 2");
s.addNotes("Here is why kernels matter, with the exact operation from our live demo. PyTorch computes gelu of x plus b with two kernels: the first writes x plus b to memory, the second reads it back and writes the result. That is four trips of 64 megabytes through GPU memory. A fused kernel reads once, does both steps in registers, and writes once: half the traffic. Because most operations are limited by memory, not arithmetic, this is where the speed is. Experts write such kernels by hand; we want a small language model to write them, with a strict checker making sure they are correct.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Kernel agent: write, verify, speed up", { placeholder: "title" });
const steps = ["Write: 1 greedy + 2 sampled kernels", "Verify: strict checker", "Feedback: speed vs compile + % of 3.35 TB/s", "Make it faster: 2 tries", "Keep fastest correct; official eval"];
steps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, i === 1 ? HEX.orange : HEX.blue, "step " + (i + 1)));
card(s, 0.6, 4.0, 12.1, 2.6, "Checker: why our numbers can be trusted", "Separate process · hidden inputs scaled x1, x3, x0.01 and negative · two input shapes · training and evaluation mode · counts Triton launches · flags 'lazy' kernels that leave work to PyTorch · scans for banned code · interleaved timing under a GPU lock. Catches 9/9 planted cheats; a standard one-shape check would have accepted 2.7% fake kernels.", HEX.orange, "checker");
s.addNotes("The harness in five steps: one greedy and two sampled kernels; every kernel checked; feedback with the measured speed and how much memory bandwidth it uses; two make-it-faster tries; keep the fastest correct one and score it officially. The checker is why our numbers can be trusted: separate process, hidden inputs at four scales, two shapes, training and evaluation mode, it counts Triton launches, flags kernels that secretly call PyTorch, and scans for banned code. It caught all nine planted cheats, and on our logs a standard one-shape check would have accepted 2.7 percent fake kernels.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Kernel agent: one problem, end to end", { placeholder: "title" });
ecard(s, 0.6, 1.45, 3.9, 2.6, "1. Input", "A PyTorch reference program, e.g. 'class Model: return gelu(x + bias)', with input shapes. This is the KernelBench format.", "Kernel agent: one pr0");
ecard(s, 4.7, 1.45, 3.9, 2.6, "2. Write", "The 1.7B model writes a Triton kernel and a ModelNew class that calls it: one greedy answer and two sampled ones.", "Kernel agent: one pr1");
ecard(s, 8.8, 1.45, 3.9, 2.6, "3. Check", "Each kernel runs in a separate process against the reference on hidden inputs and two shapes. Wrong, crashing or cheating kernels are rejected.", "Kernel agent: one pr2");
ecard(s, 0.6, 4.25, 3.9, 2.6, "4. Measure", "Correct kernels are timed against PyTorch and torch.compile; we also compute how much of the H100's 3.35 TB/s memory bandwidth they use.", "Kernel agent: one pr3");
ecard(s, 4.7, 4.25, 3.9, 2.6, "5. Make it faster", "The fastest correct kernel goes back to the model with its measured speed: 'this runs at 0.7x torch.compile, make it faster'. Two more tries.", "Kernel agent: one pr4");
ecard(s, 8.8, 4.25, 3.9, 2.6, "6. Keep the best", "The fastest correct kernel is kept and scored with KernelBench's own official evaluation script.", "Kernel agent: one pr5");
s.addNotes("Let me walk through one problem. The input is a small PyTorch program, exactly as KernelBench gives it. The model writes three Triton kernels. Each one goes to our checker, which runs it in a separate process on hidden inputs and two shapes; anything wrong, crashing or cheating is rejected. Correct kernels are timed against PyTorch and torch.compile. The best one goes back to the model with its measured speed and the request to make it faster, two more times. The fastest correct kernel is kept, and the official KernelBench script scores it. That loop took the model from 42 to 49 percent correct on Level 1.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Teach the strategy by example (compiler idea)", { placeholder: "title" });
const tsteps = ["Read torch.compile: keeps conv on cuDNN, fuses the rest", "Generate 240 new L2-style problems (no KernelBench overlap)", "Write clean fused solutions automatically", "Keep only checker-verified (234 + 173)", "Train in the model's own reply format"];
tsteps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, HEX.orange, "teach step " + (i + 1)));
bullets(s, [
  "Why: a prompt rule ('keep the conv in PyTorch') was ignored in 70 of 75 tries; examples change a small model's habits, instructions do not",
  "Decontamination: any generated problem whose operation sequence matches a KernelBench L2 or L3 problem is dropped",
  "Forgetting controls: LoRA instead of full training, replay of the model's own old kernels, weight interpolation",
], { x: 0.6, y: 4.2, w: 12.1, h: 2.4 });
s.addNotes("This was the team's idea: learn from what the compiler does. We read torch.compile's output and found its strategy: keep the convolution on cuDNN and fuse everything after it. Its raw code is unusable as training data, so we generated 240 new Level-2-style problems, wrote clean fused solutions automatically, kept only the ones our checker verified, and trained the model on them in its own reply format. Why examples: a prompt rule saying 'keep the conv in PyTorch' was ignored in 70 of 75 tries. Any generated problem that matches a KernelBench Level 2 or 3 problem was removed, so the test stays clean.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("How we trained the model", { placeholder: "title" });
ecard(s, 0.6, 1.45, 3.9, 5.2, "GRPO (reinforcement learning)", "For each training task the model writes several kernels. Each gets a reward: 0 if wrong, 1 if correct, more if faster than torch.compile. The model is pushed towards answers that beat the group average.\n\nResult: official Level 1 went from 38% to 42%.", "How we trained the m0");
ecard(s, 4.7, 1.45, 3.9, 5.2, "Teaching by example (SFT)", "We show the model complete, verified solutions in its own reply format. For Level 2 these follow torch.compile's strategy: keep the heavy conv/matmul in PyTorch, fuse the rest into one Triton kernel.\n\nResult: Level 2 went from 1 to 16 of 25.", "How we trained the m1");
ecard(s, 8.8, 1.45, 3.9, 5.2, "LoRA + replay (keep old skills)", "Full training on the new examples made the model forget Level 1 (42% -> 8%). LoRA trains only small add-on matrices; replay mixes in the model's own old correct answers.\n\nResult: Level 1 kept at 40-41%.", "How we trained the m2");
s.addNotes("Three training methods. GRPO is reinforcement learning: the model writes several kernels per task, the correct and fast ones are rewarded, and the model shifts towards them; it took Level 1 from 38 to 42 percent. Teaching by example shows the model verified solutions; for Level 2 they follow the compiler's strategy, and that took Level 2 from 1 to 16 of 25. But training on narrow new data made the model forget Level 1, down to 8 percent. LoRA, which trains only small add-on weights, plus replay of the model's own old answers, kept Level 1 at 40 to 41 percent. Combining both skills in one model is the open problem we are working on.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Self-improvement (RSI) loop with a trustworthy gate", { placeholder: "title" });
const rsteps = ["Search training tasks (own kernels)", "Learn from fastest correct (LoRA)", "Build candidates", "Gate: 320 kernels, task-by-task test", "Accept or roll back; official L1"];
rsteps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, HEX.green, "rsi step " + (i + 1)));
card(s, 0.6, 3.95, 3.9, 2.7, "Prune and grow", "Remove each of 56 update parts alone; keep only parts whose removal measurably hurts; give more LoRA rank where the update helps.", HEX.green, "prune");
card(s, 4.7, 3.95, 3.9, 2.7, "Layers via probes", "A probe finds the layers whose hidden states best separate correct from failed kernels; update only those blocks.", HEX.green, "layers");
card(s, 8.8, 3.95, 3.9, 2.7, "Steering and experts", "Diagnose, then push crash→correct, wrong→correct, slow→fast. Mixture of LoRA experts with a router that reads the model's state.", HEX.green, "steering");
s.addNotes("The self-improvement loop, AlphaZero-style: search on training tasks, learn from the fastest correct kernels, build candidate updates, gate them, accept or roll back, then check officially. The candidates carry the team's ideas: prune-and-grow removes each of the 56 update parts on its own and keeps only those that measurably help, and gives more capacity where the update helps; layer selection uses a probe to find the layers where the model internally separates correct from failed kernels; and steering and a mixture of experts work on the model's hidden states.");

// ---------------------------------------------------------------- results
s = contentSlide("Methodology / Proposed Approach");
s.addText("One self-improvement round, with real numbers", { placeholder: "title" });
bullets(s, ["Search: 144 training tasks, 720 kernels written; 339 correct; 72 tasks with at least one correct kernel", "Learn: the fastest correct kernel of each of the 72 tasks becomes a training example (LoRA)", "Candidates: full update · pruned (31 of 56 parts kept) · grown · only layers 6-11 (where the model 'knows' correctness)", "Gate: each candidate writes 320 kernels on 80 decision tasks; compared kernel by kernel with the current model", "Result: layer-selected 50.3% vs 45.0% on the gate (p = 0.02), accepted", "Official check: 32% vs 42% on KernelBench L1, so the gate's generated tasks must be closer to the benchmark (next step)"], { x: 0.6, y: 1.5, w: 12.1, h: 5.2, fontSize: 18, paraSpaceAfter: 14 });
s.addNotes("This is one real round, with its numbers. The model searched 144 training tasks and wrote 720 kernels; 339 were correct, and 72 tasks had at least one correct kernel. The fastest correct kernel of each of those 72 tasks became the training data. From it we built four candidate updates: the full update, a pruned one keeping only the parts that measurably help, a grown one with more capacity where it helps, and one restricted to layers 6 to 11, where the model's internal correctness signal is strongest. Each candidate was tested on 320 kernels against the current model. The layer-selected one scored 50.3 against 45.0 percent and was accepted. On the official benchmark it scored 32 against 42 percent, so the gate's tasks did not represent the benchmark well enough; that is the next thing to fix.");

pres.addSection({ title: "Implementation and Results" });
s = contentSlide("Implementation and Results");
s.addText("Setup: official rules, dedicated GPU for speed", { placeholder: "title" });
bullets(s, [
  "Benchmark: official KernelBench (commit 423217d), its own prompt, extraction and eval_from_generations",
  "fp32, tolerance 1e-4, 5 correctness + 100 timing trials; eager and torch.compile timed on the same GPU",
  "Speed: rented NVIDIA H100 SXM (dedicated, about $65). Correctness also on the department's shared H100 NVL",
  "Reported for all 100 L1 problems and the 80 never used to choose models",
  "Every experiment's primary metric written down before the run; effects claimed only if significant or official",
  "Software: PyTorch 2.14.1, Triton 3.8.0, Transformers 5.25.0; models backed up with a model card",
], { x: 0.6, y: 1.5, w: 12.1, h: 5.2, fontSize: 18 });
s.addNotes("All kernel results use the official KernelBench code at a fixed commit, its own prompt, extraction and evaluation, fp32 with tolerance one ten-thousandth, 5 correctness and 100 timing runs. Speed comes from a rented, dedicated H100; the department H100 is shared, so we use it for correctness only. We report all 100 Level 1 problems and the 80 never used to choose models.");

s = contentSlide("Implementation and Results");
s.addText("How to read the results", { placeholder: "title" });
ecard(s, 0.6, 1.45, 5.9, 2.5, "Correct (fast_0)", "Share of problems where the kernel gives the same output as PyTorch on 5 random inputs, within 1e-4. This is KernelBench's official correctness.", "How to read the resu0");
ecard(s, 6.8, 1.45, 5.9, 2.5, "Faster (fast_1)", "Share of problems where the kernel is correct AND faster than the baseline (PyTorch eager, or torch.compile), timed over 100 runs on the same GPU.", "How to read the resu1");
ecard(s, 0.6, 4.15, 5.9, 2.5, "Held-out problems", "We never train on KernelBench. 80 of the 100 Level 1 problems were also never used to pick models, so results on them cannot be tuned to the test.", "How to read the resu2");
ecard(s, 6.8, 4.15, 5.9, 2.5, "Significance (p-value)", "When we compare two models, we pair them kernel by kernel or task by task. p < 0.05 means the difference is very unlikely to be luck.", "How to read the resu3");
s.addNotes("How to read the numbers that follow. Correct means the kernel matches PyTorch on five random inputs within one ten-thousandth; that is KernelBench's official definition. Faster means correct and quicker than the baseline over one hundred timed runs. We never train on KernelBench, and 80 of the Level 1 problems were never even used to choose between models. When we compare two models we pair them problem by problem, and we only call something an effect when the p-value is below 0.05.");

s = contentSlide("Implementation and Results");
s.addText("Cluster agent: better under heavy faults", { placeholder: "title" });
addChartImage(s, "cluster.png", 0.6, 1.4, 7.6, 5.2);
card(s, 8.6, 1.5, 4.1, 5.0, "What it shows", "Matches the best rule under mild faults and wins under heavy faults: +3.3 (hard) and +12.2 (chaos) points of goodput, 95% CIs above zero.\n\n0.17 ms per decision: fast enough for every training step.\n\nNext: real NVIDIA multi-GPU validation (Kaggle 2x T4 run prepared).", HEX.blue, "cluster notes");
s.addNotes("The cluster agent, tested on 30 unseen fault scenarios at each difficulty with 3 training seeds. Under mild faults it matches the best fixed rule; under heavy faults it wins by 3.3 and 12.2 points of goodput, with 95 percent confidence intervals above zero. It decides in 0.17 milliseconds, fast enough for every step. Next is validation on real NVIDIA GPUs; a two-GPU Kaggle run is prepared.");

s = contentSlide("Implementation and Results");
s.addText("Official KernelBench Level 1", { placeholder: "title" });
addChartImage(s, "l1.png", 0.6, 1.4, 8.0, 5.3);
stat(s, 9.0, 1.6, 3.7, "49%", "correct kernels with the agent (model alone: 42%)", HEX.blue, "l1 correct");
stat(s, 9.0, 3.6, 3.7, "9%", "faster than torch.compile (model alone: 3%)", HEX.orange, "l1 fast");
s.addText("Fastest kernels read by hand and genuine: depthwise conv 1.74x compile, fused GELU 9.0x eager", { isTextBox: true, x: 9.0, y: 5.6, w: 3.7, h: 1.0, fontSize: 13, color: HEX.muted, margin: 0, objectName: "l1 note" });
s.addNotes("Official Level 1. The model we started from: 38 percent correct, 3 percent faster than torch.compile. After our GRPO training: 42 percent. With the agent, which samples, verifies and refines: 49 percent correct and 9 percent faster than torch.compile. We read the fastest kernels by hand to make sure they are genuine: a depthwise convolution at 1.74 times torch.compile, and a fused GELU at 9 times plain PyTorch.");

s = contentSlide("Implementation and Results");
s.addText("Level 2: teaching by example, 1 → 16 of 25", { placeholder: "title" });
addChartImage(s, "l2.png", 0.6, 1.4, 8.0, 5.3);
stat(s, 9.0, 1.6, 3.7, "1 → 16", "of 25 correct after 117 verified examples; 11/25 faster than eager", HEX.orange, "l2 gain");
card(s, 9.0, 3.65, 3.7, 3.0, "Keeping both skills", "LoRA + replay keeps the Level 1 skill (40-41%) while adding fusion. A mixture of LoRA experts that combines the 16/25 fusion skill with Level 1 is queued on the GPU.", HEX.orange, "forgetting");
s.addNotes("Level 2 is harder: a heavy operation followed by several cheap ones. Before: 1 of 25 correct. After training on 117 verified fused solutions: 16 of 25 correct and 11 of 25 faster than PyTorch, including 11 of the 18 problems never seen in any training. That full training made the model forget Level 1; LoRA with replay keeps Level 1 at 40 to 41 percent, and a mixture of experts to keep both skills is queued.");

s = contentSlide("Implementation and Results");
s.addText("Self-improvement: the loop runs end to end", { placeholder: "title" });
addChartImage(s, "rsi.png", 0.6, 1.4, 7.6, 5.3);
card(s, 8.6, 1.5, 4.1, 5.1, "What the loop does", "Every candidate update is tested on 320 kernels, task by task, before it is kept.\n\nRound with 72 training kernels: the layer-selected update reached 50.3% vs 45.0% on the gate test (34 kernels gained, 17 lost; paired test p = 0.02) and was accepted.\n\nOfficial KernelBench L1 then gave 32% vs 42%: the gate tasks (generated single-op variants) do not yet match the benchmark. Next: build the gate from benchmark-like held-out tasks.\n\nThe gate also rejects bad updates automatically: a weaker teacher model was caught (p = 0.0045).", HEX.green, "rsi notes");
s.addNotes("Results of the larger self-improvement round. On the 320-kernel gate, the update restricted to layers 6 to 11 scored 50.3 against 45.0 percent: 34 kernels gained, 17 lost, p equals 0.02, so it was accepted. On official KernelBench Level 1 it scored 32 against 42 percent. The gate's tasks are generated variants of single operations, not benchmark problems, so the gain did not transfer. The loop itself works end to end and safely rolls back; the fix is a gate built from benchmark-like held-out tasks. Earlier, the same gate correctly caught a weaker teacher model.");

s = contentSlide("Implementation and Results");
s.addText("Layers 6-11 know a kernel will be correct", { placeholder: "title" });
const acc = [57.3, 56.7, 59.2, 58.0, 57.3, 65.0, 65.6, 65.0, 65.6, 61.8, 64.3, 53.5, 55.4, 57.3, 61.1, 63.7, 60.5, 60.5, 58.6, 57.3, 57.3, 57.3, 56.1, 56.7, 59.9, 60.5, 58.0, 61.8];
const layers = acc.map((_, i) => String(i + 1));
addChartImage(s, "layers.png", 0.6, 1.4, 7.6, 5.3);
card(s, 8.6, 1.5, 4.1, 5.1, "Steering (team idea)", "The model carries a readable signal of correctness, strongest at layers 6-11 (65-66% vs 43% baseline).\n\nSteering at layer 8: correctness unchanged; paired speed test on 32-33 tasks: 1.03x (plain) and 1.09x (conditional) faster on average, not yet significant (p = 0.42-0.48).\n\nNext: learned edits (ReFT, LoFiT) at these layers.", HEX.blue, "steering notes");
s.addNotes("We trained a small probe on each of the model's 28 layers to predict, from the hidden state, whether a kernel will be correct, crash, or be wrong. Accuracy peaks at layers 6 to 11, 65 to 66 percent against a 43 percent baseline: the model carries an internal signal of correctness there. Steering, adding a direction to the hidden state at layer 8, did not change correctness, matching the literature; the paired speed test gave 1.03 and 1.09 times faster on average, not yet significant. Learned edits at these layers, ReFT and LoFiT, are the next step.");

s = contentSlide("Implementation and Results");
s.addText("Key results", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 5.1, "Kernel agent (official KernelBench)", "• L1: 49% correct, 9% faster than torch.compile (from 38% / 3%)\n• L2: 1 → 16 of 25 fused problems by teaching the strategy by example\n• LoRA + replay keeps old skills while learning new ones\n• Hand-checked fastest kernels: depthwise conv 1.74x compile, fused GELU 9.0x eager", HEX.green, "kernel results");
card(s, 6.8, 1.5, 5.9, 5.1, "Cluster agent and trust", "• +3.3 / +12.2 points of goodput under heavy faults, 0.17 ms per decision\n• Strict checker: 9/9 planted cheats caught; finds 2.7% fake kernels a one-shape check accepts\n• Self-improvement loop runs end to end; the official check showed the gate must match the benchmark\n• Correctness signal located in layers 6-11", HEX.green, "system results");
s.addNotes("To summarise the results. Kernel agent: 49 percent correct and 9 percent faster than torch.compile on official Level 1, up from 38 and 3; Level 2 from 1 to 16 of 25; LoRA with replay keeps old skills; hand-checked fastest kernels are genuine. Cluster agent: plus 3.3 and 12.2 points of goodput under heavy faults. Trust: the checker caught all nine planted cheats. The self-improvement loop runs end to end, and its official check told us exactly what to fix.");

// ---------------------------------------------------------------- conclusion
s = contentSlide("Implementation and Results");
s.addText("Live demo: what you will see", { placeholder: "title" });
ecard(s, 0.6, 1.45, 5.9, 5.2, "Goodput mode (on the laptop)", "Three real training processes train one small GPT together and average their gradients every step.\n\nWe slow one down or kill it (a real process kill). The page shows each machine's speed against its own normal, the RL agent's decision and why, and training continuing.\n\nThe machines' different speeds are emulated on one laptop; the training, crashes and agent are real.", "Live demo: what you 0");
ecard(s, 6.8, 1.45, 5.9, 5.2, "MFU mode (recorded H100 run, 7 Dec)", "A 118M-parameter GPT trains on the H100. The profiler shows where time goes (matrix multiplies 85%).\n\nThe bias + GELU operation becomes a task; our model writes 6 kernels and all 6 pass the checker.\n\nThe fastest is swapped into the running training; outputs match PyTorch to 5e-7. Replayed from the recording, step by step.", "Live demo: what you 1");
s.addNotes("The demo has two parts. In goodput mode three real training processes train a small GPT together. We slow one down or kill it, and you see the agent notice it, decide, and keep training going. On one laptop the different machine speeds are emulated, but the training, the crashes and the agent are real. In MFU mode we replay a real run from the H100 last night: a 118-million-parameter GPT is profiled, the bias plus GELU operation becomes a task, our model writes six kernels, all six pass the checker, and the fastest is swapped into the running training with outputs matching PyTorch. A clean speed measurement of that swap is the next step.");

pres.addSection({ title: "Conclusion and Future Work" });
s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Conclusion and Future Work" });
s.addText("Conclusion", { placeholder: "title" });
s.addText("A 1.7B model with verification writes correct kernels for 49% of KernelBench L1 and beats torch.compile on 9%. Teaching strategy by verified examples took L2 from 1/25 to 16/25. Examples change a small model's behaviour; instructions do not. The self-improvement loop runs end to end and its layer-selected update gained 5.3 points on its gate test; the official benchmark showed that gain does not yet transfer, which sets the next step. Steering shows first signs of speed gains.", { placeholder: "body" });
s.addNotes("In one sentence: a small 1.7B model, with verification, writes correct GPU kernels for half of KernelBench Level 1 and beats torch.compile on 9 percent, and teaching it by verified examples took fused problems from 1 to 16 of 25. Examples change a small model's behaviour where instructions do not.");

s = contentSlide("Conclusion and Future Work");
s.addText("Future work", { placeholder: "title" });
card(s, 0.6, 1.5, 3.9, 2.4, "Running and queued", "Self-improvement gate built from benchmark-like tasks · paired speed test of steering · learned bad→correct edits (LoRA vs BiPO) · mixture of LoRA experts · prepared for Kaggle 2x T4: 8 distributed-training strategies, voice fine-tune, GPU attack", HEX.blue, "running");
card(s, 4.7, 1.5, 3.9, 2.4, "One model, both skills", "Expert mixture with a learned router, or data that teaches when to use each strategy", HEX.blue, "both skills");
card(s, 8.8, 1.5, 3.9, 2.4, "Beat torch.compile", "Train on 173 full-fusion solutions (already 0.98x compile), speed preference training with more pairs, tile-size tuning", HEX.orange, "beat compile");
card(s, 0.6, 4.2, 6.0, 2.4, "Live demo (first GPU run, 7 Dec)", "End to end on the H100: profile a 118M GPT, bias+GELU becomes a task, 6/6 kernel tries verified, the fastest swapped into training (max error 5e-7). Next: a clean speed measurement to replace the assumed 1.25x", HEX.green, "demo");
card(s, 6.8, 4.2, 5.9, 2.4, "Learned representation edits", "ReFT and LoFiT at the layers and heads found by the layer scan; real multi-GPU validation of the cluster agent", HEX.green, "repr");
s.addNotes("Next steps. Build the self-improvement gate from benchmark-like tasks; finish the paired tests that are queued, the learned bad-to-correct edits and the mixture of experts; one model with both skills; beating torch.compile with the 173 full-fusion solutions and tile tuning; a clean speed measurement for the live pipeline so the measured speed-up replaces the assumed 1.25; learned representation edits; and real multi-GPU runs, prepared on Kaggle.");

s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Conclusion and Future Work" });
s.addText("Thank you", { placeholder: "title" });
s.addNotes("Thank you. We are happy to take questions.");
s.addText("Questions?  ·  Code, results and models: project Git repository and model card", { placeholder: "body" });

(async () => {
  const out = path.join(__dirname, "Autonomous_GPU_Cluster_Optimization_End_Sem_CO-45.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();

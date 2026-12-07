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
s.addNotes("The system has two agents: one keeps a mixed GPU cluster busy (goodput), the other makes each GPU compute faster by writing verified kernels (MFU). Everything in this talk uses official benchmarks; negative results are included.");

// ---------------------------------------------------------------- outline (department notice, 27 Nov 2026)
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("Outline", { placeholder: "title" });
Object.entries(SECTION_NO).forEach(([name, no], i) => {
  const y = 1.55 + i * 0.85;
  s.addText(no, { isTextBox: true, x: 0.6, y, w: 1.0, h: 0.7, fontSize: 30, color: HEX.blue, fontFace: "Century Schoolbook", margin: 0, valign: "middle", objectName: "outline no " + no });
  s.addText(name, { isTextBox: true, x: 1.7, y, w: 10.5, h: 0.7, fontSize: 22, color: HEX.ink, fontFace: "Century Schoolbook", margin: 0, valign: "middle", objectName: "outline " + no });
});
s.addNotes("The talk follows the six parts required by the department notice.");

// ---------------------------------------------------------------- 2 problem
pres.addSection({ title: "Problem Identification and Objectives" });
s = contentSlide("Problem Identification and Objectives");
s.addText("Problem: GPU time is wasted in two ways", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 2.6, "1. Machines stop or slow down (goodput)", "Every synchronous step waits for the slowest machine; a crash freezes the all-reduce. Meta saw 419 interruptions in 54 days training Llama 3. Detectors assume identical machines.", HEX.blue, "goodput");
card(s, 6.8, 1.5, 5.9, 2.6, "2. Each GPU computes slowly (MFU)", "Most operations are memory-bound and PyTorch reads and writes the whole tensor per operation. Fused kernels fix this, but writing them needs rare expertise; small LLMs mostly fail.", HEX.orange, "mfu");
stat(s, 0.6, 4.5, 3.8, "419", "interruptions in 54 days (Llama 3 training, Meta 2024)", HEX.blue, "interruptions");
stat(s, 4.75, 4.5, 3.8, "1 / 25", "fused KernelBench L2 problems our 1.7B model solved at first", HEX.orange, "l2 start");
stat(s, 8.9, 4.5, 3.8, "3%", "of L1 problems where it beat torch.compile at first", HEX.orange, "l1 start");
s.addNotes("Two kinds of waste. Goodput: machines crash or slow down. MFU: even healthy GPUs waste time on memory traffic. Our starting kernel model solved 1 of 25 fused problems and beat torch.compile on 3% of single-op problems.");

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
s.addNotes("Five objectives. The first four are done with official or confidence-interval results. The fifth, the research question, is done for the first round of experiments and more runs are in progress.");

// ---------------------------------------------------------------- literature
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
s.addNotes("Two literatures meet here: fault-tolerant training, and LLM-written kernels with self-improvement and representation methods. The last row matters: a 2025 paper found sparse-autoencoder steering of code fixes 4% of bugs and breaks 14.7%, consistent with our steering result.");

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
s.addNotes("Six gaps. The kernel side is the focus of the second half: small models, teaching strategy, self-improvement without forgetting, representation-level control, and evaluation you can trust. Novelty claims are to our knowledge.");

// ---------------------------------------------------------------- methodology
pres.addSection({ title: "Methodology / Proposed Approach" });
// ---------------------------------------------------------------- the system at a glance (nested view)
s = contentSlide("Methodology / Proposed Approach");
s.addText("The system at a glance", { placeholder: "title" });
s.addImage({ path: path.join(__dirname, "deck_charts", "overview.png"), x: 0.85, y: 1.38, w: 11.6, h: 5.57, objectName: "overview" });
s.addNotes("From the outside in: many GPUs train one model; our system watches that job; its cluster agent keeps every GPU useful; when a GPU is slow it can call the kernel agent to make the GPU compute faster; and the kernel agent improves itself from its own verified kernels.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("System architecture: two agents", { placeholder: "title" });
s.addImage({ path: path.join(__dirname, "deck_charts", "arch_agents.png"), x: 0.85, y: 1.38, w: 11.6, h: 5.57, objectName: "architecture agents" });
s.addNotes("Goodput mode runs every training step: a detector compares each node with its own normal and the RL agent picks an action. When it chooses compensate, MFU mode profiles the job, turns the slow operation into a task, the kernel model writes candidates, the strict checker and benchmark keep the fastest correct one, and it is hot-swapped into training; the measured speed-up goes back to the cluster agent.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("System architecture: self-improvement", { placeholder: "title" });
s.addImage({ path: path.join(__dirname, "deck_charts", "arch_rsi.png"), x: 0.85, y: 1.38, w: 11.6, h: 5.57, objectName: "architecture rsi" });
s.addNotes("Between rounds the kernel generator learns from its own verified kernels. Each candidate update is tested on 320 kernels; only real gains are accepted, otherwise the update is rolled back.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("One system, two agents", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 4.7, "Goodput mode: cluster agent", "Every training step: per-machine speed vs its own normal, heartbeat age, batch share, network speed (33 inputs).\n\nMaskable-PPO chooses 1 of 11 actions: wait, rebalance, compensate, evict or readmit a machine. 0.17 ms per decision.\n\nWork split by speed; gradients weighted by share, so the result equals one big machine.", HEX.blue, "cluster agent");
card(s, 6.8, 1.5, 5.9, 4.7, "MFU mode: kernel agent", "A 1.7B model (Qwen3-1.7B, further trained by us) writes Triton GPU kernels.\n\nA strict checker verifies every kernel; the fastest correct one is kept.\n\nThe model tries to improve itself from its own verified kernels (RSI).\n\nVerified kernels are meant to replace the simulator's assumed 1.25x 'compensate' speed-up.", HEX.orange, "kernel agent");
s.addNotes("The cluster agent was the mid-semester work. The kernel agent is the main work since then; the two connect through the compensate action.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Kernel agent: write, verify, speed up", { placeholder: "title" });
const steps = ["Write: 1 greedy + 2 sampled kernels", "Verify: strict checker", "Feedback: speed vs compile + % of 3.35 TB/s", "Make it faster: 2 tries", "Keep fastest correct; official eval"];
steps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, i === 1 ? HEX.orange : HEX.blue, "step " + (i + 1)));
card(s, 0.6, 4.0, 12.1, 2.6, "Checker: why our numbers can be trusted", "Separate process · hidden inputs scaled x1, x3, x0.01 and negative · two input shapes · training and evaluation mode · counts Triton launches · flags 'lazy' kernels that leave work to PyTorch · scans for banned code · interleaved timing under a GPU lock. Catches 9/9 planted cheats; a standard one-shape check would have accepted 2.7% fake kernels.", HEX.orange, "checker");
s.addNotes("The harness is simple and established: sample, verify, feed back measured speed and bandwidth, try to make it faster. The checker is what makes the numbers trustworthy.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Teach the strategy by example (compiler idea)", { placeholder: "title" });
const tsteps = ["Read torch.compile: keeps conv on cuDNN, fuses the rest", "Generate 240 new L2-style problems (no KernelBench overlap)", "Write clean fused solutions automatically", "Keep only checker-verified (234 + 173)", "Train in the model's own reply format"];
tsteps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, HEX.orange, "teach step " + (i + 1)));
bullets(s, [
  "Why: a prompt rule ('keep the conv in PyTorch') was ignored in 70 of 75 tries; examples change a small model's habits, instructions do not",
  "Decontamination: any generated problem whose operation sequence matches a KernelBench L2 or L3 problem is dropped",
  "Forgetting controls: LoRA instead of full training, replay of the model's own old kernels, weight interpolation",
], { x: 0.6, y: 4.2, w: 12.1, h: 2.4 });
s.addNotes("This came from the team's idea to learn from optimised compiler code. Its raw output is unusable as training data, so we copied the strategy into clean, verified examples.");

s = contentSlide("Methodology / Proposed Approach");
s.addText("Self-improvement (RSI) loop with a trustworthy gate", { placeholder: "title" });
const rsteps = ["Search training tasks (own kernels)", "Learn from fastest correct (LoRA)", "Build candidates", "Gate: 320 kernels, task-by-task test", "Accept or roll back; official L1"];
rsteps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, HEX.green, "rsi step " + (i + 1)));
card(s, 0.6, 3.95, 3.9, 2.7, "Prune and grow", "Remove each of 56 update parts alone; keep only parts whose removal measurably hurts; give more LoRA rank where the update helps.", HEX.green, "prune");
card(s, 4.7, 3.95, 3.9, 2.7, "Layers via probes", "A probe finds the layers whose hidden states best separate correct from failed kernels; update only those blocks.", HEX.green, "layers");
card(s, 8.8, 3.95, 3.9, 2.7, "Steering and experts", "Diagnose, then push crash→correct, wrong→correct, slow→fast. Mixture of LoRA experts with a router that reads the model's state.", HEX.green, "steering");
s.addNotes("AlphaZero-style loop. The gate accepts a candidate only if its score does not drop and more tasks improve than worsen, on 320 kernels. Each team idea is a candidate or an arm, judged by the same rules.");

// ---------------------------------------------------------------- results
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
s.addNotes("The rules are fixed and external. Speed is only reported from a dedicated GPU, because the department GPU is shared.");

s = contentSlide("Implementation and Results");
s.addText("Cluster agent: better under heavy faults", { placeholder: "title" });
addChartImage(s, "cluster.png", 0.6, 1.4, 7.6, 5.2);
card(s, 8.6, 1.5, 4.1, 5.0, "What it shows", "Matches the best rule under mild faults and wins under heavy faults: +3.3 (hard) and +12.2 (chaos) points of goodput, 95% CIs above zero.\n\n0.17 ms per decision: fast enough for every training step.\n\nNext: real NVIDIA multi-GPU validation (Kaggle 2x T4 run prepared).", HEX.blue, "cluster notes");
s.addNotes("Mid-semester result with three seeds and confidence intervals, and 0.17 ms per decision; next step is validation on real NVIDIA GPUs.");

s = contentSlide("Implementation and Results");
s.addText("Official KernelBench Level 1", { placeholder: "title" });
addChartImage(s, "l1.png", 0.6, 1.4, 8.0, 5.3);
stat(s, 9.0, 1.6, 3.7, "49%", "correct kernels with the agent (model alone: 42%)", HEX.blue, "l1 correct");
stat(s, 9.0, 3.6, 3.7, "9%", "faster than torch.compile (model alone: 3%)", HEX.orange, "l1 fast");
s.addText("Fastest kernels read by hand and genuine: depthwise conv 1.74x compile, fused GELU 9.0x eager", { isTextBox: true, x: 9.0, y: 5.6, w: 3.7, h: 1.0, fontSize: 13, color: HEX.muted, margin: 0, objectName: "l1 note" });
s.addNotes("Official numbers. Most of the gain comes from sampling and verifying several kernels. The two fastest kernels were checked by hand for tricks.");

s = contentSlide("Implementation and Results");
s.addText("Level 2: teaching by example, 1 → 16 of 25", { placeholder: "title" });
addChartImage(s, "l2.png", 0.6, 1.4, 8.0, 5.3);
stat(s, 9.0, 1.6, 3.7, "1 → 16", "of 25 correct after 117 verified examples; 11/25 faster than eager", HEX.orange, "l2 gain");
card(s, 9.0, 3.65, 3.7, 3.0, "Keeping both skills", "LoRA + replay keeps the Level 1 skill (40-41%) while adding fusion. A mixture of LoRA experts that combines the 16/25 fusion skill with Level 1 is queued on the GPU.", HEX.orange, "forgetting");
s.addNotes("The biggest single gain in the project. 11 of the 18 problems never seen in training are correct. The trade-off with Level 1 is the open problem the MoE experiment addresses.");

s = contentSlide("Implementation and Results");
s.addText("Self-improvement: the loop runs end to end", { placeholder: "title" });
addChartImage(s, "rsi.png", 0.6, 1.4, 7.6, 5.3);
card(s, 8.6, 1.5, 4.1, 5.1, "What the loop does", "Every candidate update is tested on 320 kernels, task by task, before it is kept.\n\nRound with 72 training kernels: the layer-selected update reached 50.3% vs 45.0% on the gate test (34 kernels gained, 17 lost; paired test p = 0.02) and was accepted.\n\nOfficial KernelBench L1 then gave 32% vs 42%: the gate tasks (generated single-op variants) do not yet match the benchmark. Next: build the gate from benchmark-like held-out tasks.\n\nThe gate also rejects bad updates automatically: a weaker teacher model was caught (p = 0.0045).", HEX.green, "rsi notes");
s.addNotes("The gate accepted the layer-selected update (+5.3 points on its 320 generated tasks, paired p = 0.02), but official KernelBench Level 1 gave 32% against 42%. The gate tasks are generated variants of single operations, so a gain there does not guarantee a gain on the benchmark. The fix is a gate built from benchmark-like held-out tasks.");

s = contentSlide("Implementation and Results");
s.addText("Layers 6-11 know a kernel will be correct", { placeholder: "title" });
const acc = [57.3, 56.7, 59.2, 58.0, 57.3, 65.0, 65.6, 65.0, 65.6, 61.8, 64.3, 53.5, 55.4, 57.3, 61.1, 63.7, 60.5, 60.5, 58.6, 57.3, 57.3, 57.3, 56.1, 56.7, 59.9, 60.5, 58.0, 61.8];
const layers = acc.map((_, i) => String(i + 1));
addChartImage(s, "layers.png", 0.6, 1.4, 7.6, 5.3);
card(s, 8.6, 1.5, 4.1, 5.1, "Steering (team idea)", "The model carries a readable signal of correctness, strongest at layers 6-11 (65-66% vs 43% baseline).\n\nSteering at layer 8 made correct kernels faster: 0.31-0.33x vs 0.24x of torch.compile. A paired speed test is queued.\n\nNext: learned edits (ReFT, LoFiT) at these layers.", HEX.blue, "steering notes");
s.addNotes("The model carries an internal signal of correctness, strongest at layers 6-11. Steering there made correct kernels faster; the paired speed test queued on the GPU will confirm it, and learned edits at these layers are the next step.");

s = contentSlide("Implementation and Results");
s.addText("Key results", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 5.1, "Kernel agent (official KernelBench)", "• L1: 49% correct, 9% faster than torch.compile (from 38% / 3%)\n• L2: 1 → 16 of 25 fused problems by teaching the strategy by example\n• LoRA + replay keeps old skills while learning new ones\n• Hand-checked fastest kernels: depthwise conv 1.74x compile, fused GELU 9.0x eager", HEX.green, "kernel results");
card(s, 6.8, 1.5, 5.9, 5.1, "Cluster agent and trust", "• +3.3 / +12.2 points of goodput under heavy faults, 0.17 ms per decision\n• Strict checker: 9/9 planted cheats caught; finds 2.7% fake kernels a one-shape check accepts\n• Self-improvement loop runs end to end; the official check showed the gate must match the benchmark\n• Correctness signal located in layers 6-11", HEX.green, "system results");
s.addNotes("Main results: everything here is official or measured with adequately sized tests.");

// ---------------------------------------------------------------- conclusion
pres.addSection({ title: "Conclusion and Future Work" });
s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Conclusion and Future Work" });
s.addText("Conclusion", { placeholder: "title" });
s.addText("A 1.7B model with verification writes correct kernels for 49% of KernelBench L1 and beats torch.compile on 9%. Teaching strategy by verified examples took L2 from 1/25 to 16/25. Examples change a small model's behaviour; instructions do not. The self-improvement loop runs end to end and its layer-selected update gained 5.3 points on its gate test; the official benchmark showed that gain does not yet transfer, which sets the next step. Steering shows first signs of speed gains.", { placeholder: "body" });
s.addNotes("Main message in one paragraph.");

s = contentSlide("Conclusion and Future Work");
s.addText("Future work", { placeholder: "title" });
card(s, 0.6, 1.5, 3.9, 2.4, "Running and queued", "Self-improvement gate built from benchmark-like tasks · paired speed test of steering · learned bad→correct edits (LoRA vs BiPO) · mixture of LoRA experts · prepared for Kaggle 2x T4: 8 distributed-training strategies, voice fine-tune, GPU attack", HEX.blue, "running");
card(s, 4.7, 1.5, 3.9, 2.4, "One model, both skills", "Expert mixture with a learned router, or data that teaches when to use each strategy", HEX.blue, "both skills");
card(s, 8.8, 1.5, 3.9, 2.4, "Beat torch.compile", "Train on 173 full-fusion solutions (already 0.98x compile), speed preference training with more pairs, tile-size tuning", HEX.orange, "beat compile");
card(s, 0.6, 4.2, 6.0, 2.4, "Live demo (first GPU run, 7 Dec)", "End to end on the H100: profile a 118M GPT, bias+GELU becomes a task, 6/6 kernel tries verified, the fastest swapped into training (max error 5e-7). Next: a clean speed measurement to replace the assumed 1.25x", HEX.green, "demo");
card(s, 6.8, 4.2, 5.9, 2.4, "Learned representation edits", "ReFT and LoFiT at the layers and heads found by the layer scan; real multi-GPU validation of the cluster agent", HEX.green, "repr");
s.addNotes("The official check of the accepted update is running; the other experiments are queued; the live demo connects both halves of the system.");

s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Conclusion and Future Work" });
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions?  ·  Code, results and models: project Git repository and model card", { placeholder: "body" });

(async () => {
  const out = path.join(__dirname, "Autonomous_GPU_Cluster_Optimization_End_Sem_CO-45.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();

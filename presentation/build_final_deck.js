// End-semester presentation (CO-45, 8 Dec 2026). Sections follow the department notice:
// Problem & Objectives, Literature Review, Research Gaps, Methodology, Implementation & Results, Conclusion & Future Work.
// Every number is an official KernelBench result or a logged experiment (docs/research/2026-12-05-vast-results.md).
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");

const THEME = {
  name: "SCOOBY",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14213D", lt1: "FFFFFF", dk2: "0B132B", lt2: "EEF2F7",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "EDA100", accent5: "6250D6", accent6: "52514E",
    hlink: "2A78D6", folHlink: "6250D6",
  },
};
const HEX = { ink: "14213D", dark: "0B132B", light: "EEF2F7", blue: "2A78D6", orange: "EB6834", green: "1BAF7A", muted: "52514E", grid: "E4E3DF", white: "FFFFFF" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "SCOOBY: Autonomous GPU Cluster Optimization";
pres.author = "Group CO-45";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dark },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.6, fontSize: 44, bold: true, color: C.background1, fontFace: "Cambria", valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.75, w: 11.7, h: 2.6, fontSize: 18, color: "CADCFC", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: HEX.dark },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.3, fontSize: 40, bold: true, color: C.background1, fontFace: "Cambria", valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.45, w: 11.7, h: 2.8, fontSize: 18, color: "CADCFC", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.white },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 32, bold: true, color: C.text1, fontFace: "Cambria", valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.muted },
});

function bullets(slide, items, opt) {
  slide.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    Object.assign({ isTextBox: true, fontSize: 16, color: HEX.ink, paraSpaceAfter: 8, valign: "top", margin: 0.05 }, opt));
}
function card(slide, x, y, w, h, head, body, color, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: HEX.light }, line: { color: HEX.light }, rectRadius: 0.08, objectName: name + " card" });
  slide.addText(head, { isTextBox: true, x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.5, fontSize: 17, bold: true, color: color || HEX.ink, margin: 0, objectName: name + " head" });
  slide.addText(body, { isTextBox: true, x: x + 0.2, y: y + 0.62, w: w - 0.4, h: h - 0.75, fontSize: 14, color: HEX.ink, valign: "top", margin: 0, objectName: name + " body" });
}
function stat(slide, x, y, w, big, small, color, name) {
  slide.addText(big, { isTextBox: true, x, y, w, h: 1.0, fontSize: 54, bold: true, color: color, fontFace: "Cambria", margin: 0, objectName: name + " number" });
  slide.addText(small, { isTextBox: true, x, y: y + 1.0, w, h: 0.8, fontSize: 14, color: HEX.muted, margin: 0, valign: "top", objectName: name + " label" });
}
function circleStep(slide, x, y, n, label, color, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: 0.7, h: 0.7, fill: { color: color }, line: { color: color }, objectName: name + " circle" });
  slide.addText(String(n), { isTextBox: true, x, y, w: 0.7, h: 0.7, fontSize: 20, bold: true, color: HEX.white, align: "center", valign: "middle", margin: 0, objectName: name + " number" });
  slide.addText(label, { isTextBox: true, x: x - 0.55, y: y + 0.8, w: 1.8, h: 1.1, fontSize: 13, color: HEX.ink, align: "center", valign: "top", margin: 0, objectName: name + " label" });
}
const chartBase = { catAxisLabelColor: HEX.muted, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt", legendFontFace: "+mn-lt", valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 12, dataLabelColor: HEX.ink, titleFontSize: 14, titleColor: HEX.ink };

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("SCOOBY: Autonomous GPU Cluster Optimization", { placeholder: "title" });
s.addText([
  { text: "A self-healing cluster agent and a self-improving GPU-kernel agent", options: { breakLine: true } },
  { text: " ", options: { breakLine: true } },
  { text: "Group CO-45: Rajvansh Malhotra (123302005), Abhisek Kumar Sah (123102044), Sachin Kumar (123102066)", options: { breakLine: true } },
  { text: "Mentor: Dr. Shweta Sharma  ·  End-semester evaluation, 8 December 2026", options: {} },
], { placeholder: "body" });
s.addNotes("SCOOBY has two agents: one keeps a mixed GPU cluster busy (goodput), the other makes each GPU compute faster by writing verified kernels (MFU). Everything in this talk uses official benchmarks; negative results are included.");

// ---------------------------------------------------------------- 2 problem
pres.addSection({ title: "Problem and Objectives" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and Objectives" });
s.addText("Problem: GPU time is wasted in two ways", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 2.6, "1. Machines stop or slow down (goodput)", "Every synchronous step waits for the slowest machine; a crash freezes the all-reduce. Meta saw 419 interruptions in 54 days training Llama 3. Detectors assume identical machines.", HEX.blue, "goodput");
card(s, 6.8, 1.5, 5.9, 2.6, "2. Each GPU computes slowly (MFU)", "Most operations are memory-bound and PyTorch reads and writes the whole tensor per operation. Fused kernels fix this, but writing them needs rare expertise; small LLMs mostly fail.", HEX.orange, "mfu");
stat(s, 0.6, 4.5, 3.8, "419", "interruptions in 54 days (Llama 3 training, Meta 2024)", HEX.blue, "interruptions");
stat(s, 4.75, 4.5, 3.8, "1 / 25", "fused KernelBench L2 problems our 1.7B model solved at first", HEX.orange, "l2 start");
stat(s, 8.9, 4.5, 3.8, "3%", "of L1 problems where it beat torch.compile at first", HEX.orange, "l1 start");
s.addNotes("Two kinds of waste. Goodput: machines crash or slow down. MFU: even healthy GPUs waste time on memory traffic. Our starting kernel model solved 1 of 25 fused problems and beat torch.compile on 3% of single-op problems.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem and Objectives" });
s.addText("Objectives and status", { placeholder: "title" });
const objs = [
  ["Self-healing cluster agent for a small mixed cluster", "Done: RL beats best rule by 3-12 points under heavy faults (simulation)"],
  ["A strict verifier that rejects fake kernels", "Done: 9/9 planted cheats caught"],
  ["Kernel agent on official KernelBench", "Done: L1 49% correct, 9% faster than torch.compile"],
  ["Harder fused problems (L2) without contaminating the test", "Done: 1/25 to 16/25"],
  ["Test self-improvement (RSI) and the team's ideas with trustworthy tests", "Done for round 1, prune-and-grow, layers, steering; more running"],
];
objs.forEach((o, i) => {
  const y = 1.45 + i * 1.08;
  s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.08, w: 0.6, h: 0.6, fill: { color: HEX.blue }, line: { color: HEX.blue }, objectName: "objective " + (i + 1) + " circle" });
  s.addText(String(i + 1), { isTextBox: true, x: 0.6, y: y + 0.08, w: 0.6, h: 0.6, fontSize: 18, bold: true, color: HEX.white, align: "center", valign: "middle", margin: 0, objectName: "objective " + (i + 1) + " number" });
  s.addText(o[0], { isTextBox: true, x: 1.45, y: y, w: 6.2, h: 0.75, fontSize: 17, bold: true, color: HEX.ink, valign: "middle", margin: 0, objectName: "objective " + (i + 1) + " text" });
  s.addText(o[1], { isTextBox: true, x: 7.8, y: y, w: 4.9, h: 0.75, fontSize: 15, color: HEX.muted, valign: "middle", margin: 0, objectName: "objective " + (i + 1) + " status" });
});
s.addNotes("Five objectives. The first four are done with official or confidence-interval results. The fifth, the research question, is done for the first round of experiments and more runs are in progress.");

// ---------------------------------------------------------------- literature
pres.addSection({ title: "Literature Review" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Literature Review" });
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
s.addTable(lit.map((r, i) => r.map(c => ({ text: c, options: { bold: i === 0, color: i === 0 ? HEX.white : HEX.ink, fill: { color: i === 0 ? HEX.ink : (i % 2 ? HEX.light : HEX.white) } } }))),
  { x: 0.6, y: 1.4, w: 12.1, colW: [3.9, 4.4, 3.8], fontSize: 12, fontFace: "Calibri", border: { type: "none" }, valign: "middle", rowH: 0.62, objectName: "literature table" });
s.addNotes("Two literatures meet here: fault-tolerant training, and LLM-written kernels with self-improvement and representation methods. The last row matters: a 2025 paper found sparse-autoencoder steering of code fixes 4% of bugs and breaks 14.7%, consistent with our steering result.");

// ---------------------------------------------------------------- gaps
pres.addSection({ title: "Research Gaps" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Research Gaps" });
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
pres.addSection({ title: "Methodology" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methodology" });
s.addText("SCOOBY: one system, two agents", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 4.7, "Goodput mode: cluster agent", "Every training step: per-machine speed vs its own normal, heartbeat age, batch share, network speed (33 inputs).\n\nMaskable-PPO chooses 1 of 11 actions: wait, rebalance, compensate, evict or readmit a machine. 0.17 ms per decision.\n\nWork split by speed; gradients weighted by share, so the result equals one big machine.", HEX.blue, "cluster agent");
card(s, 6.8, 1.5, 5.9, 4.7, "MFU mode: kernel agent", "A 1.7B model (Qwen3-1.7B, further trained by us) writes Triton GPU kernels.\n\nA strict checker verifies every kernel; the fastest correct one is kept.\n\nThe model tries to improve itself from its own verified kernels (RSI).\n\nVerified kernels are meant to replace the simulator's assumed 1.25x 'compensate' speed-up.", HEX.orange, "kernel agent");
s.addNotes("The cluster agent was the mid-semester work. The kernel agent is the main work since then; the two connect through the compensate action.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methodology" });
s.addText("Kernel agent: write, verify, speed up", { placeholder: "title" });
const steps = ["Write: 1 greedy + 2 sampled kernels", "Verify: strict checker", "Feedback: speed vs compile + % of 3.35 TB/s", "Make it faster: 2 tries", "Keep fastest correct; official eval"];
steps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, i === 1 ? HEX.orange : HEX.blue, "step " + (i + 1)));
card(s, 0.6, 4.0, 12.1, 2.6, "Checker: why our numbers can be trusted", "Separate process · hidden inputs scaled x1, x3, x0.01 and negative · two input shapes · training and evaluation mode · counts Triton launches · flags 'lazy' kernels that leave work to PyTorch · scans for banned code · interleaved timing under a GPU lock. Catches 9/9 planted cheats; a standard one-shape check would have accepted 2.7% fake kernels.", HEX.orange, "checker");
s.addNotes("The harness is simple and established: sample, verify, feed back measured speed and bandwidth, try to make it faster. The checker is what makes the numbers trustworthy.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methodology" });
s.addText("Teach the strategy by example (compiler idea)", { placeholder: "title" });
const tsteps = ["Read torch.compile: keeps conv on cuDNN, fuses the rest", "Generate 240 new L2-style problems (no KernelBench overlap)", "Write clean fused solutions automatically", "Keep only checker-verified (234 + 173)", "Train in the model's own reply format"];
tsteps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, HEX.orange, "teach step " + (i + 1)));
bullets(s, [
  "Why: a prompt rule ('keep the conv in PyTorch') was ignored in 70 of 75 tries; examples change a small model's habits, instructions do not",
  "Decontamination: any generated problem whose operation sequence matches a KernelBench L2 or L3 problem is dropped",
  "Forgetting controls: LoRA instead of full training, replay of the model's own old kernels, weight interpolation",
], { x: 0.6, y: 4.2, w: 12.1, h: 2.4 });
s.addNotes("This came from the team's idea to learn from optimised compiler code. Its raw output is unusable as training data, so we copied the strategy into clean, verified examples.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Methodology" });
s.addText("Self-improvement (RSI) loop with a trustworthy gate", { placeholder: "title" });
const rsteps = ["Search training tasks (own kernels)", "Learn from fastest correct (LoRA)", "Build candidates", "Gate: 320 kernels, task-by-task test", "Accept or roll back; official L1"];
rsteps.forEach((t, i) => circleStep(s, 1.1 + i * 2.45, 1.6, i + 1, t, HEX.green, "rsi step " + (i + 1)));
card(s, 0.6, 3.95, 3.9, 2.7, "Prune and grow (idea 16)", "Remove each of 56 update parts alone; keep only parts whose removal measurably hurts; give more LoRA rank where the update helps.", HEX.green, "prune");
card(s, 4.7, 3.95, 3.9, 2.7, "Layers via vector space (6)", "A probe finds the layers whose hidden states best separate correct from failed kernels; update only those blocks.", HEX.green, "layers");
card(s, 8.8, 3.95, 3.9, 2.7, "Steering and experts", "Diagnose, then push crash->correct, wrong->correct, slow->fast. Mixture of LoRA experts with a router that reads the model's state.", HEX.green, "steering");
s.addNotes("AlphaZero-style loop. The gate accepts a candidate only if its score does not drop and more tasks improve than worsen, on 320 kernels. Each team idea is a candidate or an arm, judged by the same rules.");

// ---------------------------------------------------------------- results
pres.addSection({ title: "Implementation and Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implementation and Results" });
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

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implementation and Results" });
s.addText("Cluster agent: better under heavy faults", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Best simple rule", labels: ["easy", "realistic", "hard", "chaos"], values: [97.9, 95.3, 92.9, 83.3] },
  { name: "RL agent", labels: ["easy", "realistic", "hard", "chaos"], values: [97.1, 94.7, 96.1, 95.5] },
], Object.assign({}, chartBase, { x: 0.6, y: 1.4, w: 7.6, h: 5.2, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.muted, HEX.blue],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 110, showLegend: true, legendPos: "b",
  showTitle: true, title: "Goodput, % of Oracle (30 unseen scenarios per level, 3 seeds)", objectName: "cluster chart" }));
card(s, 8.6, 1.5, 4.1, 5.0, "What it shows", "Ties the best rule under mild faults; +3.3 (hard) and +12.2 (chaos) points, 95% CIs above zero. 0.17 ms per decision.\n\nHonest limits: on calibrated Mac numbers it failed the easy level (53.7%); a 5-minute live demo on one Mac favoured the simple rule (326 vs 296 steps, older policy).", HEX.blue, "cluster notes");
s.addNotes("Mid-semester result with three seeds and confidence intervals, plus the honest limits found afterwards.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implementation and Results" });
s.addText("Official KernelBench Level 1", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Correct", labels: ["Base model (1 try)", "After GRPO (1 try)", "v3b (1 try)", "Agent (5 tries)"], values: [38, 42, 41, 49] },
  { name: "Faster than torch.compile", labels: ["Base model (1 try)", "After GRPO (1 try)", "v3b (1 try)", "Agent (5 tries)"], values: [3, 3, 6, 9] },
], Object.assign({}, chartBase, { x: 0.6, y: 1.4, w: 8.0, h: 5.3, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.blue, HEX.orange],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0\"%\"", valAxisMinVal: 0, valAxisMaxVal: 60, showLegend: true, legendPos: "b",
  showTitle: true, title: "% of 100 problems (H100 SXM, fp32, tolerance 1e-4)", objectName: "l1 chart" }));
stat(s, 9.0, 1.6, 3.7, "49%", "correct kernels with the agent (model alone: 42%)", HEX.blue, "l1 correct");
stat(s, 9.0, 3.6, 3.7, "9%", "faster than torch.compile (model alone: 3%)", HEX.orange, "l1 fast");
s.addText("Fastest kernels read by hand and genuine: depthwise conv 1.74x compile, fused GELU 9.0x eager", { isTextBox: true, x: 9.0, y: 5.6, w: 3.7, h: 1.0, fontSize: 13, color: HEX.muted, margin: 0, objectName: "l1 note" });
s.addNotes("Official numbers. Most of the gain comes from sampling and verifying several kernels. The two fastest kernels were checked by hand for tricks.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implementation and Results" });
s.addText("Level 2: teaching by example works, then forgets", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Correct of 25", labels: ["Round 2", "+ prompt rule", "v1 full fine-tune", "v2 LoRA + replay", "v3a", "v3b", "v3b + GRPO"], values: [1, 1, 16, 6, 6, 7, 7] },
], Object.assign({}, chartBase, { x: 0.6, y: 1.4, w: 8.0, h: 5.3, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.blue],
  showValue: true, dataLabelPosition: "outEnd", valAxisMinVal: 0, valAxisMaxVal: 20, showLegend: false,
  showTitle: true, title: "Official KernelBench L2, problems 1-25, correct kernels", objectName: "l2 chart" }));
stat(s, 9.0, 1.6, 3.7, "1 -> 16", "of 25 correct after 117 verified examples; 11/25 faster than eager", HEX.orange, "l2 gain");
card(s, 9.0, 3.65, 3.7, 3.0, "Catastrophic forgetting", "v1 fell to 8% on L1 (it ran operations twice). LoRA + replay kept L1 at 40-41% but kept only 6-7/25 on L2.", HEX.orange, "forgetting");
s.addNotes("The biggest single gain in the project. 11 of the 18 problems never seen in training are correct. The trade-off with Level 1 is the open problem the MoE experiment addresses.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implementation and Results" });
s.addText("Self-improvement round 1: the gate works", { placeholder: "title" });
s.addChart(pres.charts.BAR, [
  { name: "Correct, decision test", labels: ["Current", "Full", "Pruned", "Grown", "Layers", "Teacher"], values: [42.8, 42.2, 40.9, 40.6, 44.4, 33.1] },
], Object.assign({}, chartBase, { x: 0.6, y: 1.4, w: 7.6, h: 5.3, barDir: "col", barGapWidthPct: 45, chartColors: [HEX.green],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", valAxisMinVal: 0, valAxisMaxVal: 50, showLegend: false,
  showTitle: true, title: "% correct of 320 kernels (80 tasks x 4)", objectName: "rsi chart" }));
card(s, 8.6, 1.5, 4.1, 5.1, "What we learned", "No candidate significantly better (p 0.34-1.0); GLM teacher significantly worse (p = 0.0045). The gate rejected all and rolled back.\n\nAn earlier 80-kernel gate accepted a model that scored 31% vs 42% officially: why the gate is now 4x larger and task-by-task.\n\nDiagnosis: about 20 training kernels per round, too little signal. A 3x larger round is running.", HEX.green, "rsi notes");
s.addNotes("Honest result: one round of self-improvement did not help at this scale, but the safety mechanism works and the diagnosis is clear.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implementation and Results" });
s.addText("Layers 6-11 know a kernel will be correct", { placeholder: "title" });
const acc = [57.3, 56.7, 59.2, 58.0, 57.3, 65.0, 65.6, 65.0, 65.6, 61.8, 64.3, 53.5, 55.4, 57.3, 61.1, 63.7, 60.5, 60.5, 58.6, 57.3, 57.3, 57.3, 56.1, 56.7, 59.9, 60.5, 58.0, 61.8];
const layers = acc.map((_, i) => String(i + 1));
s.addChart(pres.charts.LINE, [
  { name: "Probe accuracy", labels: layers, values: acc },
  { name: "Majority baseline", labels: layers, values: acc.map(() => 43.3) },
], Object.assign({}, chartBase, { x: 0.6, y: 1.4, w: 7.6, h: 5.3, chartColors: [HEX.blue, HEX.muted], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 6,
  valAxisMinVal: 35, valAxisMaxVal: 70, showLegend: true, legendPos: "b", showTitle: true, title: "Correct vs crash vs wrong, per layer (157 held-out kernels)", objectName: "layer chart" }));
card(s, 8.6, 1.5, 4.1, 5.1, "Steering (team idea)", "Same-task directions, diagnose first, layer 8, 320 kernels per arm:\n\nnone 29.7% · plain 29.4% (p = 1.0) · conditional 28.8% (p = 1.0)\n\nNo effect on correctness. Correct kernels ran faster with steering (0.31-0.33x vs 0.24x compile); a paired speed test is running.", HEX.blue, "steering notes");
s.addNotes("The model does carry a modest internal signal about correctness, strongest at layers 6-11. Nudging along it does not fix bugs, which matches the 2025 SAE literature; the speed hint is being tested properly.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Implementation and Results" });
s.addText("What worked, what did not", { placeholder: "title" });
card(s, 0.6, 1.5, 5.9, 5.1, "Worked (official)", "• Agent with search + verification: L1 49% / 9% faster than compile\n• Teaching the strategy by example: L2 1 -> 16/25\n• LoRA + replay prevents forgetting (L1 40-41%)\n• Strict checker: 9/9 cheats; 2.7% fakes caught\n• Cluster agent: +3.3 / +12.2 points under heavy faults", HEX.green, "worked");
card(s, 6.8, 1.5, 5.9, 5.1, "No significant gain (measured)", "• Prompt rules (TF32, fusion): ignored\n• Speed-DPO: 1.07x, p = 0.39\n• GRPO after SFT: 7/25, same as before\n• RSI round 1 incl. prune-and-grow and layer selection: p >= 0.34\n• Computed steering: no correctness effect\n• Weight interpolation: smooth trade-off, no free point", HEX.orange, "not worked");
s.addNotes("Both columns are results. The left is what to use; the right tells us where the limits of a 1.7B model and our compute are.");

// ---------------------------------------------------------------- conclusion
pres.addSection({ title: "Conclusion and Future Work" });
s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Conclusion and Future Work" });
s.addText("Conclusion", { placeholder: "title" });
s.addText("A 1.7B model with verification writes correct kernels for 49% of KernelBench L1 and beats torch.compile on 9%. Teaching strategy by verified examples took L2 from 1/25 to 16/25. Examples change a small model's behaviour; instructions do not. Self-improvement and representation ideas were tested faithfully and did not yet help at this scale.", { placeholder: "body" });
s.addNotes("Main message in one paragraph.");

s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion and Future Work" });
s.addText("Future work", { placeholder: "title" });
card(s, 0.6, 1.5, 3.9, 2.4, "Running now", "3x larger RSI round · paired speed test of steering · learned bad->correct (LoRA vs BiPO) · mixture of LoRA experts", HEX.blue, "running");
card(s, 4.7, 1.5, 3.9, 2.4, "One model, both skills", "Expert mixture with a learned router, or data that teaches when to use each strategy", HEX.blue, "both skills");
card(s, 8.8, 1.5, 3.9, 2.4, "Beat torch.compile", "Train on 173 full-fusion solutions (0.98x compile), tile-size tuning, official speed", HEX.orange, "beat compile");
card(s, 0.6, 4.2, 6.0, 2.4, "Live SCOOBY demo", "Profile a training run, find the slow operation, write and verify a kernel, swap it in and show the step time drop; replace the simulator's assumed 1.25x", HEX.green, "demo");
card(s, 6.8, 4.2, 5.9, 2.4, "Learned representation edits", "ReFT and LoFiT at the layers and heads found by the layer scan; real multi-GPU validation of the cluster agent", HEX.green, "repr");
s.addNotes("Four experiments are running now; the live demo connects both halves of SCOOBY.");

s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Conclusion and Future Work" });
s.addText("Thank you", { placeholder: "title" });
s.addText("Questions?  ·  Code, results and models: project Git repository and model card", { placeholder: "body" });

(async () => {
  const out = path.join(__dirname, "SCOOBY_End_Semester_CO-45.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();

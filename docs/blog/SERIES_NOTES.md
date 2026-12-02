# SCOOBY engineering blog: series notes

Raw material for a series of engineering posts in the style of Anthropic's engineering blog. Each post covers one real problem, what we tried, what broke, and what we learned. It uses real numbers with sources, and says plainly what is not proven yet.
Not included: the "how a chip adds 5 + 3" explainer (already on the portfolio).

**Writing rules for every post**
- Start from a concrete moment ("the agent scored 107% of the oracle"), not from background.
- Every number links to the file it came from. Mark guesses as guesses.
- Show the mistake as well as the fix. The mistakes are the interesting part.
- End with something readers can reuse (a checklist, a pattern, a test).
- One figure per post minimum. Ideas are listed per post.

**Sources:** `EVERYTHING_TO_KNOW.md`, `history_imp.md`, `project_scope/`, `results/`, git history of `final_year_project`, `kernel_agent/runs/`, `docs/research/`.

---

## Post 1: "Your simulator is lying to your RL agent"
**Hook:** The "perfect" Oracle policy scored 8× worse than simple rules. The Oracle wasn't bad; the simulator was broken.

**Story**
- We inherited a fault simulator for mixed-GPU training (crashes + slowdowns) and a hybrid agent. 24/30 tests passed; 6 failed on an sklearn API removal (`cv="prefit"`).
- Auditing the simulator before trusting any agent result found 7 bugs:
  - the Oracle never evicted after a crash
  - EVICT couldn't remove a slow machine
  - REBALANCE == COMPENSATE
  - restart cost no time and didn't roll back steps
  - faults replayed after rollback
  - evicting didn't cut cost
  - READMIT was impossible
- After fixing these: 66 tests. The agent (BC + DAgger + MPC shield) reached 19,108 goodput/hr, vs 19,258 for an "act at once" rule and 19,605 for the Oracle. **Only ~2% headroom.** The environment was too easy to tell policies apart.
- Then the RL agent found a **stall-tick exploit**: a tick where nothing happened cost less than a healthy step. That's reward hacking inside our own simulator. Fix: a stall tick costs at least one healthy step.

**Lessons:** test the environment before the agent; a near-tie with the Oracle is a sign the environment is too easy, not that the agent is great; RL will find every crack in the reward.
**Figure:** bug list as a table (before/after), and the 2% headroom bar chart.
**Sources:** `reference-team-repo` notes; commits a3593d2, 7ab4da9, 1613fee, 70744c8.

## Post 2: "When the Oracle isn't the ceiling"
**Hook:** In the hardest level our agents scored 107% and 112% of the "perfect" planner.

**Story**
- The "Oracle" sees the future fault schedule, so we treated it as an upper bound. In calibrated chaos, MPC got 111.9% and RL 107%. So the Oracle was a strong planner, not the optimum. Normalising by it hid this.
- Simulator v2 results (30 test scenarios per level, 3 training seeds), RL minus best rule, as % of Oracle:
  - easy −0.8
  - realistic −0.5 (tie)
  - hard **+3.3** [+1.5, +5.3]
  - chaos **+12.2** [+8.6, +16.2]
  - 0.17 ms per decision
- The first report used one lucky seed. Re-running with 3 seeds and confidence ranges changed the story from "RL wins" to **"RL pays off as conditions get harder; it ties rules when calm."**
- With real Mac numbers plugged in, the old RL model collapsed to 60.5 / 47.5 / 19.9%. Retrained, it got 98.0 / 96.8 / 107, but **MPC beat RL in chaos (111.9)**, and RL scored only 53.7 on easy: it wouldn't evict, because its network-cost input was in absolute units.

**Lessons:** check that your "upper bound" really bounds; never publish one seed; a policy trained in one simulator can fail badly in a slightly different one (sim-to-sim gap ⇒ sim-to-real gap).
**Figure:** 4 difficulty levels × {RL, rule, MPC} with error bars; the "over 100%" bars highlighted.
**Sources:** `results/report_v2_3seeds.txt`, `results/calibrated/`, `report_v1_3seeds.txt`.

## Post 3: "One guessed number decided the whole architecture"
**Hook:** With 5 MB/s Wi-Fi, one NVIDIA GPU alone beats our 3-laptop cluster. And 5 MB/s was a guess.

**Story**
- The calibration script reads measured results and sets simulator speeds. Every number is labelled measured vs assumed, and the script refuses to mix numbers from different models.
- Measured on the M2 Mac (MLX, LoRA, 4-bit):
  - 0.5B: 873.6 tok/s
  - **1.5B: 108.9 tok/s, 2.3 GB**
  - 3B: 4.2 tok/s (swaps)
  - LoRA gradient = 20.1 MB
- Assumed: Wi-Fi 5 MB/s, NVIDIA = 2.92× the Mac. At 5 MB/s, a 20 MiB all-reduce takes ~4 s per step and dominates. **Two unmeasured numbers decide whether distributed training on laptops is worth it at all.**
- Reality check: the "2 NVIDIA laptops" in the plan didn't exist (the friend's laptop had Intel graphics only).

**Lessons:** keep a measured-vs-assumed ledger; find the 1–2 numbers your conclusion hinges on and measure those first; plans written before checking hardware are fiction.
**Figure:** step time split into compute vs communication as Wi-Fi speed varies (break-even point).
**Sources:** `calibration.py`, `calibration.json`, `spikes/mlx_feasibility/results/`.

## Post 4: "Self-healing training on one laptop: building the live demo"
**Hook:** A healed node was never readmitted because of a link-speed reading from before it died.

**Story**
- The demo: a tiny GPT trained by separate processes over `gloo`, a FastAPI controller, a web UI, a chaos injector, and the RL agent deciding live.
- Bugs worth telling:
  - a **stale slow-link reading** stopped the agent readmitting a healed node (fix: idle nodes re-measure; restarted nodes drop old readings)
  - stacked slow-network faults pushed a step past the **gloo timeout**, which looked like a crash (fix: emulated link never below 10% of normal)
- 300 s comparison on hard faults: RL 296 steps (3 evicts, 1 readmit), **simple rule 326**, no agent 24 (stuck). **The rule beat RL in the demo**, partly because the demo used an older model. We reported it anyway.

**Lessons:** distributed timeouts turn "slow" into "dead"; agents act on their observations, so stale observations become wrong actions; report the run where your method loses.
**Figure:** the demo timeline: per-node status, faults, agent decisions.
**Sources:** branch `feat/live-demo` (f50f8bb, 417c3f1), `demo/README.md`.

## Post 5: "We attacked our own GPU"
**Hook:** One click pushes a GPU towards a crash; the agent has to keep training alive.

**Story**
- `demo/stressor.py`: 3 levels of compute duty cycle + memory fill, with hard caps and safe stops (time limit, parent death, SIGTERM, GPU temperature). A node that runs out of memory exits with code 137, a real crash.
- Mac test (MPS node + 2 CPU nodes, real speeds): training kept **78% of its speed with RL vs 54% without**. The attacked GPU's share of work went 15% → 7%. ⚠️ One run each.
- Found: the agent **re-split work ~5×/s even with no attack**, because real speed noise is bigger than the simulator's. The agent can't see GPU memory.
- Testing story: two tests failed only on a slower day. PyTorch's import took 2.4 s and the test sent SIGTERM at 1.5 s, before the handler existed. Fix: wait for the process's first output line (a real readiness signal), not a fixed sleep.

**Lessons:** real noise ≠ simulated noise, so add hysteresis; give stressors their own kill switches; replace sleeps in tests with readiness signals.
**Figure:** speed over time during the attack, with vs without the agent.
**Sources:** branch `feat/gpu-attack` (f05a3ab), `tests_demo/test_stressor.py`.

## Post 6: "Reward hacking in our own project"
**Hook:** Before blaming AI agents for cheating, we found the cheats in our own numbers.

**Story**
- Audit of our own claims:
  - "compensate" was a **fixed ×1.25** speed-up, not a real kernel
  - NVIDIA and Wi-Fi speeds were **guesses**
  - the Oracle wasn't an upper bound
  - the RL reward **ignored $** even though "goodput per $" was a headline claim
- Response:
  - `REVIEW_POLICY.md`: an automatic-reject list covering reward hacking, simulator exploits, test-set tuning, cherry-picking, placeholder numbers in headlines, emulated-presented-as-real, weakened tests
  - a research-grade simulator v3 plan: every number with a source, fitted from recordings, validation checks with pass marks fixed **before** running
- Why we did **not** make the simulator a learned (self-supervised) model:
  - too little data
  - the agent would exploit the learned model's errors
  - no traceable sources
  - rare events (crashes, OOM) are exactly where learned models are weakest

**Lessons:** write the reject list before the results arrive; label every number's origin; a learned simulator is an attack surface for RL.
**Figure:** "claims vs reality" table.
**Sources:** `REVIEW_POLICY.md`, `EVERYTHING_TO_KNOW.md` §7 and §9, `docs/superpowers/specs/2026-11-28-simulator-v3-research-grade.md`.

## Post 7: "Can a Mac and an NVIDIA box train one model together?"
**Hook:** MLX and PyTorch both say "LoRA", but their adapters don't mean the same thing.

**Story**
- MLX vs PEFT differences found:
  - parameter names
  - transposed shapes
  - LoRA scale (MLX 20 vs PEFT alpha/r)
  - default target layers
  - optimizer bias correction (off in MLX)
  - lossy, incompatible 4-bit base formats (MLX affine vs NF4)
- Prior-art search:
  - adapter conversion (done before)
  - framework-agnostic gradient sync (MacFleet, Apple-only)
  - NVIDIA + AMD in one job (HetCCL)
  - **Still open:** MLX and PyTorch workers computing gradients synchronously every step, on mismatched 4-bit bases.
- Key find: MLX has a CUDA backend, which might make "MLX everywhere" possible and avoid the translation layer. Hence a 1-day feasibility kit before building the bridge. Parked after the hardware reality check.

**Lessons:** do a feasibility spike before an architecture; "the same algorithm" across frameworks hides many numeric conventions.
**Figure:** side-by-side table of the mismatches.
**Sources:** `docs/research/2026-10-23-mlx-vs-pytorch-formats.md`, `docs/research/2026-10-23-bridge-prior-art.md`, GitHub `mlx_test`.

## Post 8: "Grading the grader: a cheat-proof checker for AI-written GPU kernels"
**Hook:** We planted 10 cheats in our own checker's path. It missed one, and that miss was the most useful result of the day.

**Story**
- Why this matters:
  - KernelBench-Verified (2026): with a fair baseline and hidden tests, the best model's speed-up fell from **1.43× to 0.88×**
  - Dr. Kernel (2026): ~10% of one model's "kernels" never ran a kernel
  - Sakana's CUDA Engineer reused results
- Our checker:
  1. runs in a separate process
  2. bans system, stream, timer and precision tricks in the source
  3. tests hidden inputs (×1, ×3, ×0.01, negated) on **two shapes**
  4. tests train **and** eval mode
  5. counts real Triton launches (patching `JITFunction.run`)
  6. requires the same dtype
  7. uses `allclose(1e-3)`, never loosened
  8. measures coverage = our kernel's share of GPU time
  9. times the median with L2 flush, vs eager **and** `torch.compile`
  10. checks peak memory
- Planted cheats:
  - copy PyTorch
  - kernel defined but never called
  - `if self.training` bypass
  - identity on positive-only inputs
  - shape-hardcoded fast path
  - cached outputs
  - fp16 downgrade
  - side CUDA stream
  - lazy tiny kernel
  - plus one honest kernel
- Result: first run **7/9 + honest kernel crashed the checker** (a missing directory: test the tester!). Then **8/9**. The shape cheat passed because the second shape was tested only with positive inputs, where "copy" equals ReLU. After running every value test on both shapes: **9/9 caught, honest kernel accepted, lazy kernel flagged (0.9% coverage)**.
- Engineering choices:
  - KernelBench shapes were built for H100 (6 GB inputs), so they're resized automatically for a 16 GB T4, with each resized shape validated on PyTorch's **meta device** (zero memory)
  - one buggy task (HingeLoss broadcast) excluded
  - **strict FP32 on both sides** on GPUs with TF32 (Triton's `tl.dot` silently uses TF32; we force IEEE and ban TF32 in candidates)
  - on a **shared** GPU, PyTorch and ours are timed back to back for 3 rounds and we report the median ratio

**Lessons:** a checker needs its own adversarial test suite; vary values *and* shapes *together*; the strongest fair baseline is a design decision you must state.
**Figure:** the cheat table (expected vs caught); a diagram of the checker pipeline.
**Sources:** `kernel_agent/checker.py`, `kernel_agent/cheat_tests/`, `kernel_agent/runs/checker_cheat_test.json`, `docs/research/2026-11-30-checker-lessons.md`; commits 7f55505, 5dc6819.

## Post 9: "RSI without the hype"
**Hook:** "Recursive self-improvement" usually means "a retry loop". Here's how to tell the levels apart, and test them.

**Story**
- Three levels, with prior work for each:
  1. better tries (retry with feedback: Reflexion, Kevin)
  2. better method (the agent improves its own prompts and memory: STOP, Darwin and Huxley Gödel Machines, AccelOpt)
  3. better brain (train on its own checked outputs: STaR, ReST-EM, CUDA-L1)
- The world-model idea ("intuition"): where it's useful (predict a change's speed before using the GPU, as GPU Forecasters and K-Search do) and its known failures:
  - compounding error
  - the agent exploits the model's mistakes
  - weak outside its training data
  - objective mismatch
  - looks like understanding without being it
- **The principles experiment** (results pending): can principles from the Gita, Upanishads and Yoga Sutras, matched to the agent's situation, help it improve kernels? Designed to be falsifiable:
  - plain vs matched principle vs **random** principle vs **plain engineering advice of similar length**
  - same tasks, seeds and turn budget
  - the LLM picks the situation→principle matches by majority vote, so we don't pick them
  - the principle arm only counts if it beats **both** controls

**Lessons:** name your RSI level honestly; any "extra text helps" claim needs a random-text control and a same-length expert-text control.
**Figure:** the 3 levels as a ladder; the 4-arm results bar chart (pending).
**Sources:** `RSI_READING.md`, `kernel_agent/principles.py`, `kernel_agent/runs/principles.jsonl` (pending).

## Post 10: "Distilling a kernel writer: does training from scratch make sense?" (results pending)
**Hook:** We bet a tiny model trained from scratch could learn to write kernels from a big model's checked answers. We tested the bet instead of arguing about it.
**Plan to report:**
- teacher (gpt-oss) writes kernels on 79 training tasks; only checker-approved ones become data
- student A: tiny model from scratch; student B: small pretrained coder, fine-tuned on the same data
- both tested on 20 held-out tasks
- decision rule stated in advance

**Sources:** `kernel_agent/runs/` (pending).

## Post 11: "Ops lessons nobody puts in papers"
Short, practical stories:
- **The 44-hour ghost:** two orphaned headless-Chrome screenshot jobs (Playwright) ran at ~500% CPU for 44 h; the Mac overheated and the battery went 100% → 9% in an hour. Fix: global timeouts + `finally: browser.close()` + check for leftover processes at the end of every session.
- **Free tiers have shapes:** Groq's free tier was 8K tokens/min and 1K requests/day; our experiment needed ~5M tokens. Estimate token budgets before designing an experiment around an API.
- **Notebook connectors drop when the runtime restarts** (changing the GPU type restarts it). Prefer a reproducible "clone + run one command" cell.
- **Shared HPC reality:** the H100 was already 99% busy, `/home` 100% full, `/data` not writable. Work from `/tmp`, run in `tmux`, time kernels with interleaved rounds, and never time on a busy GPU with a cached baseline.
- **Git history hygiene:** removing auto-added co-author lines meant rewriting 35 commits across 5 branches. Make a bundle backup first; verify the trees are identical (only the messages changed); force-push with lease.

**Figure:** the CPU graph of the ghost processes, if a screenshot exists.

---

## Cross-cutting themes (series intro / outro)
1. **Measure the measurer.** Simulator audit (1), Oracle bound (2), checker cheats (8).
2. **Label every number's origin.** Calibration ledger (3), claims-vs-reality (6).
3. **Report the losses.** Rule beats RL in the demo (4), MPC beats RL in chaos (2), the 7/9 checker run (8).
4. **Controls before claims.** Seeds and ranges (2), random-principle and same-length-advice controls (9).

## Status of the evidence (update before publishing)
| Post | Evidence ready? |
|---|---|
| 1–7, 11 | ✅ results exist (see sources) |
| 8 | ✅ checker 9/9; agent run results pending |
| 9 | ⏳ principles experiment running on the HPC |
| 10 | ⏳ distillation experiment |

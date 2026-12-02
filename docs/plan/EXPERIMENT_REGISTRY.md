# Experiment registry: kernel agent + RSI

Every idea below is an experiment arm. Updated as arms finish. (Mirror of the project memory.)

**Vision (overview):** SCOOBY = mother system (RL agent) choosing goodput-maxxing vs MFU-maxxing. MFU-maxxing → deploy an instance of OUR trained kernel model (the agent). The agent has built-in RSI: its checker-verified work is re-absorbed (gated) so it keeps improving after deployment. Verified kernels replace the made-up ×1.25 in COMPENSATE. End: live demo + official KernelBench results.

**Ideas to benchmark (every one is an experiment arm; never drop one silently):**
1. Model from scratch (student A) vs pretrained small coder (B, Qwen2.5-Coder-0.5B), distilled from a teacher
2. RSI-aware distillation: B (answers) vs C (improvement steps)
3. Improvement vector C−B; "keep adding it back until strong" = iterative rounds
4. Gates: G0 none, G1 single push α∈{0.5,1,1.5,2}, G2 hard, G3 GRU (update/reset/memory), G4 LSTM (forget/input/output), G5 per-block ("threads": push the weights/blocks driving improvement)
5. Gate signal = checker-verified REAL vs FAKE self-correction (+ cheat rate, drift, forgetting)
6. Principles (Gita/Upanishads/Yoga Sutras): plain vs matched vs random principle vs engineering advice
7. Intuition / world model: none vs speed-guesser vs small RSSM trained on the loop's logs
8. Online RSI in deployment (absorb verified work, gate, version, rollback)
Declined/not built: sandbox escape (declined, safety); backward residual connections (new architecture; exists as Feedback Transformer/TransformerFAM).

**Engineering decisions (keep):**
- Checker (kernel_agent/checker.py): separate process; hidden values ×1/×3/×0.01/neg on TWO shapes; train+eval mode; Triton launch count; coverage <30% = lazy; dtype must match; atol=rtol=1e-3; banned-code scan on code WITHOUT comments/strings; strict FP32 both sides (TRITON_F32_DEFAULT=ieee, TF32 enabling banned); shared GPU → 3 interleaved timing rounds, median ratio; cross-process GPU file lock. Planted-cheat suite 9/9 (T4 + H100).
- Headline benchmark = OFFICIAL KernelBench L1 (commit 423217d), all 100, original sizes, backend=triton, fp32, 5 correctness trials, 100 perf trials, tol 1e-4 (also 1e-2 labelled), last turn primary. docs/research/2026-12-02-kernelbench-protocol.md. Exporter kernel_agent/kb_official.py.
- Our dev tasks: KernelBench L1 resized for 16 GB (meta-device validated); 20 eval / 79 train split; HingeLoss excluded.
- Prompt: Triton notes generated from the installed version (pilot v0/v1 failures: x.data_ptr() passed, missing tl.tanh, tl.full dtype, tl.arange dtype). Last-attempt-only context.
- Teacher: gpt-oss-20b on HPC vLLM (~/gpu_research); DeepSeek V4 Flash key in ~/btech_final_year_project/.env (pending pilot comparison). Groq free tier too small.
- HPC: ~/gpu_research only (never /tmp); private pylib (transformers≥5.10, backports.tarfile, NO numpy); SETUPTOOLS_USE_DISTUTILS=stdlib; tmux sessions ka_vllm/ka_p3/ka_p1; scripts kernel_agent/hpc/run_all.sh.
- Code: final_year_project branch feat/kernel-agent. Registry doc in repo: docs/plan/EXPERIMENT_REGISTRY.md.


## Results log (3 Dec 2026)
- **Principles in the prompt (P3, GLM 5.3 Flash, 20 L1 tasks x 3 seeds x 3 turns, 240 episodes):** solved
  plain 56/60, principle 57, random 57, engineering 57; faster than PyTorch 40 / 45 / 42 / 39. Paired tests:
  principle vs plain p = 0.23 (speed ratio 1.10x, 95% CI 0.94-1.29); vs random p = 0.38 (1.02x, 0.93-1.14);
  vs engineering p = 0.07. **No effect established.** Design faults (ours): ceiling (~95% solved), no sample-size
  check, nothing for the principles to act on (7 lazy tries in 730, no banned code). Earlier gpt-oss-20b run: same
  conclusion. Replaced by the principle-gates experiment: docs/plan/PRINCIPLE_GATES.md.
- **Teacher data (GLM, step A):** L2 108 correct kernels / 55 of 98 tasks; L3 49 / 30 of 50. 88 of 179 L2 replies hit
  the 8k output limit with empty content (all hidden reasoning); 16k limit cut this to 2 of 36 on L3.
- **Students, agent loop (3 tries, 20 held-out L1 tasks, 2 seeds):** B 1/20, C 2/20, A 0/20, D 0/20 tasks solved.

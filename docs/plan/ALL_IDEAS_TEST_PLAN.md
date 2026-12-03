# Every idea, tested (master plan)

Rule (user, 3 Dec 2026): everything discussed in the project chat gets tested as an experiment arm.
Rules for every test (docs/plan/PRINCIPLE_GATES.md has the full version): pilot first, sample-size check,
no ceiling/floor, main measurement fixed before running, result reported whatever it is.
Shared scoring: validation = the 20 level-1 tasks in `EVAL_TASKS`; final headline = the other 80 level-1 tasks
(untouched) + the official KernelBench level-1 protocol. Training data only from levels 2-3.

| # | Idea (user's words, short) | Test arm(s) | Status |
|---|---|---|---|
| 1 | Our own model, trained from scratch | tiny 71M from scratch (A) vs 0.5B coder (B) | done once (0/20 vs 1/20); clean rerun on L2/L3 data |
| 2 | RSI-aware distillation: put the RSI loop inside distillation so the model has RSI built in | answers only (B) vs answers + mistake->fix steps (C) vs + teacher-corrects-student rounds | B/C clean students training; round 1 running |
| 3 | Distillation methods from the search | D1 rejection-sampled teacher answers; D2 + process steps; D3 teacher corrects the student's own attempts (on-policy, sequence level); D4 token-level on-policy distillation (GKD / MiniLLM / on-policy distillation) with a same-tokenizer teacher (Qwen2.5-Coder-3B, local) | D1-D3 built; D4 to build |
| 4 | Keep adding the improved direction back until it is strong; superposition of weights, adding gradually | improvement vector (new - old) re-added each round with a in {0.5, 1, 1.5, 2}; cumulative superposition over rounds | pilot (single push) queued; rounds after |
| 5 | Gates: hard / GRU / LSTM | G2 hard accept/reject; G3 GRU-style update + reset gates; G4 LSTM-style forget/input/output gates on the update vector | after round 2 (need several rounds) |
| 6 | Threading weights to the answer: grab the weights that drive improvement and push them more | G5 per-block: attribute the improvement to layers/blocks (validation gain per block), push only those | after pilot |
| 7 | Gate on real vs fake self-correction | gate signal = checker-verified real fix vs rejected fake fix (+ cheat rate, drift, forgetting) | inside pilot (G0 vs V) |
| 8 | Vedic principles (karma yoga, viveka, samatvam, abhyasa/vairagya) | old: verse in the prompt (done: no effect established). New: principles as learning rules (V, K-, S, A arms) | pilot queued |
| 9 | Like-minded individuals: a person with strong beliefs does not drift with the crowd | "strong core": anchor the update to the model's verified core (penalty for moving away from it) vs no anchor; measured by drift and forgetting under noisy/fake data | to build (after pilot) |
| 10 | Residual connections only point forward; why not backward? | gated backward connection (a later layer's state fed into an earlier layer on a second pass, gate starts at 0) vs none. Related prior work: Feedback Transformer, TransformerFAM | to build |
| 11 | Intuition / world model: RSSM | none vs a simple speed guesser vs a small RSSM trained on the loop's own logs, used to choose when and what to improve | to build |
| 12 | Two planes meeting: principle space intersecting the code space so the model knows when to improve | learned map situation -> principle (pairs from the checker's situations + the principle map), used as a signal in the loop vs none | to build (uses the pairs we now have) |
| 13 | Weight-space programming / AlphaTensor-style discovery: the model improves its own algorithms by RL | RL on the student with the checker's correctness + speed as reward (GRPO-style) vs supervised rounds only | to build |
| 14 | Online RSI in deployment (gate, version, rollback) | deployed agent absorbs its own verified work; rollback when validation drops | to build (after 4-7) |
| 15 | SCOOBY integration | MFU mode deploys the agent; verified kernels replace the made-up x1.25 | to build |

| 16 | Prune and build itself: the model removes parts that do not help and grows new capacity where it fails (a new kind of RSI) | per-block attribution of verified improvement -> prune blocks that do not contribute, grow function-preserving capacity (Net2Net-style neurons / new adapters) where failures cluster; every step gated by the checker on validation, versioned, rolled back if worse. Arms: none / prune only / grow only / prune + grow / model-proposed actions | to design + build |
| 17 | A fine-tuned small model beats a large LLM | our student vs GLM 5.3 Flash and other large models on the same official protocol (pass@1, fast_p vs eager AND torch.compile) | after the student is off the floor |

| 18 | Write kernels in another language: CUDA arm, and Rust (CubeCL / Rust-CUDA) | CUDA: same tasks + checker, student writes CUDA instead of Triton (KernelBench supports both). Rust: "low-data language transfer" - can a student that learned Triton write CubeCL kernels with very little Rust data? | after 8 Dec (Rust); CUDA after the Triton student works |

**Goal of the student (user, 3 Dec):** beat PyTorch and standard acceleration (torch.compile, FlashAttention,
Liger/Unsloth-style fused kernels), not just be correct. Consequences: (a) kernels copied from torch.compile can
only teach correctness, never beat torch.compile, so speed must come from checker-verified faster kernels, reward
for speed (idea 13) and search at test time; (b) baselines in every speed result: eager, torch.compile, and the
library kernel where one exists (FlashAttention via SDPA; Liger for RMSNorm/SwiGLU/RoPE/cross-entropy).

Not tested (decided): letting the model escape its sandbox to use the GPU on its own (safety; declined 2 Dec).

## Order (deadline: final presentation 8 Dec 2026)
1. Tonight: clean students, step B round 1, principle-gates pilot (ideas 1, 2, 4, 7, 8).
2. Next: D4 token-level distillation (3); per-block push (6); strong core (9).
3. Then: rounds 2-3 with GRU/LSTM/hard gates (5) and cumulative superposition (4); RL from checker reward (13).
4. Then: backward connection (10); RSSM (11); two planes (12); online RSI (14); SCOOBY (15).
5. Final: official KernelBench level 1 on the best versions.
Anything not finished by 8 Dec is reported as "not yet run", never as a result.

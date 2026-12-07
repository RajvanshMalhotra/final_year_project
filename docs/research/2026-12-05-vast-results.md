# Vast H100 results, 5 Dec 2026 (numbers copied from the run logs before the instance stopped)

Instance 64217091 (H100 SXM, unshared) stopped about 17:45 UTC, most likely out of credit. Raw files are on its
disk (/workspace) and were NOT copied out (the local backup loop wrote empty files). Everything below was read
from those files during the session; raw files to be recovered when the instance is restarted.

## Model under test
cgpadwick2020/qwen3-1.7b-triton-grpo-run10 (Qwen3-1.7B, SFT + GRPO on Triton kernels, Apache-2.0).

## Our protocol (strict checker, 20 validation tasks, 8 samples)
- our prompt: pass@1 70.6%, 18/20 tasks; card prompt: 69.1%, 17/20. Sibling 0.6B (card): 48.5%, 16/20.
- 14 real-model tasks (kernel_agent/real_tasks.py, real sizes): pass@1 22.3%, 4/14 tasks
  (RMSNorm 8/8, SwiGLU 8/8, causal depthwise conv 7/8, Conformer GLU+conv 2/8; 10 tasks 0/8).

## Speed of already-correct kernels (retime.py, timing on, unshared GPU)
- found model, 110 kernels: all still correct, 0 lazy; median 1.00x vs eager, 0.85x vs torch.compile;
  3 kernels >= 1.1x vs compile (all Softmax); worst LogSoftmax 0.02x, cumsum 0.03x, L2Norm 0.04x.
- GLM teacher, 145 kernels: median 1.18x vs eager, 0.98x vs compile; 28 >= 1.1x vs compile; best RMSNorm 1.52x.
- stopped at 294 kernels to free the GPU.

## Real fine-tuning step (bench_workload.py, Qwen2.5-Coder-1.5B, batch 4 x 2048, 3 rounds, one process per run)
| mode | tokens/s | vs eager | MFU | peak GB |
|---|---|---|---|---|
| eager | 32,734 | 1.00x | 30.7% | 61.2 |
| torch.compile | 35,253 | 1.077x | 33.0% | 48.7 |
| Liger kernels | 26,064 | 0.796x | 24.4% | 43.6 |

## Official KernelBench level 1: see 2026-12-02-kernelbench-protocol.md (fast_0 38%, fast_1 10% vs eager, 3% vs compile)

## Spiral RSI (kernel_agent/rsi_loop.py)
Smoke (8 train tasks, k=2, 12 own examples, code-only targets): sel 70 -> 75% (alpha 1.5 best of 1.0 61.1 /
1.5 75 / 2.0 72.5), test80 59.1 -> 56.4%, real 25 -> 21.4%. The sel gain is best-of-3 selection on 20 tasks.

spiral1 (128 train tasks, k=4, test80 k=1, full fine-tuning, code-only targets):
- round 0: sel 66.25%, test80 61.54%, real 21.43%
- round 1: train tasks solved 63.3%, 175 own examples, loss 0.073; candidates sel 36.25 / 10.0 / 0.0% for
  alpha 1 / 1.5 / 2 (46% of weights changed) -> REJECTED by the gate. Cause: the model replies
  "<think></think> Plan: ... ```python ...```"; training on the extracted code alone shifted that format
  (kernels lost `import triton.language as tl`; alpha 2: 59/80 replies had no code block).

spiral2 (same, but trains on the model's full own reply + LoRA r16, lr 1e-4; round 0 reused from spiral1):
- round 1: train solved 63.9%, 175 own examples, 23% of weights changed; candidates sel 68.75 / 71.25 / 67.5%
  -> alpha 1.5 accepted. test80 61.54 -> 58.97%, real 21.43 -> 19.64%.
- Reading: no collapse, but no held-out gain either (test80 standard error ~5.5 points at k=1). Round 2 was
  sampling (72/128) when the instance stopped.

spiral2 round 2 (after the restart; resumed from the round-1 model): train solved 65.2%, 171 own examples,
loss 0.031; sel 63.75 / 71.25 / 68.75% -> alpha 1.5 accepted (tie with round 1). test80 58.44%, real 17.86%.
Held-out curve over rounds 0-1-2: test80 61.5 -> 59.0 -> 58.4; real 21.4 -> 19.6 -> 17.9. Each step is within
noise, but all steps go down: self-training on everything the model already solves does not help it.
Round 3 of spiral2 was stopped; replaced by spiral3 (19:36 UTC): same start (round 0), 256 train tasks, trains only
on tasks solved in at most half of its 4 samples (--max-solve 0.5).

spiral3 (hard tasks only, --max-solve 0.5, 256 train tasks; same round 0):
- round 1: 47 own examples (hard tasks), sel 70.0 / 72.5 / 67.5 -> alpha 1.5 accepted; test80 56.41%, real 23.21%
- round 2: 35 own examples, sel 71.25 / 70.0 / 67.5 -> REJECTED (below 72.5); model stays at round 1
- round 3 sampling at 23:04 UTC.
Held-out after one accepted round: test80 61.5 -> 56.4 (down ~5, about 1 standard error), real 21.4 -> 23.2
(one more correct sample of 56). No reliable improvement from either self-training recipe.

## HPC pg6 (0.5B Qwen2.5-Coder-Instruct, repair pool, round 1, k=8, 20 validation tasks), pass@1 seeds 0 / 1 (mean)
base (untrained on Triton) 0%; G0 all fixes 15.0 / 13.1 (14.1); V verified fixes 16.3 / 12.5 (14.4);
K- final answer only 11.3 / 14.4 (12.8); S equal weight 12.5 / 9.4 (10.9); A0.5 10.0 / 10.0 (10.0);
A1.5 12.5 / 9.4 (10.9; stage score 1.37 / 1.64 vs ~2.4 for the rest: many more compile errors).
Paired tests pending (pgates analyze).

## HPC pg6 analysis (pgates analyze, paired permutation tests, 2 seeds x 20 tasks)
V vs G0 +0.3 pts (p 1.0); V vs K- +1.6 (p 0.12), stage score +0.14 (p<0.001); S vs V -3.4 (p 0.029);
A0.5 vs V -4.4 (p 0.061); A1.5 vs V -3.4 (p 0.029), stage score -0.93 (p<0.001). Five tests: only the stage-score
results survive a Bonferroni correction. Power check: ~25 tasks needed with 4 seeds to see 5 points.

## 6 Dec: GRPO inside the RSI loop (1.7B), first step (smoke, 8 tasks x 8 samples, speed reward)
763 s per step (too slow: 6 steps per round planned). Correct 30/64, wrong output 22, runtime error 12; median
speedup vs torch.compile of the correct ones 0.46x. Replies start "<think></think> Plan: ..." and reason about
layout/fusion. Run grpo1 started 23:31 UTC: 5 rounds x 6 GRPO steps, alpha 1.0, then the speed-plan prompt test.

## HPC pg6, 3 seeds x 20 tasks (6 Dec 06:40 IST; seed 3 crashed on the full shared disk, relaunched)
Mistake found: the first analyze call used the default seeds 0,1, so the "4-seed" log line was the 2-seed result.
Re-run with --seeds 0,1,2. Pass@1: base 0.0; G0 12.7; V 12.9; K- 12.9; S 10.4; A0.5 10.0; A1.5 9.8 (stage 1.56).
V vs G0 +0.2 (p 1.0), stage -0.09 (p 0.016); V vs K- -0.0 (p 1.0), stage +0.09 (p 0.001); S vs V -2.5 (p 0.029);
A0.5 vs V -2.9 (p 0.061); A1.5 vs V -3.1 (p 0.061), stage -0.86 (p<0.001).
Reading: verifying fixes (V) does not beat keeping all fixes (G0) on pass rate; re-weighting (S) and alpha
push (A0.5, A1.5) hurt. The only robust effects are on the stage score. Ideas 2/3/4/7/8 are NEGATIVE or NULL at 0.5B.

## grpo2 round 1 GRPO steps (1.7B, 8 tasks x 8 samples per step, speed reward), 6 steps in 50.6 min
correct rate 0.34 / 0.50 / 0.41 / 0.67 / 0.30 / 0.30 (each step draws different tasks, so not a trend);
median speedup vs torch.compile of the correct ones 0.97 / 0.83 / 0.98 / 0.05 / 0.05 / 1.00;
out-of-memory samples 8 / 12 / 17 / 8 / 13 / 5 of 64 (masked out of the advantage, but a waste of samples).
Reasoning check (84 logged best/worst replies of round 1): the "Plan" text talks about tiling and fusion
("fuse" in 29/84) but almost never about speed (bandwidth/coalescing/warps/bytes/"fast" in 1/84). Correct kernels
near 1.0x torch.compile were checked by hand: real Triton launches (no fallback to torch), on single elementwise ops
where torch.compile is already at memory bandwidth, so the speed term (0.5*log2 speedup ~ +0.01) barely separates
samples. Speed bias after one round: NOT visible. The reward is still driven by correctness.
Seed 3 abandoned: the shared HPC /home is full again (20 KB free at 07:10 IST, filled by other users). pg6 is final at 3 seeds.

## grpo2 round 1 REJECTED, then found INVALID (my mistake), rerun (6 Dec 01:59 UTC)
Gate: selection 66.25% (round 0) -> 52.5%, so rejected. Diagnosis of the 80 selection samples: 12 failures were
"CUDA error: out of memory" while copying inputs to the GPU (even re-checked alone), because the loop process still
held the GRPO-trained model and its caches (69 GB) during scoring. They hit tasks round 0 solved 4/4 (ReLU, Softmax,
RMSNorm, MinGPTNewGelu), so the drop is mostly ours, not GRPO's. Fix: rsi_loop frees the trained model before scoring
(`_free`). The round-1 row and logs were moved to runs/invalid_grpo2_r1_oom/ and round 1 restarted.
Budget: rounds cut to 3 (from 5) and the agent to 2 sampled + 2 refine tries per problem, so both finish before
the credit runs out (about 14:00 UTC).
Rerun of round 1 (fix verified: "GPU memory held by the loop after freeing: 0.1 GB"; 0 out-of-memory samples in
selection): GRPO 6 steps in 48 min, correct rate 0.34/0.47/0.42/0.64/0.48/0.42, median speedup vs compile of the
correct 0.99/0.90/1.00/0.76/0.22/0.82, OOM samples 8/10/13/0/3/0 of 64. Selection 55/80 = 68.75% vs 66.25% at
round 0 -> ACCEPTED (+2 samples of 80: within noise; the held-out official score decides).
OFFICIAL KernelBench L1 after GRPO round 1 (greedy one-shot, fp32, our H100 baselines):
all100 fast_0 38 -> 40%, fast_1 vs eager 10 -> 11%, vs compile 3 -> 2%, median speedup vs compile 0.917 -> 0.912.
held80 fast_0 33.75 -> 33.75%, fast_1 vs eager 8.75 -> 10%, vs compile 1.25 -> 1.25%, median vs compile 0.754 -> 0.72.
Per problem (all 100): gained 34, 42, 46, 49, 89; lost 3, 31, 98 (net +2, McNemar-type noise level).
Reading: one GRPO round (6 steps x 64 samples) does not measurably change official correctness or speed.

OFFICIAL KernelBench L1 after GRPO round 2 (accepted, selection 68.75% = round 1):
all100 fast_0 42% (r0 38, r1 40), fast_1 vs eager 10%, vs compile 3%, median vs compile 0.901.
held80 fast_0 36.25% (r0 33.75, r1 33.75), fast_1 vs eager 8.75%, vs compile 1.25%, median vs compile 0.676.
Trend after 2 GRPO rounds: correctness +2.5 points on the 80 held-out problems (2 problems; not significant at n=80),
speed vs torch.compile NOT improved (median falls 0.754 -> 0.676 among correct kernels).
Ops mistakes (6 Dec): the watcher exited on a network drop at 04:57 UTC, and the agent start script had a wrong
relative path, so GRPO ran into round 3 (killed at 08:26 UTC, partial, not scored). Agent started 08:26 UTC on the
round-2 model with 2 sampled + greedy + 2 refine tries per problem.

## 6 Dec 09:02 UTC: prompt test before a full agent run (user's idea: a detailed hardware system prompt)
The vague-prompt agent run (agent_best, started 08:26) was stopped in its generation stage (no tries scored).
Test now running: oneshot_expert = the GRPO round-2 model, greedy, one kernel per problem, official prompt PLUS the
expert system prompt (kernel_agent/expert_prompt.py: H100 principles + 3 verified worked examples, none of them an L1
problem). Control = rsi_grpo2_r2 official one-shot (same model, greedy, 4096 tokens, thinking off, same extraction):
all100 fast_0 42%, fast_1 vs compile 3%; held80 36.25% / 1.25%. Only the system prompt differs.
RESULT (all 100 L1, KernelBench eval_kernel_against_ref: 5 correctness trials, 30 timing trials; the official
re-score with 100 timing trials was stopped at 25/100 because it ran at ~60 s/problem):
expert system prompt WITH 3 worked examples: correct 31 vs 42 without (gained 26, 46, 52; lost 2, 3, 6, 7, 8, 9,
11, 13, 17, 27, 34, 38, 53, 79: mostly matmul problems, wrong values or shapes). Faster than torch.compile 4 vs 3,
faster than eager 11 vs 10 (control timings from the official 100-trial run, so slightly unequal).
Reading: the 1.7B model copies the tiled-matmul example onto other problems (as TritonBench saw for small models).
NEGATIVE for accuracy, no clear speed gain. Next (10:25 UTC): agent_principles = plain first tries, then 2
make-it-faster tries with the principles only (no examples) + measured time / % of the bandwidth limit.

## 6 Dec: agent with principles-only refine prompt (agent_principles), official L1

Setup: model rsi/grpo2_r2_a1.0; per problem greedy + 2 samples (plain prompt), then 2 refine/fix tries with
expert_prompt.PRINCIPLES + measured %-of-bandwidth feedback; fastest correct kept; official KernelBench
eval_from_generations (fp32, 1e-4, 5 correctness / 100 timing trials), H100 SXM baselines.

| run | tries/problem | fast_0 all100 | fast_1 eager | fast_1 compile | held80 fast_0 | held80 fast_1 compile | held80 median vs compile |
|---|---|---|---|---|---|---|---|
| control rsi_grpo2_r2 (greedy) | 1 | 42% | 10% | 3% | 36.25% | 1.25% | 0.676 |
| agent_principles | 5 | **49%** | **14%** | **9%** | 41.25% | **6.25%** | 0.983 |

Caveats: not same compute (5 tries vs 1), so this measures the AGENT (search + refine), not a better model. The
official re-score removes the winner's curse of picking the fastest internal timing. Internal timing split: samples
alone reached 5 problems faster than compile, the refine stage added 2 (refine beat the first correct kernel by >3%
on only 2 of 82 problems). Fast kernels checked by hand: 82 depthwise conv (1.74x compile) is a real direct
convolution (cuDNN fp32 depthwise is weak); 88 MinGPTNewGelu 9.0x eager / 1.16x compile is a real fused GELU (eager
launches ~8 elementwise kernels), so the earlier "9x outlier" is fusion, not a fake.

## 6 Dec 17:25 UTC, pre-registered before the run: TF32 numerics rule (agent_tf32)

Cause found by error grouping (kernel_agent/tf32_check.py): reference conv = cuDNN TF32 (round-to-nearest-even),
exact fp32 kernels fail 1e-4 by ~5e-4; 22 of the 51 never-correct problems failed only this way.
Test: L1 problems 50-87 (all conv problems), identical settings to agent_principles (same model, 2 samples + greedy,
2 refine, principles at refine) plus `--numerics` on every try; official KernelBench eval.
Primary metric: official correct count on 50-87, agent_tf32 vs agent_principles. Prediction: +8 to +15 problems
(upper bound 22; the rule must be followed and the rest of the kernel be right). Secondary: faster than compile on
50-87. Problems outside 50-87 are not re-run.

## 6 Dec 18:00 UTC: L2 chunk 1 (problems 1-25, official) and the pre-registered fix

l2_p1_25 (grpo2_r2, greedy + 1 sample + 1 refine, principles at refine): fast_0 = 1/25 (4%), the one correct kernel
(12_Gemm_Multiply_LeakyReLU) is a naive Triton GEMM at 0.03x eager. 75 tries: 47 large mismatches, 5 tiny, rest
crashes / interface bugs: the model rewrites conv/GEMM in Triton and gets indexing wrong.
Fix (`--l2-fuse`, expert_prompt.L2_FUSE): keep conv/GEMM as the PyTorch module call (cuDNN/cuBLAS, identical
numerics), fuse every follow-up op into one Triton kernel. Pre-registered: same 25 problems, same settings + --l2-fuse;
primary metric official fast_0 vs 1/25; secondary fast_1 vs eager and vs compile. The old L2 chunks 26-100 are dropped
(1/25 is not worth the credit); remaining chunks run with --l2-fuse.

## 6 Dec 18:30 UTC: contamination found and fixed: L2 tasks were in the training pool

grpo.task_pool() = synthetic tasks + ALL KernelBench L2 tasks (chosen when L1 was the only test set). So the GRPO
rounds trained (RL, task prompts + rewards, no reference kernels) on L2 problems: the r2 model (used by every agent
run) saw the L2 problems listed below in rounds 1-2. Consequences: L2 results of grpo2_r2 are reported twice,
"all 100" and "unseen by our training" (headline). L1 results are unaffected (L1 was never in the pool; 48 synthetic
near-copies of L1 removed since 6 Dec 00:00). Fix: expit.py and speed_dpo.py now drop L2 from the pool; the HPC
speed-DPO run was restarted without L2 (the first search, which included L2, is kept in old/ and not used).
Seen by grpo2_r2 in GRPO rounds 1-2 (35 L2 problems): 5, 6, 7, 11, 16, 19, 23, 28, 35, 36, 39, 41, 47, 49, 52, 55, 56, 57, 61, 63, 70, 71, 72, 75, 81, 82, 83, 89, 90, 91, 92, 93, 96, 99, 100. The other 65 are the clean L2 test set.

## 6 Dec 19:00 UTC: L2-style TRAINING set (level 7), KernelBench L2/L3 stay official tests

User decision: never train on KernelBench L2 or L3. kernel_agent/make_l2_test.py writes new problems of the same
kind and size (one heavy op: Conv2d/Conv3d/ConvTranspose2d/ConvTranspose3d/Gemm at L2 sizes, then a 2-4 op chain from
L2's vocabulary: activations, scaling, bias add, clamps, <=1 normalisation, <=1 reduction/pool), in KernelBench's file
format. Decontamination: any problem whose op sequence equals a KernelBench L2 or L3 problem name is dropped (synonyms
merged). 240 problems (seed 7): 55 Conv2d, 45 Conv3d, 39 ConvTranspose2d, 34 ConvTranspose3d, 67 Gemm; all 240 run
eagerly on the GPU (HPC H100). Training pools (expit, speed_dpo) = synthetic single-op tasks + these 240; no
KernelBench L1/L2/L3 problem. Known exposure that remains: the grpo2_r2 model saw 35 L2 problems during GRPO (listed
above), so its official L2 numbers are headlined on the 65 unseen problems.

## 6 Dec 19:20 UTC: TF32 numerics rule, RESULT: prediction failed

agent_tf32 vs agent_principles, L1 problems 50-87, official eval: 5 vs 4 correct (52, 53, 78, 79, 82 vs 51, 52, 53, 82).
Pre-registered prediction +8 to +15: NOT met (+1, within noise). Mechanism check (190 tries): the model used the
round_tf32 helper in only 26 tries (14%); with it 2 correct, 14 large errors, 5 still tiny; without it 59 tries still
failed by a tiny margin. So the cause is real (proved: RNE-rounded inputs match the reference with 0.0 difference) but a
system-prompt rule does not make the 1.7B model apply it. Literature: KernelBench-Verified already gives the baseline
TF32 for this reason (noted in checker.py), so the cause is a known issue, not our discovery.
Checker option KA_KB_NUMERICS=1 (TF32 reference conv + tolerance 1e-4) was tested and is NOT used: with our hidden
input scaling (x3, two shapes) it rejects problem 79, which the official eval accepts (diff 1.4e-3 vs official pass).

## 6 Dec 20:05 UTC: L2 fusion rule, RESULT: no effect (1/25 -> 1/25)

l2f_p1_25 (same 25 problems, same settings + --l2-fuse), official: fast_0 1/25, same naive GEMM kernel at 0.03x.
The model kept the heavy op as a PyTorch call in only 5 of 75 tries; 70 rewrote the conv/GEMM in Triton (41 wrong
numbers, 27 crashes, 2 correct). Second time today that a system-prompt rule is ignored by this RL-trained 1.7B model
(TF32: 14% use). Conclusion: instructions do not change its behaviour; it has to be TRAINED. Remaining L2 chunks
stopped to save credit; the RSI loop (expit2) started right after.

## 6 Dec 20:21 UTC: speed-DPO (HPC, shared H100), RESULT: no significant gain

Start model grpo10 (public round 0). Search on 96 training tasks (synthetic + L2-style, no KernelBench): 488 samples,
50.4% correct, 52 tasks with a correct kernel. Pairs: 172 (33 tasks), both correct, chosen >= 1.25x faster (median
gap 1.96x). DPO (LoRA r16, beta 0.1, +NLL, 1 epoch): reward accuracy 0.60.
Held-out 40 training-style tasks, 4 samples each, same seed, before -> after:
correct share 42.5% -> 37.5%; tasks with any correct 26 -> 22; faster than compile 4 -> 2 samples;
paired best speed on the 21 tasks correct in both: geo-mean 1.07x, 8 faster / 4 slower, sign test p = 0.39.
Verdict: not significant for speed, slightly worse for correctness. Timings on a shared GPU (noisy), n = 40 tasks.

## 6 Dec 21:20 UTC, pre-registered: teach the L2 habit by example (fuse_sft)

Data: 234 checker-verified solutions (kernel_agent/fuse_solutions.py) of the 240 L2-style TRAINING problems: heavy op
kept as the nn module call, every run of elementwise ops fused into one in-place Triton kernel, norms/reductions/pools
left in PyTorch. No KernelBench problem involved. Training: distill.train recipe B from grpo2_r2, 2 epochs, full reply
format (<think></think> Plan + code).
Tests (official KernelBench eval): (1) L2 problems 1-25 with the same agent settings as l2_p1_25 (baseline 1/25);
primary metric fast_0, secondary fast_1 vs eager / compile, and the share of tries that keep the heavy op in PyTorch
(baseline 5/75); (2) L1 greedy one-shot (rsi_loop.official) to detect damage (r2 baseline 42% all100).
Caveat: problems 5, 6, 7, 11, 16, 19, 23 of 1-25 were seen by GRPO (prompts + rewards); reported separately.
Update 21:40 UTC (user's design, replaces the single SFT above, still before any run): SFT on half A (117 solutions,
fixed seed split, fuse_sft.py), then GRPO (phase speed, 8 steps x 8 tasks x 8 samples) on half B ONLY (117 problems
whose solutions were never shown). Same two official tests after EACH stage. GRPO's default pool no longer contains
KernelBench L2; checker's lazy-kernel message made neutral (it used to say "move it into your kernel").

## 6 Dec 21:38 UTC: fuse SFT (half A), RESULT: L2 1-25 correct 1/25 -> 16/25 (official)

l2_fusesft_p1_25 (fuse_sft model = grpo2_r2 + SFT on 117 fused-epilogue solutions of L2-style TRAINING problems; same
agent settings as l2_p1_25), official KernelBench eval, H100 SXM:
fast_0 16/25 (64%) vs 1/25; fast_1 vs eager 11/25 (44%) vs 0; fast_1 vs compile 2/25 (problems 9 at 1.01x, 12 at
1.00x: ties); median speedup of correct kernels 1.02x eager, 0.64x compile.
Unseen by our training: 11 of 18 correct (61%); seen in GRPO (5,6,7,11,16,19,23): 5 of 7.
Checked by hand: every correct kernel keeps conv / ConvTranspose / GEMM in PyTorch and fuses part of the epilogue in
Triton (1-9 Triton ops per kernel); some fuse little (8, 17: one op) and leave norms / pools in PyTorch. Best vs
eager: 2 (1.92x), 16 (1.64x), 21 (1.37x), 7 (1.33x), 1 (1.25x).
Pending: L1 damage check (r2 = 42%), then GRPO on half B and the same two tests.

## 6 Dec 22:30 UTC: fuse SFT damaged L1 (42% -> 8%); fix pre-registered

Official L1 greedy of fuse_sft: fast_0 8% (r2: 42%). Cause (read the kernels): the model now applies the L2 template
everywhere: it calls the PyTorch op (torch.relu, torch.matmul, self.ln) AND then a fused Triton kernel, so the op is
applied twice (50 output mismatches). Full fine-tuning on 117 narrow examples changed 58% of the weights: catastrophic
forgetting. GRPO stage stopped (it would have built on the damaged model).
Fix (v2): LoRA r16 (KA_LORA=16) instead of full fine-tuning + replay: the 117 fused examples mixed with the model's own
correct native replies on synthetic single-op tasks (GRPO logs, <= 3 per task, no KernelBench). Same two official
tests. Gate: GRPO on half B runs only if L1 fast_0 >= 38% (r2 42%, round 0 38%).

## 6 Dec 23:15 UTC: outcome-conditioned steering (user's idea), HPC, RESULT: not proven

Round-0 model, directions from 483 labelled kernels on 96 training tasks, test on 40 OTHER training tasks.
Gate 1 (signal): probe on kernel-writing states predicts crash / wrong / correct 65% vs 43% majority (layer 8);
state before writing predicts task solved 78% vs 65% (layer 14, 40 tasks, about +-7). Passed, modestly.
Gate 2 (steer "failed -> correct" at layer 14, 160 kernels per setting): alpha 0: 41.9% correct, 22 tasks;
alpha 1: 44.4%, 24 tasks, crashes 24 -> 19; alpha 2: 36.3%, 21 tasks. Inverted U: a gentle push may help a little
(+2.5 points, within noise of about +-4), a strong push hurts. Not a proven gain at this sample size.

## 6 Dec 23:45 UTC, pre-registered: v3 (more examples + stronger training), pick rule fixed in advance

v2 (LoRA r16 + replay): official L2 1-25 6/25 (v1 16/25, r2 1/25); L1 result pending.
v3 data: best checked solution per L2-style training task (sft_rows_v3.jsonl, 240 tasks: 173 full fusion of
norms / reductions / pools, all 173 correct, median 0.98x compile on the shared HPC GPU, 82 faster than compile; 67
elementwise fusion), 50/50 split BY TASK (half A for SFT, half B kept unseen for GRPO), + replay (own correct
synthetic single-op replies).
  v3a: full fine-tuning, 2 epochs.   v3b: LoRA r64 (alpha 128, all linear layers), lr 2e-4, 3 epochs.
Both: official L2 1-25 + official L1 greedy. Pick rule: among variants with L1 fast_0 >= 38%, the highest L2 fast_0
(ties: higher L1). If none passes, no GRPO. Winner -> GRPO 8 steps on half B -> same two tests.

## 7 Dec 00:10 UTC: v2 (LoRA r16 + replay) L1 RESULT: forgetting prevented

Official L1 greedy one-shot: fuse_sft2 40% all100 (r2 42%, v1 8%), held80 32.5% (r2 36.25%); faster than compile 8%
(r2 greedy 3%), faster than eager 12% (r2 10%). So LoRA + replay keeps L1 within noise but keeps less of the L2 gain
(6/25 vs v1 16/25). v3a / v3b running to get both.

## 7 Dec 00:50 UTC: v3a L2 and the HPC interpolation sweep (partial)

v3a (full fine-tuning + replay, v3 data: 120 half-A solutions of which most full fusion): official L2 1-25 6/25
correct, 5/25 faster than eager, 2/25 faster than compile, median 1.05x eager / 0.64x compile. Same correct count as
v2 and far below v1 (16/25): adding replay and the harder full-fusion solutions did not keep v1's gain. L1 pending.
WiSE-FT sweep on the HPC (round-0 model + full SFT on half A elementwise solutions; our checker, correctness only):
lam 0: L1-style selection pass@1 70%, held-out L2-style 15% (9/30 tasks); lam 0.25: 72.5%, 11% (8/30);
lam 0.5: 52.5%, 82% (28/30). lam 0.75 / 1 pending. Interpolation trades the two skills smoothly; no free point yet.
Backups (private HF repo raj0002/scooby-kernel-models): v1_fuse_fullft and r2_grpo uploaded (6 files each).

## 7 Dec 01:10 UTC, pre-registered: steering v2 (bigger, paired)

Same directions (round-0 model, layer 14, failed -> correct, from the 96 search tasks). 80 NEW training-style tasks
(synthetic + L2-style, never used for directions or gate 1), 4 samples each, alpha 0 / 0.5 / 1, same sampling seed
for every alpha. Primary: paired sign test per task (correct count at alpha vs alpha 0), p < 0.05 = proven gain.
Secondary: correct share, crashes. Runs on the HPC after the interpolation sweep, before the HPC RSI loop.
v3a official L1 (7 Dec 01:57 UTC): 40% all100, held80 32.5%, faster than compile 4%. So v3a = v2 on both levels
(L2 6/25, L1 40%): replay keeps L1 but both replay variants lose most of v1's L2 gain. RSI round 1 now runs on Vast
(user priority), v3b after it if credit remains.

## 7 Dec 03:05 UTC, pre-registered: steering on the OFFICIAL benchmark

Round-0 model (grpo10) + steering (layer 14, failed -> correct direction from the 96 training search tasks), alpha =
whichever of 0.5 / 1 had more tasks better than worse in steering v2's paired test (tie: 0.5). Official KernelBench
L1, all 100 problems, official prompt, greedy, official eval (fp32, 1e-4), run on the HPC: correctness (fast_0) only,
because the shared HPC GPU makes official timing invalid. Compared with the same model's official L1 without
steering (grpo10_l1: 38%, Vast). Difference reported with the problems gained / lost.

## 7 Dec 03:50 UTC: RSI round 1 (expit2), OFFICIAL RESULT: worse

Gate (20 selection tasks x 4 samples = 80, noise ~+-5): full 77.5% vs current 67.5% -> accepted. Official KernelBench
L1 of the accepted model: **31% correct (r2: 42%)**, held80 26.25% (36.25%), faster than eager 9% (10%), faster than
compile 4% (3%); 6 problems gained, 17 lost. The small decision test picked a worse model (as the user warned).
Other candidates on the small test (not trustworthy): pruned 65%, layers 70% (all 4 blocks), GLM teacher 35%.
Likely cause: full fine-tuning on 18 examples (several L2-style fused kernels) moved 22% of the weights: the same
forgetting as v1. Changes for the HPC RSI run (before it starts): LoRA r16 instead of full fine-tuning, decision test
4x bigger with a paired task-level sign test (--sel-extra 60), official L1 as the final word for every accepted round.

## 7 Dec 04:00 UTC: steering v2 RESULT (properly sized): no effect; layer scan

Steering v2 (80 new tasks x 4 samples = 320 per setting, same seed, paired by task): correct 30.0% (alpha 0),
30.9% (0.5), 31.25% (1); paired: alpha 0.5 10 tasks better / 9 worse (sign test p = 1.0), alpha 1 11 / 10 (p = 1.0).
Verdict: no detectable effect of the failed -> correct direction at layer 14. Official L1 with alpha 0.5 is being
scored (HPC, correctness only) for the record.
Layer scan (all 28 layers, probe trained on 96 search tasks, scored on 157 kernels of 40 other tasks; baseline 43.3%):
correctness probe peaks at layers 6-11 (0.65-0.656), lower at 1-5 (~0.57-0.59) and 12-28 (0.535-0.637): the
"will this kernel be correct" signal is strongest in the early-middle layers (blocks 0-1 of 4). Fast-vs-slow probe is
~0.82-0.88 at EVERY layer including layer 1 (baseline 0.5): it reads which operation the task is (some ops are
inherently fast vs torch.compile), not the quality of the code, so it is not evidence of a "speed direction".
Fix found: KernelBench's eval needs the `modal` package (imported at module top); installed on the HPC before the
HPC RSI run, whose accepted rounds are scored on official L1.

## 7 Dec 04:15 UTC, pre-registered: steering v3 (fairer test of the user's idea), runs after the HPC RSI

Round-0 model, layer 8 (inside the 6-11 band of the layer scan). Directions from the 96 search tasks only, built from
SAME-TASK contrasts: per task mean(correct) - mean(failed) states, averaged over tasks (task identity cancels);
separate crash->correct and wrong->correct directions. Arms on the same 80 new tasks x 4 samples, same seed:
none / plain (failed->correct push for every task) / conditional (probe on the state after reading the problem
predicts crash / wrong / correct; matching push or none). alpha 1. Primary: paired sign test per task vs none,
p < 0.05 = effect. If an arm shows an effect: official L1 with that arm (correctness, HPC).
Correction (7 Dec 04:25 UTC, before any v3 run): steering v1/v2 were NOT the agreed design (cross-task centroids, one
layer, no diagnosis); their null result tests that shortcut, not the user's idea. v3 now implements all three agreed
transitions: crash->correct, wrong->correct, and slow->fast (same-task faster minus slower correct kernels) when the
probe predicts the kernel will already be correct. Secondary metric added: median speed vs compile of correct kernels.

## 7 Dec 04:45 UTC, pre-registered: faithful prune-and-grow (idea 16) in the HPC RSI run

Replaces the magnitude-pruning proxy (keep the 20% largest update entries), which never measured whether a weight
helps. contrib.py: the round's update is split into 56 units (28 layers x attention/MLP). Contribution of a unit =
margin(with full update) - margin(update without that unit), margin = NLL(failed kernels) - NLL(correct kernels) on
up to 100 + 100 of the starting model's own kernels from held-out training-style tasks (excluding the round's tasks).
pruned_c = update kept only in units with contribution > 0. grown = the round retrained with LoRA rank 64 in the
top-quarter units and rank 8 elsewhere. Candidates per round: full, pruned_c, grown, layers (layer scan), teacher;
decision test 80 tasks x 4 samples with paired sign tests; official L1 (correctness) for the accepted model.
v3b official L2 1-25 (7 Dec 04:31 UTC): 7/25 correct, 6/25 faster than eager, 1/25 faster than compile, median 1.14x eager / 0.55x compile (v2 6/25, v3a 6/25, v1 16/25). L1 pending.

## 7 Dec 04:50 UTC: steering v2 (shortcut, alpha 0.5) on OFFICIAL L1; prune-grow smoke; HPC RSI restarted

Official KernelBench L1 (HPC, correctness only) of round-0 + steering v2 (cross-task direction, layer 14, alpha 0.5):
29% all100, held80 26.25%. Same model without steering, official (Vast): 38%. The shortcut steering HURTS on the
official benchmark (-9 points; greedy generation on two machines, so small differences can also come from hardware).
This is the shortcut, not the agreed design (v3, queued).
Prune-grow smoke test passed but every unit's contribution was exactly 0: a LoRA update from 1 epoch on 3 examples
rounds away in the bf16 merge. The real round trains on ~18 examples, so 1 epoch risks the same; HPC RSI restarted
with --sft-epochs 3 (before its first training step).
v3b official L1 (7 Dec 05:29 UTC): 41% all100 (r2 42%), held80 37.5% (r2 36.25%), faster than eager 11% (10%),
faster than compile 6% (3%). So v3b keeps L1 (within noise) AND improves on v2 / v3a for L2 (7/25 vs 6/25): the best
single model that does both so far. Gate (L1 >= 38%) passed -> GRPO on the unseen half B started 05:29 UTC.
GRPO on v3b (half B, 8 steps x 8 tasks x 8 samples, 06:32 UTC): per-step correct rate 0.56 / 0.73 / 0.66 / 0.38 /
0.52 / 0.58 / 0.56 / 0.92, median speed of correct kernels 0.92-1.03x compile (training-time timings). Steps sample
different tasks, so no trend can be read from this; LoRA changed 3.5% of weights. Official L2 1-25 and L1 running.

## 7 Dec 09:10 UTC: results overnight

**GRPO on v3b (half B, 8 steps), official L2 1-25** (recovered from the GitHub stream; Vast credit ran out ~07:50
UTC before its official L1 finished): 7/25 correct (unseen 5/18), 5/25 faster than eager, 1/25 faster than compile,
median 1.14x eager = same as v3b (7/25). GRPO added nothing measurable at this size.
**HPC RSI round 1** (round-0 model, LoRA r16 3 epochs, 20 training examples from 48 searched tasks; decision test
80 tasks x 4 = 320 samples, paired vs current 42.81%):
full 42.19% (12 better / 15 worse, p 0.70); pruned by measured contribution 40.94% (11/17, p 0.34; 55 of 56 units had
a small positive contribution, so it is nearly the full update); grown 40.62% (9/13, p 0.52); layers from the layer
scan (blocks 0-1) 44.37% (11/12, p 1.0); GLM teacher 33.12% (13/33, **p 0.0045: significantly worse**).
Gate: best score = layers, but more tasks worse than better -> rejected, rollback. Verdict: no candidate improves the
model; the teacher data significantly hurts.
Diagnosis: each round trains on ~20 best kernels (39% of samples correct on 48 tasks), whose median speed is 0.48x
compile: too little and too weak a signal to move a 1.7B model measurably in one round. Next (pre-registered): one
RSI round with 3x the search (144 tasks), teacher candidate dropped (significantly harmful), everything else equal;
runs after steering v3 (now running on the HPC). Round 2 of the small design stopped (it would repeat the null).

## 7 Dec ~13:30 UTC: steering v3 (the agreed design) RESULT: no correctness effect

Round-0 model, layer 8, same-task contrastive directions (failed 30 task pairs, crash 10, wrong 28, slow->fast 52),
80 new tasks x 4 samples, same seed per arm. Probe plan for the conditional arm: crash 7 tasks, wrong 45, correct 28
(-> slow->fast push).
| arm | correct | tasks solved | crashes | paired vs none | median speed of correct vs compile |
| none | 29.69% | 35 | 60 | - | 0.24x |
| plain (failed->correct) | 29.38% | 36 | 69 | 8 better / 7 worse, p 1.0 | 0.33x |
| conditional (crash/wrong->correct, slow->fast) | 28.75% | 36 | 61 | 10 / 11, p 1.0 | 0.31x |
Correctness: no effect (p = 1.0 both arms). The median speed of correct kernels is higher with steering
(0.33x / 0.31x vs 0.24x) but this is unpaired (different kernels are correct in each arm) and the per-kernel timings
were not saved, so it is a hint, not a result. Conclusion: activation steering of a 1.7B kernel model does not change
whether its kernels are correct, in the agreed design either; a paired speed test would be needed for the speed hint.
Pre-registered paired speed test for steering v3 (7 Dec 15:10 UTC): re-check and time all 960 saved gate3 kernels on
the same GPU (checker's interleaved timing); per task, best speed vs compile among correct kernels, plain and
conditional vs none, on tasks correct in both arms. Primary: sign test on tasks >5% faster vs >5% slower; secondary:
geometric-mean speed ratio. Shared HPC GPU: relative (same-task, interleaved) comparison only. Runs after the RSI round.

## 7 Dec 15:30 UTC, pre-registered: bad -> correct, LEARNED (fixtrain.py)

Literature check: Tahimic et al. 2025 (arXiv 2510.02917) find SAE "incorrect code" directions detect bugs well
(F1 0.82) but steering along them fixed 4.04% of errors and corrupted 14.66% of code: consistent with our computed-
direction nulls (v2, v3). Methods that LEARN the intervention do better in the literature: ReFT/LoReFT (Wu et al.
2024, learned low-rank interventions on hidden states), BiPO (Cao et al. 2024, steering vector trained with a
DPO-style objective), LoFiT (Yin et al. 2024, learned head offsets at probe-selected heads).
Test (HPC, after the speed test): round-0 model; test set = every failed kernel of steering v3's "none" arm (80 tasks
never trained on) with its checker feedback; one fix try per arm, same seed. Arms: base / LoRA r16 trained 3 epochs on
94 verified repair pairs (synthetic training tasks) / BiPO steering vector at layer 8 trained on the same pairs
(model frozen). Primary: fixed share, paired per failure (McNemar exact test vs base).

## 7 Dec 16:00 UTC, pre-registered: mixture of LoRA experts with a representation router (user's idea)

Literature: LoRAMoE (2312.09979), MixLoRA (2404.15159), Mixture-of-LoRAs (2403.03432), SLIM (2410.07739): routed LoRA
experts reduce forgetting. Ours (moe.py): round-0 model; LoRA rank 8 experts only in layers 6-11 (layer scan): A own
correct single-op kernels, B best fused L2-style solutions, C verified repair pairs; router = logistic probe on the
layer-8 state of the official prompt (A vs B training problems), top-1. Control: one shared LoRA rank 24 on A+B+C
(same layers). Official KernelBench (HPC, correctness): L1 100 and L2 1-25, greedy, for base, shared, moe.
Question: does routing keep L1 at the base level while gaining L2 (where a single shared update trades one for the
other)? Primary: L1 correct and L2 correct, moe vs shared vs base.
Change before any MoE run (7 Dec 16:20 UTC): experts rank 32 each in ALL layers (user's 'spread throughout the network'; rank 8 in layers 6-11 too small for the fusion skill, and routing removes the forgetting risk of big experts); shared control rank 96 (same total).

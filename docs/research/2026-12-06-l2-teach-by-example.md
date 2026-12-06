# How we took KernelBench Level 2 from 1/25 to 16/25 (6 Dec 2026)

**Result (official KernelBench eval, H100 SXM, problems 1-25 of Level 2):** correct kernels 1/25 -> **16/25**;
faster than eager PyTorch 0 -> **11/25**; median speed of correct kernels 0.03x -> **1.02x eager** (0.64x torch.compile).
Same model size (Qwen3-1.7B), same agent, same settings, one change: what the model was trained on.

## 1. The problem
Level 2 problems chain one heavy operator (Conv2d/3d, ConvTranspose, GEMM) with cheap follow-up ops (bias add,
activations, scaling, clamps, norms, pools). Our agent scored **1/25**: in 70 of 75 tries the model rewrote the whole
convolution in Triton by hand and got the index arithmetic wrong (41 wrong outputs, 27 crashes). The one correct
kernel was a naive Triton GEMM at 0.03x eager.

## 2. What did NOT work: telling the model
- A prompt rule "keep the heavy op on cuDNN/cuBLAS, fuse the rest" (`--l2-fuse`): **1/25 again**; the model kept the
  conv in PyTorch in only 5 of 75 tries.
- The same pattern on Level 1: a TF32 numerics rule was used in 14% of tries (4 -> 5 of 38 conv problems).
- Lesson: this RL-trained 1.7B model **ignores instructions** that go against its habits.

## 3. Diagnosis: where the habit came from
- The model was trained (public KernelBook SFT + GRPO) to put the whole computation into Triton.
- Our own checker made it worse: when little GPU time was in Triton it said "most work still runs in PyTorch: move it
  into your kernel", so GRPO rewarded rewriting cuDNN convolutions. (Message made neutral on 6 Dec.)

## 4. The fix: teach the habit by example
**Origin: the user's idea to learn from optimised compiler / library code.** We inspected what torch.compile (Inductor)
generates for an L2-style problem: it never rewrites the convolution; it calls cuDNN (`extern_kernels.convolution`)
and then runs ONE fused Triton kernel for the whole epilogue. That is the strategy our model lacked. Its raw output
could not be used as training data (symbolic index algebra, compiler-only runtime, kernels compiled from strings,
which our checker bans), so we copied the compiler's STRATEGY, not its code, as clean generated solutions:
1. **New training problems, same kind as L2** (`kernel_agent/make_l2_test.py`): 240 problems = one heavy op at L2
   sizes + a 2-4 op chain from L2's vocabulary. **Decontaminated**: any problem whose op sequence matches a KernelBench
   L2 or L3 problem is dropped. KernelBench L1/L2/L3 stay untouched official test sets.
2. **Reference solutions written automatically** (`kernel_agent/fuse_solutions.py`): the heavy op stays the PyTorch
   module call (cuDNN/cuBLAS: near the hardware limit and numerically identical to the reference); every run of
   elementwise ops becomes ONE in-place Triton kernel (1-D grid, masked tail, per-channel bias index); norms /
   reductions / pools stay PyTorch calls. torch.compile writes the same structure, but in machine form (symbolic index
   algebra, compiler-only runtime, kernels compiled from strings), so we wrote it as clean code instead.
3. **Verified**: every solution passed our strict checker (hidden values x1/x3/x0.01/negative, two shapes, train and
   eval mode): **234 of 240** (the 6 others had nothing to fuse).
4. **Native reply format**: each example is the model's own style (`<think></think>` + a one-paragraph plan + code), so
   training does not shift its output format (format shift collapsed an earlier run, spiral1).
5. **User's design: SFT on half, GRPO on the other half.** SFT on 117 solutions (half A, fixed seed split; 2 epochs,
   about 1 minute on the H100). GRPO on the other 117 problems (half B, solutions never shown) follows, so the RL stage
   learns from the model's own attempts on unseen problems.

## 5. How it was measured
- Official KernelBench `eval_from_generations` (fp32, tolerance 1e-4, 5 correctness + 100 timing trials), baselines
  timed on the same GPU. Same agent settings as the 1/25 run (greedy + 1 sample, 1 refine try).
- Pre-registered in `2026-12-05-vast-results.md` before the run.

## 6. Checks on the result
- **Not memorisation**: problems never seen in any of our training: 11 of 18 correct (61%). (7 problems of 1-25 were
  seen as prompts in last night's GRPO: 5 of 7 correct.)
- **Not fakes**: all 16 kernels read by hand. Each keeps conv/GEMM in PyTorch and fuses part of the epilogue in real
  Triton (1-9 Triton ops). Some fuse only one op and leave norms/pools in PyTorch: correct, small gain.
- Best vs eager: problem 2 1.92x, 16 1.64x, 21 1.37x, 7 1.33x, 1 1.25x.

## 7. Limits (say these in the presentation)
- 25 problems (problems 1-25 only); the rest of L2 not yet run with this model.
- Not faster than torch.compile yet (2 ties): compile fuses more (norms, pools); that is the GRPO stage's job.
- Training changed 58% of the weights: the L1 damage check (r2 = 42%) must pass before this model replaces the old one.

## 8. The general lesson
For a small RL-trained model, **instructions don't change behaviour; examples do.** Cheap, automatically generated,
checker-verified examples of the right strategy on *decontaminated* look-alike problems moved the official score more
than any prompt, more data from a big teacher, or speed-DPO did today.

## 9. Next step of the same idea (closes the gap to torch.compile)
Our examples leave GroupNorm / InstanceNorm / pools / reductions as separate PyTorch calls; torch.compile fuses those
too (median of our correct L2 kernels: 0.64x compile). Next: read Inductor's strategy for norms and reductions, extend
`fuse_solutions.py` to write clean fused versions (per-group statistics + normalise + epilogue in one or two kernels),
verify, and train again; still on the decontaminated L2-style training problems only.

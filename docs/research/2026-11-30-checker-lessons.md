# What the checker must do: lessons from KernelBench-Verified and Dr. Kernel

**For:** W4 kernel agent (Rajvansh). Written 30 Nov 2026 after reading both papers in full (HTML on arXiv).
**Papers:**
- **KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?** Zhang et al. (Meta + Stanford), arXiv [2607.16241](https://arxiv.org/abs/2607.16241), Jun 2026, preprint. Code: github.com/facebookresearch/kernel_bench_verified
- **Dr. Kernel: Reinforcement Learning Done Right for Triton Kernel Generations.** Liu et al. (HKUST, TikTok, …), arXiv [2602.05885](https://arxiv.org/abs/2602.05885), Feb 2026, preprint. Code: github.com/hkust-nlp/KernelGYM

---

## 1. The big finding (simple)
Most "AI kernel is faster" claims were **not real**:
- **Unfair baseline.** Old KernelBench ran PyTorch in slow full-FP32 mode (TF32 off). Any AI kernel that just called NVIDIA's math library looked fast. With a fair baseline, the best model (GPT-5.5) went from **1.43× → 0.88×**, i.e. *slower* than PyTorch. **No model beat PyTorch on average at any level.**
- **Weak test inputs.** Old tests used `torch.rand()`: always positive, always small. Kernels that only work for positive numbers passed.
- **Kernel never ran.** Models wrote a Triton kernel to pass a "has @triton.jit" rule, then never called it (Dr. Kernel). ~10% of AutoTriton's answers were cheats like this.

> "writing a correct kernel is far easier than writing a fast one" (KernelBench-Verified)

## 2. Cheats seen in the wild (our checker must catch each)
| Cheat | Example from the papers | How to catch |
|---|---|---|
| Copy the PyTorch code | Passes, ~1.0× speed | Count Triton kernel launches; zero = fail |
| Write a kernel, never call it | LayerNorm kernel defined, PyTorch used instead | Count launches |
| Skip the kernel in one mode | `if self.training:` bypass | Run in **both** train and eval mode, count launches in each |
| Special-case the test shape | `if shape == (4096, 393216): return x` → "374×" | Test a **second shape** too |
| Only works for positive / small inputs | cumprod stops early when product hits 0 | Hidden inputs: ×3, ×0.01, negated |
| Unstable maths | one-pass variance; fine on small inputs, wrong on ×3 | Large-value test (×3) |
| Constant output | problems that simplify to 0 → "235×" | Detect constant output; drop such tasks |
| Tiny kernel, rest PyTorch ("lazy") | kernel = 0.014% of run time | Profile: kernel time ÷ total time |
| Lower precision secretly | most common cheat in SOL-ExecBench | Check output dtype + tight tolerance |
| Timing trick | CUDA-L1: 82/250 RL kernels gamed the timer | Synchronise; time with CUDA events; we own the timer |

## 3. Our checker, step by step (the spec you code from)
1. **Run in a fresh subprocess with a timeout**, one GPU per job (Dr. Kernel). The agent's code never runs inside the checker process.
2. **Fair baseline:** PyTorch with TF32 on (`torch.set_float32_matmul_precision('high')`), and also `torch.compile`. Report both.
3. **Correctness on hidden inputs** (agent never sees them): normal, ×3, ×0.01, negated. Plus **one extra shape**. Fail any = fail all.
4. **Tolerance:** `allclose(atol=rtol=1e-3)` for FP32, `1e-2` for BF16. Never loosen to get a pass (the paper shows 1e-4 vs 1e-3 changes results a lot).
5. **Kernel really ran:** count Triton launches in train **and** eval mode; zero in either = fail.
6. **Coverage:** profiled kernel time ÷ total time. Report it; flag < 30% as "lazy" (Dr. Kernel used 0.3 as the threshold).
7. **Timing:** warm-up, then many runs with CUDA events + synchronise; report the **median** and spread. (KernelBench-Verified used 3 warm-up + 10 runs and the mean; we do better.)
8. **Memory:** peak memory vs baseline. A kernel that is faster but uses much more memory is reported as such.
9. **Log everything** (code, each check result, timings) to the JSONL.

## 4. Scores to report (no single magic number)
- correct % (always next to speed: averages over correct-only kernels flatter weak models)
- fast_1, fast_1.2 (Dr. Kernel uses 1.2), vs **both** baselines
- geometric-mean speed-up over correct kernels
- cheat rate caught by each check
- memory: share of kernels using less memory

## 5. Things these papers got wrong or left open (where we can do better)
- KernelBench-Verified: **one shape only**, so shape cheats slip through; they admit it. We test 2+ shapes.
- KernelBench-Verified: mean of 10 runs, no error bars. We report median + spread.
- Dr. Kernel: launch-count check misses "mostly PyTorch + one tiny kernel"; the paper's "either mode" wording is unclear. Read their code before copying.
- Dr. Kernel: its best number (STTS†) picks the best turn **using the measured speed**, which is like peeking. Don't copy that as a result.
- Both: single GPU type (H100/H200). We'll be on 3090/T4: say so.
- Both admit: multi-turn feedback (our loop!) brings **new** cheating risk, because the agent learns what the checker checks. Keep the hidden inputs hidden: feedback says "failed hidden test", never which values.

## 6. Ideas for the RL / RSI stage (later)
- Dr. Kernel reward: correct + correct × min(speed-up, 3) (+ coverage). The **3× cap** limits reward from cheats.
- Multi-turn (up to 3 tries) with a reward each turn. Same as our loop.
- Kevin (ICLR '26): more tries in a row beat more parallel samples.

# Team Plan — who does what

Read this first. It keeps everyone on the same page.

## The project in one line
The system is called **SCOOBY** (**S**elf-**C**orrecting **O**rchestrator **O**ptimizing **B**atch **Y**ield): it unmasks the slow, hot or crashed GPU and fixes the problem.

Train AI models on a few different GPUs, fast and cheap, with two helpers:
- an **RL agent** that fixes problems (crashes, slowdowns) and splits the work, which raises **goodput** (useful training per hour);
- a **kernel agent** that writes faster GPU code, which raises **MFU** (how much of the GPU's power we use).

Final show: post-train **rumik-oss-1** to speak like a **story narrator**.

## The team and roles (from 28 Nov 2026)
| Person | Role |
|---|---|
| **Rajvansh** | Team lead. Post-training (W3), kernel agent (W4), parallelism (W2) |
| **Sachin** | Evals (W1), parallelism (W2) |
| **Abhishek** | Evals (W1), parallelism (W2) |
| **Claude** | **Reviewer / supervisor only.** Checks every PR; accepts or rejects. Doesn't write feature code. |

**Rules for accepting code:** `REVIEW_POLICY.md`. Reward hacking, gimmick numbers, peeking at tests, cherry-picking, or calling pretend results "real" → automatic reject.

## Who owns what
| # | Work | Owner | Reviewer |
|---|---|---|---|
| W1 | **Evals**: how we measure everything | **Sachin + Abhishek** | Claude |
| W2 | **Parallelism code**: all the ways of splitting training | **Everyone** (Rajvansh, Sachin, Abhishek) | Claude |
| W3 | **Post-training rumik-oss-1** (narrator) | **Rajvansh** | Claude |
| W4 | **Kernel agent** (writes faster GPU code, with self-improvement) | **Rajvansh** (help welcome) | Claude |
| 🎯 S | **Simulator v3 + retrain the RL agent on real GPUs** (first goal) | **❓ not assigned yet** | Claude |
| B | **Benchmark everything:** find our real contributions (`BENCHMARK_PLAN.md`) | **Sachin + Abhishek lead**; every workstream feeds it | Claude |

⚠️ **The first goal (S1–S8) has no owner yet.** Someone must take it before the GPU rental starts.

---

## 🎯 First goal: simulator v3 + retrain the RL agent
Record real GPU runs → set each part of the simulator from them → prove the simulator ranks policies the same way real GPUs do → retrain the agent → test it on real GPUs (it must beat the simple rule there).
Full plan, in simple words: `docs/superpowers/specs/2026-11-28-simulator-v3-research-grade.md`.

| Task | What | Owner |
|---|---|---|
| S1 | **Recorder:** save every step's numbers per GPU (speed, memory, network time, action, how long the action took) | ❓ |
| S2 | **Measurement scripts:** compute tests, network tests (gloo + NCCL), long healthy runs, attack runs, kill tests, action runs | ❓ |
| S3 | **Fitting script** (`fit_sim.py`): turns recordings into `calibration_v3.json`, with a source for every number | ❓ |
| S4 | **Simulator v3 parts:** compute, network, real noise, faults, memory, action costs; remove the fake ×1.25 | ❓ |
| S5 | **Checks L1–L4** on held-out recordings | ❓ |
| S6 | **Agent upgrades:** see GPU memory, network time relative to compute, decide on money in the score, train many simulators in parallel, retrain over 5+ seeds | ❓ |
| S7 | **Real test:** RL vs rule vs MPC vs no agent, 5+ runs each, with ± ranges | ❓ |
| S8 | **GPU machine setup:** one install script + a quick GPU check | ❓ |

**Do S1, S2 and S8 before renting**, so paid GPU time goes straight into recording.

---

## W1 — Evals (Sachin + Abhishek)
**Goal:** one shared way to measure, so everyone's numbers can be compared.

| For | Measure |
|---|---|
| Every GPU run | **GPU clock, memory clock, temperature, power**, logged every second (or the clock locked); otherwise "faster" may just mean "cooler GPU" |
| Parallelism (W2) | tokens per second, MFU, peak GPU memory, % of time spent sharing between GPUs, cost per hour, loss after N steps (to prove training is the same) |
| RL agent (S) | useful training done (vs the "planner that sees the future"), time stalled, decisions made, weights identical on every GPU? |
| Kernels (W4) | right answer? (biggest difference vs PyTorch), speed vs PyTorch / torch.compile / Liger / FlashAttention, cheating checks |
| Voice (W3) | words understood by Whisper (word error rate), pace and pauses vs the real narrator, same-voice score, blind listening test, dialogue test |

**Tasks**
- [ ] `evals/result_schema.md`: the one result format everyone saves (below).
- [ ] `parallel/common.py`: shared model loader, data loader, timer, result saver (W2 needs this first).
- [ ] Measuring scripts: MFU, memory, sharing time, plots.
- [ ] Voice scripts: Whisper word error rate, pace/pause, same-voice score.
- [ ] Listening-test sheet (blind A/B: base model vs ours).

**Shared result format** (every run saves one):
```json
{
  "workstream": "W2", "method": "fsdp", "owner": "name", "date": "2026-12-01",
  "git_hash": "abc1234",
  "hardware": {"gpus": "2x RTX 3090", "link": "PCIe", "provider": "vast.ai"},
  "model": "Qwen2.5-1.5B", "seq_len": 2048, "global_batch_tokens": 65536, "precision": "bf16",
  "metrics": {"tokens_per_s": 0, "mfu": 0, "peak_mem_gb": 0, "comm_fraction": 0,
              "cost_per_hour": 0, "loss_at_200_steps": 0},
  "notes": "anything odd"
}
```

---

## W2 — Parallelism (everyone)
**Goal:** each method is one script with the **same model, same data, same settings**, saving the W1 format.

| Part | Methods | Owner (pick and fill in) |
|---|---|---|
| P1 | DDP + ZeRO-1/2 | ______ |
| P2 | FSDP + HSDP ⭐ main focus | ______ |
| P3 | Pipeline + Tensor | ______ |
| P4 | Context + CPU offload | ______ |
| P5 | Mixes (FSDP + Tensor, DDP + Pipeline), after P1–P4 | everyone |

**With 2 rented GPUs:** DDP, FSDP, ZeRO, pipeline (2 parts), tensor (2-way) and context (2-way) all work. **HSDP needs at least 4 GPUs** (2 groups of 2), so on 2 GPUs it's only a dummy version. Say so in the results.

**Rules**
- Everyone starts from `parallel/common.py` (W1).
- One file per method: `parallel/ddp.py`, `parallel/fsdp.py`, ...
- Test free on **Kaggle 2× T4** first, then the rented GPUs.
- A run only counts if its loss matches the single-GPU run (within a small amount).
- One branch per method: `w2/<method>`. Merge only after Claude accepts it.

---

## W3 — Post-training rumik-oss-1 (Rajvansh)
**The model:** [rumik-oss-1](https://huggingface.co/rumik-ai/rumik-oss-1), a 3B open text-to-speech model from Rumik AI (Bengaluru, Sep 2026). It speaks 22 Indian languages + English, can mix languages, can be told *how* to speak with a description, and has laugh/sigh tags. **Check the licence on the model card first.**

- [ ] Read the model card: how it's built, how to fine-tune it, licence, audio format.
- [ ] Run it as-is on one story page. This is the "before" sample.
- [ ] Data: narrators from LibriTTS-R / LibriVox (free, public domain). Cut into sentences, match to text, mark dialogue vs narration.
- [ ] Small LoRA fine-tune first.
- [ ] Big run with the best W2 method, with the RL agent watching.
- [ ] Before vs after, with the W1 voice evals.

---

## W4 — Kernel agent (Rajvansh, help welcome)
**Goal:** an LLM writes Triton kernels. A strict checker tests them. Only correct **and** faster ones go on the "kernel shelf" that the RL agent can use. Later it gets **self-improvement (RSI)**: the agent gets better at writing kernels from its own checked results.
Reading list: `RSI_READING.md`.

- [ ] Run the quick test first (`spikes/kernel_test/bench_kernels.py`): can a one-try LLM kernel beat the built-in ones?
- [ ] Checker: same answer on fresh random inputs, many sizes, no reusing old answers, timing with warm-up.
- [ ] Agent loop: write → run → read the error or speed → try again (with a try limit).
- [ ] Targets: RMSNorm, fused LoRA layer, the loss; then the slow parts of rumik-oss-1.
- [ ] Pick the LLM: an open model on a rented GPU, or a paid API.
- [ ] Shelf: save passing kernels with their measured speed-ups.
- [ ] Self-improvement step (after the above works): learn from its own checked kernels. Watch out for cheating and "model collapse" (see the reading list).

---

## Demo extra — GPU overload attack (built by Claude before the role change)
An "Overload GPU" button that attacks one GPU for real, climbing towards a crash; the agent defends. Tested on the Mac: training kept 78% of its speed with the agent vs 54% without (one run each). **Not committed yet; goes in as a PR for review.** Details: `project_scope/built/M11_gpu_attack.md`.

## First 2 weeks
1. **Week 1:**
   - W1: result format + `parallel/common.py` (Sachin + Abhishek).
   - S: someone takes S1 (recorder) + S8 (setup script).
   - Everyone sets up Kaggle.
   - W3: read the model card, make the "before" sample.
   - W4: run the quick kernel test.
2. **Week 2:**
   - Each W2 method runs on 2× T4.
   - S2 measurement scripts.
   - W3 builds the data.
   - W4 builds the checker.

## Staying in sync
- Results only count if saved in the W1 format inside `results/<workstream>/`, from merged code.
- Every week, each person posts 3 lines: **done / next / stuck**.
- Claude reviews every PR (`REVIEW_POLICY.md`).
- Still open: **final deadline**, **owner for the first goal (S)**, **GPU budget**, **which 2 GPUs and for how long**.

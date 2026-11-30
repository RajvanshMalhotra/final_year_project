# Literature Gap Map — Fault Tolerance & Training Speed on (Heterogeneous) GPUs

Compiled 2026-10-22. Method: for each top-venue paper, record what it does and its weaknesses, then group the weaknesses into cross-cutting gaps that our system targets.

**Labels on each con:**
- **[S]** = stated by the paper itself
- **[C]** = criticism by a later paper (often a competitor — treat with care)
- **[I]** = our inference from the paper's design assumptions — **verify against the PDF before citing**

Most entries were built from abstracts, project pages and later critiques, not full limitations sections. Reading the PDFs is a TODO for each row.

---

## A. Fail-stop recovery (a GPU/machine dies)

| Paper | Venue | Core idea | Cons |
|---|---|---|---|
| [Gemini](https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints) | SOSP '23 | Checkpoint to CPU memory of peer machines; schedule checkpoint traffic to avoid interfering with training; >13× faster recovery | [S] in-memory checkpoints may not survive failures (needs placement across machines) · [I] assumes homogeneous datacenter cluster with fast network and plenty of host RAM · [I] fail-stop only, no slowdown handling |
| [Just-In-Time Checkpointing](https://microsoft.com/en-us/research/?p=1032261) | EuroSys '24 | Checkpoint only *when* a failure happens, using surviving replicas; replay one minibatch | [I] relies on data-parallel replicas holding the same state — needs ≥1 healthy replica · [I] fail-stop only |
| [Oobleck](https://arxiv.org/pdf/2309.08125) | SOSP '23 | Precompute pipeline templates; f+1 replicas tolerate f simultaneous failures | [I] tolerance bound f fixed up front · [I] replica overhead · [I] templates assume identical GPUs · research prototype (v0.1.1) |
| [Bamboo](https://www.usenix.org/conference/nsdi23/presentation/thorpe) | NSDI '23 | Redundant computation in pipeline bubbles to survive spot preemptions | [C] (Parcae, NSDI '24) hard to hide redundancy overhead at large scale · [C] extra memory for redundant state · [I] needs pipeline bubbles to exist |
| [ReCycle](https://arxiv.org/html/2405.14009v2) | SOSP '24 | No spares: reroute a failed server's micro-batches to data-parallel peers, fill pipeline bubbles | [I] requires DP+PP hybrid with homogeneous peers holding identical stages · [I] fail-stop focus |
| [Unicron](https://arxiv.org/pdf/2401.00134) | arXiv '24 (Alibaba) | Self-healing workload manager: in-band detection + cost-aware reconfiguration plans; 1.9× efficiency | [I] Megatron-specific, homogeneous datacenter GPUs · [I] evaluated on one 128-GPU cluster |
| [torchft](https://pytorch.org/blog/fault-tolerant-llama-training-with-2000-synthetic-failures-every-15-seconds-and-no-checkpoints-on-crusoe-l40s/) | PyTorch (2025) | Per-step fault tolerance: Lighthouse quorum + per-replica Managers; exact HSDP emulation | [S] alpha, APIs unstable · [I] handles membership changes, not diagnosis or slowdowns · [I] no cost/goodput-aware choice of action |

## B. Fail-slow / straggler handling (a GPU keeps running but slowly)

| Paper | Venue | Core idea | Cons |
|---|---|---|---|
| [FALCON → GREYHOUND](https://www.usenix.org/conference/atc25/presentation/wu-tianyuan) | arXiv '24 → ATC '25 | Bayesian online change-point detection on iteration times; multi-level mitigation; no human in the loop | [S] cause analysis from a 10k-GPU *homogeneous* production cluster · [I] change-point on *job* iteration time — needs extra steps to localize which device · [I] mitigation ladder assumes hybrid parallelism at scale |
| [Adaptra → PipeMorph](https://www.usenix.org/conference/nsdi26/presentation/wu-tianyuan) | arXiv '25 → NSDI '26 | Adapt pipeline schedule to absorb communication stragglers; offload comm to CPU-side RDMA | [I] needs RDMA-capable NICs · [I] communication stragglers only, not compute/memory |
| [Malleus](https://arxiv.org/html/2410.13333v3) | arXiv '24 | Malleable data + model parallelization around stragglers | [I] large-cluster hybrid-parallel setting |
| [Minder](https://www.usenix.org/conference/nsdi25/presentation/deng) | NSDI '25 | Detect faulty machines from monitoring-metric patterns; 3.6 s reaction, P=0.904, F1=0.893 | [S] **relies on similarity among machines** — breaks when machines are *different by design* (heterogeneous) · [S] assists engineers rather than acting autonomously |
| [ByteRobust](https://arxiv.org/html/2509.16293v1) | arXiv '25 (ByteDance) | Control/data-plane robust training infra; fast isolation over exact localization; 97% ETTR | [S] *over-evicts* suspected machines — affordable with 9,600 GPUs, not with 3 · [C] (third-party summary) few algorithmic details, no comparisons with other systems |

## C. Heterogeneous-GPU training (mixed GPU types)

| Paper | Venue | Core idea | Cons |
|---|---|---|---|
| [Metis](https://www.usenix.org/conference/atc24/presentation/um) | ATC '24 | Search parallelism plans for mixed GPUs; 1.05–8.43× speedup | [C] (HexiScale) data-parallel-first bias → bubbles, hours of search at 240 GPUs · [C] (HARP) needs a uniform GPU count per node · [I] static plan for a *healthy* cluster — no fault handling |
| [Sailor](https://arxiv.org/abs/2504.17096) | SOSP '25 | Planner + runtime/memory simulator + framework over dynamic, heterogeneous, geo-distributed clusters; optimizes throughput or cost | [I] closest to our goals; plans for resource *changes* but does not diagnose *faults* (crash vs slowdown cause) · [I] built on Megatron-DeepSpeed, datacenter-class GPUs |
| [Decentralized Training in Heterogeneous Environments](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a37d615b61f999a5fa276adb14643476-Abstract.html) | NeurIPS '22 (oral) | Cost model + evolutionary search to assign tasklets across slow, mixed networks; 4.8× | [S] headline result is from *simulation* · [I] static scheduling, no failure handling |
| [SWARM Parallelism](https://proceedings.mlr.press/v202/ryabinin23a.html) | ICML '23 | Randomized temporary pipelines over weak, unreliable, heterogeneous devices; rebalance on failure | [I] tolerates failures by rerouting but does not diagnose them · [I] targets many volunteer nodes, not a small fixed cluster |
| [DiLoCo](https://arxiv.org/abs/2311.08105) | arXiv '23 (DeepMind) | Workers train locally many steps, sync rarely | [S] **assumes homogeneous workers**; [S] diminishing returns beyond 8 workers; [S] lower data/FLOP efficiency; [S] only 60M–400M params tested |

## D. Goodput, cost and correctness

| Paper | Venue | Core idea | Cons |
|---|---|---|---|
| [Pollux](https://www.usenix.org/conference/osdi21/presentation/qiao) | OSDI '21 (best paper) | Goodput = throughput × statistical efficiency; co-adapt resources and batch size | [I] a cluster *scheduler*, not a fault-recovery system · [I] tunes the batch size — changes training dynamics, which we must avoid or justify |

## E. Making training faster (kernels)

| Paper | Venue | Core idea | Cons |
|---|---|---|---|
| [FlashAttention-2](https://tridao.me/blog/2024/flash3/) / [FlashAttention-3](https://pytorch.org/blog/flashattention-3/) | ICLR '24 / NeurIPS '24 | IO-aware exact attention; FA3 uses Hopper async + FP8, ~75% of peak | [S] FA3 is built for Hopper (H100/H800) · [S] FA2 needs Ampere/Ada/Hopper; BF16 needs Ampere+ · [I] **no Apple GPU path** — in a mixed cluster a kernel speedup applies to *some* devices only, which *increases* imbalance |

---

## Cross-cutting gaps (what no single system does)

| # | Gap | Evidence |
|---|---|---|
| G1 | **Fault tolerance and heterogeneity are solved separately.** Fault-tolerance systems assume identical GPUs; heterogeneity systems plan for a healthy cluster. | A (all) vs C (Metis, NeurIPS '22); Sailor partially bridges |
| G2 | **Detection assumes peers look alike.** Comparing a machine with its peers fails when machines differ by design; each device needs its *own* baseline. | Minder [S], GREYHOUND (homogeneous production data) |
| G3 | **Crashes and slowdowns are handled by different systems**, so there is no single decision that weighs "restart vs rebalance vs wait". | A vs B |
| G4 | **Recovery optimizes time, rarely goodput per dollar**, especially with per-device prices. | Unicron and Sailor are exceptions (cost-aware) |
| G5 | **Correctness after reconfiguration is rarely measured.** Some methods are exact (ReCycle, torchft HSDP); others change the effective batch (Pollux, DiLoCo) without convergence-equivalence checks. | D, DiLoCo [S] |
| G6 | **Built for datacenters**: NCCL, InfiniBand/RDMA, H100s, thousands of GPUs, spare machines, over-eviction. Small consumer clusters (Windows/macOS, gloo, Wi-Fi), where evicting one device costs ⅓ of capacity, are untouched. | Adaptra (RDMA), ByteRobust (over-evict), FA3 (Hopper) |
| G7 | **Speed optimizations ignore heterogeneity.** Kernels such as FlashAttention speed up only supported devices, so they must be co-decided with load balancing. | E |
| G8 | **Evaluation gaps**: simulation-only headline results, proprietary traces, detectors reported without precision/recall. | NeurIPS '22 [S]; Minder is a positive counter-example |

## Sources
- Gemini: https://www.amazon.science/publications/gemini-fast-failure-recovery-in-distributed-training-with-in-memory-checkpoints
- JIT Checkpointing: https://microsoft.com/en-us/research/?p=1032261
- Oobleck: https://arxiv.org/pdf/2309.08125
- Bamboo: https://www.usenix.org/conference/nsdi23/presentation/thorpe ; Parcae critique: https://www.usenix.org/system/files/nsdi24-duan.pdf
- ReCycle: https://arxiv.org/html/2405.14009v2
- Unicron: https://arxiv.org/pdf/2401.00134
- torchft: https://pytorch.org/blog/fault-tolerant-llama-training-with-2000-synthetic-failures-every-15-seconds-and-no-checkpoints-on-crusoe-l40s/ ; https://docs.pytorch.org/torchft/coordination.html
- FALCON: https://arxiv.org/html/2410.12588v1 ; GREYHOUND: https://www.usenix.org/conference/atc25/presentation/wu-tianyuan
- Adaptra: https://arxiv.org/html/2504.19232v1 ; PipeMorph: https://www.usenix.org/conference/nsdi26/presentation/wu-tianyuan
- Malleus: https://arxiv.org/html/2410.13333v3
- Minder: https://www.usenix.org/conference/nsdi25/presentation/deng
- ByteRobust: https://arxiv.org/html/2509.16293v1
- Metis: https://www.usenix.org/conference/atc24/presentation/um ; HexiScale: https://arxiv.org/pdf/2409.01143 ; HARP: https://arxiv.org/pdf/2509.24859
- Sailor: https://arxiv.org/abs/2504.17096
- Decentralized Training (NeurIPS '22): https://proceedings.neurips.cc/paper_files/paper/2022/hash/a37d615b61f999a5fa276adb14643476-Abstract.html
- SWARM: https://proceedings.mlr.press/v202/ryabinin23a.html
- DiLoCo: https://arxiv.org/abs/2311.08105
- Pollux: https://www.usenix.org/conference/osdi21/presentation/qiao
- FlashAttention-3: https://tridao.me/blog/2024/flash3/ ; https://pytorch.org/blog/flashattention-3/

---

## Novelty search (2026-10-23)

Searches to check whether each candidate novelty already exists. "Not found" means our searches didn't turn it up, not that it definitely doesn't exist, so say "to our knowledge" when presenting these.

| Candidate | Closest prior work found | Verdict |
|---|---|---|
| **N1: Wait or act? Duration-aware fail-slow decisions** | [GREYHOUND](https://www.usenix.org/conference/atc25/presentation/wu-tianyuan): production fail-slows last from <1 min to ~10 h, compute fail-slows average ~10 min, and operators often treat them like crashes. [Guard](https://arxiv.org/pdf/2605.17879) separates persistent from transient stragglers. [CCL-D](https://arxiv.org/pdf/2605.04478): blind restarts can repeat failures. | **No paper found** that estimates remaining slowdown duration online and decides wait / mitigate / evict by expected goodput. Strongest gap. |
| **N2: Compensate instead of evict** (switch a degraded device's kernel/precision, decided together with shares, online) | [QSync](https://arxiv.org/abs/2407.02327) (IPDPS '24): per-device precision on hybrid devices, *static*. [Poplar](https://arxiv.org/pdf/2408.12596) (AAAI '25): per-GPU batch allocation, *static*. Metis: static plan. | Static versions exist; **an online version reacting to faults was not found**. Must cite QSync and Poplar. |
| **N3: Hazard-aware adaptive checkpointing for mixed devices** | Young/Daly assumes homogeneous, memoryless failures ([Meta 2024](https://arxiv.org/pdf/2410.21680)). [JIT checkpointing](https://microsoft.com/en-us/research/?p=1032261) checkpoints on failure. [Proactive reliability metric](https://preview.aclanthology.org/fix-8040/2025.emnlp-industry.193) (EMNLP '25 industry). [HeaRank](https://arxiv.org/abs/2607.15115): exact failure-time prediction is hard; rank risk instead. | **Per-device-hazard checkpoint intervals for heterogeneous DL not found.** Medium novelty. |
| **N4: Goodput per joule** as a third objective | Perseus energy-bloat reduction (link TODO: verify) (no faults, no heterogeneity); H100/B200 energy benchmarks ([arXiv 2509.10371](https://arxiv.org/abs/2509.10371)) | **No paper combining energy + fault tolerance + heterogeneity found.** Medium novelty; measuring energy adds work. |
| **N5: One RL policy that works for any number of devices** | [Decima](https://arxiv.org/pdf/1810.01963) (SIGCOMM '19, GNN); [SCALE](https://www.alphaxiv.org/abs/2606.06820) (2026, cross-attention, any server count) | The technique exists; applying it to fault recovery is new but incremental. Roadmap. |
| **N7: Consumer-laptop fault benchmark** (lid close, unplug, thermal, Wi-Fi) | Federated learning handles unreliable consumer devices but drops stragglers and is asynchronous; not the same setting | A useful open dataset contribution; needs real laptops → final project. |
| RL for straggler/fault decisions in general | [UVA dissertation, SAS-RL](https://libraetd.lib.virginia.edu/public_view/1544bq76r) (RL for straggler-avoiding *scheduling*); Aktaş & Soljanin (RL-guided redundancy scheduling; link TODO: verify) | RL in this space exists; **an RL policy for in-job crash *and* slowdown recovery that optimizes goodput/$ was not found.** |

## Wider search for more areas (2026-10-23)

| Area | Closest prior work found | Gap / opportunity for us |
|---|---|---|
| **N6: Silent data corruption (wrong numbers, no crash)** as a third fault class | [AEGIS](https://www.usenix.org/conference/osdi26/presentation/lei) (OSDI '26, ByteDance): online SDC detection, 35M GPU-hours. [TU Berlin study](https://arxiv.org/abs/2604.00726): injected SDC in LLaMA-style pretraining; recomputing the last step mitigates it. LLM-PRISM: loss monitoring misses permanent faults. [MPS large-matmul silent failures](https://arxiv.org/pdf/2609.22991). [Hawkeye](https://arxiv.org/pdf/2603.20421): GPU nondeterminism. | **On mixed hardware, devices legitimately differ numerically**, so SDC detectors must tell honest cross-device drift from corruption. Not found. Strong. |
| **N7: Loss spikes / NaN as faults** | [PaLM](https://arxiv.org/pdf/2204.02311): roll back ~100 steps, skip 200–500 batches. [K2-V2](https://arxiv.org/pdf/2512.06201): two-tier alert/restart. [Ling](https://arxiv.org/pdf/2503.05139): skip and re-inject data. [COPUS](https://arxiv.org/pdf/2604.26687): narrow vs wide spikes. | Known practice, but separate from hardware fault handling. Narrow vs wide spikes is the same **wait-or-act** problem as N1, so one engine can handle both. |
| **N8: Bandwidth-adaptive communication** | [Kimad](https://arxiv.org/pdf/2312.08053) (bandwidth-aware adaptive compression), DC2, DeCo-SGD, AC-SGD; PowerSGD loses its advantage at high bandwidth ([utility study](https://arxiv.org/pdf/2103.00543)) | The agent jointly chooses gradient-accumulation steps (exact) and compression (lossy) together with fault actions, on Wi-Fi. Moderate. |
| **N9: Kernel-writing LLM as a tool of the agent** | [KernelBench](https://arxiv.org/abs/2502.10517): frontier models beat PyTorch in <20% of cases. [Kevin](https://arxiv.org/html/2507.11948v1): multi-turn RL, correctness 56→82%. KernelLLM (8B, Triton): 0% on [KernelBench-X](https://arxiv.org/html/2605.04956v1). [KForge](https://arxiv.org/html/2511.13274v1) (ICML '26): multi-agent, **CUDA + Apple Metal**. [Kernel Forge](https://arxiv.org/pdf/2607.24762): agent harness with MCTS. Databricks Proteus: runtime-shape kernels for inference. CudaForge, Meta STARK. **Pitfalls:** Sakana AI CUDA Engineer reward hacking; fake 50–120× speedups; correctness overestimated by 31%; [Kernel Contracts](https://arxiv.org/pdf/2604.22032) spec language for correctness across heterogeneous silicon. | **No system found that synthesizes kernels *during training*, triggered by runtime faults or heterogeneity**, and feeds them into a decision engine. Strong but heavy; needs a strict verification gate. |
| LLM agents for root-cause analysis | [OpenRCA failure analysis](https://arxiv.org/pdf/2602.09937v1): 3.9–12.5% perfect accuracy; [OpenRCA 2.0](https://www.emergentmind.com/papers/2606.27154): 20.7% exact recovery | Evidence that LLM diagnosis alone is unreliable, which supports keeping LLMs off the critical path. |

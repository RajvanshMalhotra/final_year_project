# Prior-art search: training one model across Apple (MLX) and NVIDIA (PyTorch/CUDA)

Searched 2026-10-23. **Claim we tested:** "To our knowledge, no existing system lets Apple-MLX and NVIDIA-PyTorch machines train one model together, synchronized at every step."

## Search log

| # | Where | Query | Relevant hits |
|---|---|---|---|
| 1 | Web (extended) | cross-framework distributed training MLX and PyTorch together single training job | None; MLX and PyTorch distributed are documented separately ([WWDC26 MLX session](https://developer.apple.com/videos/play/wwdc2026/233/)) |
| 2 | Web (extended) | heterogeneous deep learning frameworks data parallel … TensorFlow PyTorch workers same job | None. Horovod-style all-reduce is per framework |
| 3 | Web (extended) | distributed training Apple Silicon Mac and NVIDIA GPU together fine-tuning cluster | Mac-only clusters ([arXiv 2609.18066](https://arxiv.org/abs/2609.18066)); no mixed Mac + NVIDIA training |
| 4 | Web (extended) | training across NVIDIA and AMD GPUs in one job cross-vendor | [HetCCL](https://arxiv.org/abs/2601.22585), [HetCCL mixed-vendor](https://arxiv.org/html/2605.31000v1), [arXiv 2602.18007](https://www.alphaxiv.org/ja/abs/2602.18007): NVIDIA + AMD, **same framework (PyTorch)** |
| 5 | Web | Apple "Minions" idle Macs | [Minions](https://www.techzine.eu/news/infrastructure/144965/apple-minions-turns-unused-macs-into-an-ai-cloud/): **inference only**, Mac-only |
| 6 | Web (extended) | exo labs distributed training Macs NVIDIA | [exo](https://www.tomshardware.com/software/two-nvidia-dgx-spark-systems-combined-with-m3-ultra-mac-studio-to-create-blistering-llm-system-exo-labs-demonstrates-disaggregated-ai-inference-and-achieves-a-2-8-benchmark-boost): Mac + NVIDIA **inference only** |
| 7 | Web | Ray collective framework-agnostic | [Ray collective](https://docs.ray.io/en/latest/ray-more-libs/ray-collective.html): numpy/cupy/torch tensors; not MLX; no mixed-framework training shown |
| 8 | Web | MLX DLPack | MLX exports DLPack; the import side was an RFC ([mlx #3548](https://upd.dev/ml-explore/mlx/issues/3548)) |
| 9 | GitHub API | mlx pytorch distributed training · mlx torch gradient · mlx cuda distributed training · mac nvidia distributed training · apple silicon nvidia training cluster · heterogeneous framework training · mlx gloo · mlx lora distributed | 3 relevant repos (below) |
| 10 | Web (extended) | interoperable training across frameworks … framework-agnostic … Apple | None relevant; [HARP](https://arxiv.org/pdf/2509.24859), HetCCL are heterogeneous **hardware**, single framework |
| 11 | Web | mixed quantization formats NF4 / affine across workers | Nothing found on mixing 4-bit formats across workers |

## Closest prior art (must be cited)

| Project | What it does | Why it is not our claim |
|---|---|---|
| [autonomous-grid](https://github.com/autonomous-ai/autonomous-grid) (Jun–Oct 2026, ~270★), [two-node training doc](https://github.com/autonomous-ai/autonomous-grid/blob/main/docs/two-node-training.md) | Macs (MLX) generate RL rollouts; **one** trainer (PyTorch or MLX) computes updates; `train/adapters.py` converts LoRA adapters PEFT ↔ MLX and pushes them every N steps | Only **one machine computes gradients**; the Macs only do inference. **Runtime PEFT ↔ MLX adapter conversion already exists here, so a converter is not novel.** |
| [MacFleet](https://github.com/vikranthreddimasu/MacFleet) (Feb–Oct 2026, 1★) | Data-parallel training across Macs; **framework-agnostic NumPy-only gradient sync**; engine = PyTorch (MPS) or MLX | **Apple only**, no NVIDIA; the README doesn't claim mixing engines in one job. **A "framework-neutral sync core" is not novel.** |
| [RavenX cluster toolkit](https://github.com/RavenXAILabs/ravenx-cluster-toolkit) (Jul–Aug 2026) | Goal: Mac + Linux **MLX-CUDA** distributed LoRA via `mx.distributed` ring | The Linux/CUDA node is listed as "Assembly" (not built); **no measured results**. Shows others are heading toward "MLX everywhere". |
| Horovod ([paper](https://arxiv.org/abs/1802.05799)) | Framework-agnostic communication core + TF/PyTorch/MXNet plugins | One framework per job |
| HetCCL and similar | NVIDIA + AMD in one PyTorch job | Same framework; no Apple |

## Verdict: what is still novel (to our knowledge)

**No longer novel; don't claim it:**
- Converting LoRA adapters between MLX and PEFT (autonomous-grid does it at runtime).
- A framework-agnostic gradient-sync core (MacFleet, and Horovod's architecture).
- Mixed-vendor GPUs in one job (HetCCL: NVIDIA + AMD).

**Still not found:**
1. **Synchronous data-parallel training where Mac (MLX) workers and NVIDIA (PyTorch) workers *both compute gradients* on the same model, combined every step.** autonomous-grid uses a single trainer; MacFleet is Apple-only; RavenX is MLX-only and undemonstrated.
2. **Measuring and handling workers whose frozen 4-bit base models differ** (MLX affine vs. NF4): nothing found.
3. **Measured results for MLX training across Metal + CUDA** (RavenX targets this but publishes no results). This path is time-sensitive: others are working toward it.
4. **Any of the above combined with heterogeneity-aware shares and a self-healing fault agent on consumer laptops:** not found.

**Recommended claim wording:** "To our knowledge, prior systems either convert adapters between MLX and PyTorch for a single trainer (autonomous-grid), synchronize gradients across one vendor's machines (MacFleet, HetCCL), or target Apple + NVIDIA MLX clusters without reported training results (RavenX). We present synchronous data-parallel QLoRA training in which Apple-MLX and NVIDIA workers jointly compute gradients every step, quantify the effect of mismatched 4-bit base formats, and make the cluster self-healing."

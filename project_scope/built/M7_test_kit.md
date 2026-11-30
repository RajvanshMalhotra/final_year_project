# M7 — Test Kit for Real Machines (+ DDP lesson)

**Status:** 🟡 Run on the Mac · not run on any NVIDIA machine yet
**Folder:** `spikes/mlx_feasibility/` · GitHub: `RajvanshMalhotra/mlx_test`

## What it is
Small scripts anyone can run on their machine to measure it. Results are saved to `results/<computer-name>/`, **including failures** (a crash is a result too).

## MLX route (Apple's framework, also has an NVIDIA backend)
| Script | Question it answers |
|---|---|
| `env_check.py` | Does MLX install and see the GPU? |
| `test1_train.py` | Can this machine fine-tune a 4-bit model with LoRA? How fast? How much memory? |
| `test3_ring.py` | Can machines add up arrays together over the network with MLX? |
| `test4_drift.py` + `compare.py` | Do Mac and NVIDIA compute the **same** numbers for the same input? |
| `net_bench.py` | Raw network speed between two machines |

## PyTorch route (for NVIDIA machines)
| Script | Question it answers |
|---|---|
| `torch_env_check.py` | Does PyTorch see CUDA? |
| `torch_train.py` | QLoRA training speed with PyTorch + bitsandbytes |
| `gloo_test.py` | Can two machines average 20 MB of numbers correctly with gloo? |

## DDP lesson
`ddp_toy.py`: your first DDP program. Two laptops, each with a full copy of the model, train on different data and average gradients over Wi-Fi. Tested on one machine (localhost). **Not committed to git yet.**

## Results so far
- Mac: done (see M6).
- Friend's laptop: Intel graphics only, **no NVIDIA**, so no CUDA tests possible.
- NVIDIA: nothing yet. We need rented GPUs.

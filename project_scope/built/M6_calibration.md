# M6 — Calibration (real numbers into the simulator)

**Status:** ✅ Done for the Mac · ❌ NVIDIA and Wi-Fi numbers still missing
**Files:** `calibration.py` (299 lines), `calibration.json`, tests `test_calibration.py`, results `results/calibrated/`

## What it is
The simulator used made-up speeds. Calibration reads **real measurements** from the test kit (M7) and sets the simulator's speeds and network times from them. For every number it records whether it was **measured** or **assumed**.

## How it works (simple)
- Machine speed = tokens per second ÷ 2048 tokens per batch.
- Network time = size of the LoRA gradients (about 20 MiB) ÷ link speed.
- `what_if()`: "what if NVIDIA is 5× faster than the Mac and Wi-Fi is 10 MB/s?"
- `break_even_comm_s()`: how slow the network can get before adding a machine stops helping.
- It refuses to mix numbers from different model sizes.

## Real Mac numbers used (MLX, 4-bit QLoRA)
| Model | Speed | Memory |
|---|---|---|
| Qwen2.5-0.5B | 874 tokens/s | 1.3 GB |
| Qwen2.5-1.5B | 109 tokens/s | 2.3 GB |
| Qwen2.5-3B | 4 tokens/s (swaps to disk) | 3.3 GB |

## Big finding
With slow Wi-Fi (~5 MB/s), sharing results takes longer than computing them. So **one good NVIDIA GPU alone beats all three laptops together**. The best move is to shrink the group.
- Simple rules drop to about **75% (realistic), 55% (hard), 40% (chaos)** of the Oracle on average (worst single episodes ~20–30%), because they never shrink the group. (Correction 28 Nov: this page used to say "about 20%", which was the worst case, not the average.)
- The RL agent retrained on these numbers: realistic 98.0 (+3.3 over MPC), hard 96.8 (+6.4 over MPC), easy only **53.7** (the bug in M4), chaos 107, **but MPC got 111.9 there, so MPC beats RL in chaos** (−4.9). Both beat the Oracle in chaos, so the Oracle isn't a true ceiling.
- The old (uncalibrated) RL model fell to 60.5 / 47.5 / 19.9% (realistic / hard / chaos) here: a model trained on one simulator fails on a slightly different one.
- ⚠️ Inside the calibration, the **NVIDIA speed (2.92× the Mac) and Wi-Fi (5 MB/s) are assumed**. Only the Mac speed and the gradient size are measured.

## What's missing
The two numbers that decide everything: **real NVIDIA speed** and **real Wi-Fi/LAN speed**.

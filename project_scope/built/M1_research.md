# M1 — Research

**Status:** ✅ Done (22–23 Oct 2026)

## What it is
Before writing code, we read the best papers on training AI across many machines and on fixing faults. We wrote down what each one does and what it misses.

## Files
| File | What is inside |
|---|---|
| `docs/research/2026-10-22-literature-gap-map.md` | Top papers (Sailor SOSP'25, Oobleck, Bamboo, GREYHOUND, etc.) and 8 gaps (G1–G8) |
| `docs/research/2026-10-23-mlx-vs-pytorch-formats.md` | How Apple's MLX and PyTorch save LoRA weights differently |
| `docs/research/2026-10-23-bridge-prior-art.md` | What others already did, so we know what is new |
| `docs/superpowers/specs/2026-10-23-milestone1-design.md` | Our first design |

## What we found
- Most systems handle **crashes** or **slowdowns**, not both in one brain. (G3)
- Most try to finish faster, but don't think about **cost** (per hour and per rupee). (G4)
- Nobody decides "make this GPU faster" and "move work around" **together**. (G7)

## Our new ideas from this
| Name | Simple meaning |
|---|---|
| N1 — Wait or act | A slowdown might end soon. Decide if waiting is cheaper than fixing. |
| N2 — Fix, don't kick out | Give a slow machine less work or faster code instead of removing it. |
| N9 — Kernel-writing LLM | An LLM writes faster GPU code for the agent to use. (Now V3.) |
| N10 — Mac + NVIDIA together | MLX and PyTorch train one model at the same time. (Now parked.) |

## Closest rival
**Sailor (SOSP 2025)**. It plans for mixed GPUs, but doesn't heal slowdowns live. We must show how we differ.

# V6 — Parked Ideas (future work, write about them, don't build now)

| Idea | Simple meaning | Why parked |
|---|---|---|
| Mac + NVIDIA in one run (N10) | MLX on the Mac and PyTorch on NVIDIA train one model at the same time | Hard, and slow over Wi-Fi; no NVIDIA laptop available |
| Plug-and-play library | Any new laptop joins, gets tested, and gets its share of work automatically | Too big for now; V1 + V2 are the first steps |
| Silent data errors (N6) | A GPU gives wrong numbers without crashing | Needs real hardware to study |
| Loss spikes (N7) | Training suddenly goes bad; detect it and roll back | Separate problem |
| Network-adaptive sharing (N8) | Share less often when the network is slow (e.g. DiLoCo) | After V1 |
| New parallelism method | Our own way of splitting training | Phase 2 |
| MoE expert caching from SSD | Load only the needed parts of a big model from disk | Different project |
| Distributed inference | Run a big model across several machines | Maybe add to V1 if time allows |

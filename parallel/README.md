# W2 parallelism: P1 and P4

Run all (2 processes):  `bash parallel/run_all.sh 2`

| File | Method |
|---|---|
| single.py | baseline |
| ddp.py | P1 DDP |
| zero.py | P1 ZeRO-1 / ZeRO-2 (hand-written, not DeepSpeed) |
| context.py | P4 context parallel (all-gather K/V, not Ring Attention) |
| offload.py | P4 CPU offload |
| compare.py | checks losses match the baseline |

Same model (demo TinyGPT), data, seed, AdamW settings and global batch for all.
Results go to `results/W2/<method>.json`. `null` means not measured.
`--batch` must divide by the process count; for context parallel `--ctx` must too.

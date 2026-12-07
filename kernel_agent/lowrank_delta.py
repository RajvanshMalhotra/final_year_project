"""Compact, exact backup of a LoRA-trained model (7 Dec): the model minus its parent is low-rank in every weight matrix
LoRA touched (rank <= sum of the LoRA ranks of the rounds), so store U*S and Vh per matrix instead of 3.3 GB.
Every other tensor must be unchanged (checked; stored in full if not). `rebuild` adds the factors back and rounds to
bf16; `extract` reports how many bf16 entries differ from the original after that round trip.

  python -m kernel_agent.lowrank_delta extract --base <parent dir> --new <model dir> --rank 32 --out delta.pt
  python -m kernel_agent.lowrank_delta rebuild --base <parent dir> --delta delta.pt --out <model dir>
"""
from __future__ import annotations

import argparse
import json

import torch
from safetensors.torch import load_file


def _sd(d):
    import glob
    out = {}
    for f in sorted(glob.glob(f"{d}/*.safetensors")):
        out.update(load_file(f))
    return out


def extract(base, new, rank, out):
    torch.set_num_threads(16)
    b, n = _sd(base), _sd(new)
    factors, full, same, mism, total = {}, {}, 0, 0, 0
    for k, w in n.items():
        d = w.float() - b[k].float()
        if not torch.any(d):
            same += 1; continue
        if w.dim() == 2 and min(w.shape) > rank:
            U, S, Vh = torch.linalg.svd(d, full_matrices=False)
            us, vh = (U[:, :rank] * S[:rank]).contiguous(), Vh[:rank].contiguous()
            rec = (b[k].float() + us @ vh).to(w.dtype)
            mism += int((rec != w).sum()); total += w.numel()
            factors[k] = (us, vh)
        else:
            full[k] = w
    torch.save({"rank": rank, "factors": factors, "full": full}, out)
    print(json.dumps({"low_rank_matrices": len(factors), "unchanged": same, "stored_full": len(full),
                      "bf16_entries_differing_after_rebuild": mism, "of": total}))


def rebuild(base, delta, out):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    D = torch.load(delta)
    sd = m.state_dict()
    with torch.no_grad():
        for k, (us, vh) in D["factors"].items():
            sd[k].copy_((sd[k].float() + us @ vh).to(sd[k].dtype))
        for k, w in D["full"].items():
            sd[k].copy_(w)
    m.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "rebuild"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--new")
    ap.add_argument("--delta")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    extract(a.base, a.new, a.rank, a.out) if a.cmd == "extract" else rebuild(a.base, a.delta, a.out)

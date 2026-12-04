"""Download a Hugging Face model stored in fp32 straight into bf16, one tensor at a time (HTTP range requests).

Why: the shared HPC disk has ~6 GB free; DeepCoder-1.5B-Preview is 7.1 GB in fp32 but 3.5 GB in bf16, the dtype we
train and test in anyway. Reading each tensor's byte range from the safetensors header means the fp32 file is never
stored. Small files (config, tokenizer) are copied as they are.

  python -m kernel_agent.fetch_bf16 agentica-org/DeepCoder-1.5B-Preview ~/gpu_research/deepcoder-1.5b
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import urllib.request

import torch
from safetensors.torch import save_file

DT = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
SHARD_BYTES = 2 * 1024 ** 3


def _get(url: str, start: int | None = None, end: int | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"} if start is not None else {})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def fetch(repo: str, out: pathlib.Path):
    out.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{repo}/resolve/main/"
    files = [f["path"] for f in json.loads(_get(f"https://huggingface.co/api/models/{repo}/tree/main"))]
    for f in files:
        if not f.endswith(".safetensors") and f != "model.safetensors.index.json":
            (out / f).write_bytes(_get(base + f))
    weight_map, shard, size, n = {}, {}, 0, 0

    def flush():
        nonlocal shard, size, n
        if shard:
            n += 1
            name = f"model-{n:05d}.safetensors"
            save_file(shard, str(out / name), metadata={"format": "pt"})
            weight_map.update({k: name for k in shard})
            print(f"wrote {name} ({size / 1e9:.2f} GB)", flush=True)
        shard, size = {}, 0

    for f in sorted(x for x in files if x.endswith(".safetensors")):
        hlen = struct.unpack("<Q", _get(base + f, 0, 7))[0]
        header = json.loads(_get(base + f, 8, 8 + hlen - 1))
        header.pop("__metadata__", None)
        for name, info in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            a, b = info["data_offsets"]
            raw = _get(base + f, 8 + hlen + a, 8 + hlen + b - 1)
            t = torch.frombuffer(bytearray(raw), dtype=DT[info["dtype"]]).reshape(info["shape"]).to(torch.bfloat16)
            shard[name] = t
            size += t.numel() * 2
            if size >= SHARD_BYTES:
                flush()
    flush()
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    cfg = json.loads((out / "config.json").read_text())
    cfg["torch_dtype"] = "bfloat16"
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"done: {len(weight_map)} tensors -> {out}")


if __name__ == "__main__":
    fetch(sys.argv[1], pathlib.Path(sys.argv[2]).expanduser())

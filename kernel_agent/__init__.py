"""Kernel agent. Optional hard GPU-memory cap for every process that imports this package (training, evaluation and
the checker subprocesses): KA_MAX_GPU_GB=40 -> torch.cuda.set_per_process_memory_fraction(40 GB / total). A job that
needs more gets an out-of-memory error itself instead of taking memory from other users of a shared GPU (the shared
HPC went down on 5 Dec with several of our jobs on it)."""
import os as _os

if _os.environ.get("KA_MAX_GPU_GB"):
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _total = _torch.cuda.get_device_properties(0).total_memory / 1e9
            _torch.cuda.set_per_process_memory_fraction(min(1.0, float(_os.environ["KA_MAX_GPU_GB"]) / _total))
    except Exception as _e:                          # noqa: BLE001 - a cap that fails to apply is reported, not fatal
        print(f"KA_MAX_GPU_GB not applied: {_e}")

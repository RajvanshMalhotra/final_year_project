"""Every method must reproduce the single-device losses, with 2 and with 4 processes."""
import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SMALL = ["--steps", "8", "--device", "cpu"]
METHODS = [("ddp", []), ("zero", ["--stage", "1"]), ("zero", ["--stage", "2"]),
           ("context", []), ("offload", []), ("offload", ["--activations"])]


def run(module, args, out, procs):
    launch = [sys.executable, "-m"]
    if procs > 1:
        launch += ["torch.distributed.run", "--standalone", f"--nproc_per_node={procs}", "-m"]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    done = subprocess.run(launch + [f"parallel.{module}", *SMALL, "--out", str(out), *args],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("procs", [2, 4])
@pytest.mark.parametrize("module,args", METHODS)
def test_matches_single(tmp_path, module, args, procs):
    run("single", [], tmp_path, 1)
    run(module, args, tmp_path, procs)
    results = [json.loads(p.read_text()) for p in tmp_path.glob("*.json")]
    base = next(r for r in results if r["method"] == "single")
    other = next(r for r in results if r["method"] != "single")
    assert other["losses"] == pytest.approx(base["losses"], abs=1e-3)
    assert other["weights_identical_on_all_ranks"]
    assert base["losses"][-1] < base["losses"][0]

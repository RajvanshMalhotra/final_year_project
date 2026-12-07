"""Builds SCOOBY_Kaggle_T4x2.ipynb: dataset -> distributed-training strategy benchmark -> LoRA fine-tune + before/after
evaluation -> SCOOBY GPU overload attack (agent on vs off). Every script is embedded with %%writefile."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = json.load(open(os.path.expanduser("~/Downloads/notebook88a79a5aaf.ipynb")))
prep = "".join(SRC["cells"][3]["source"])            # the team's dataset script (unchanged: it worked, 1,158 clips)


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def writefile(path, name):
    return code(f"%%writefile /kaggle/working/{name}\n" + open(os.path.join(HERE, path)).read())


cells = [
    md("""
# SCOOBY on Kaggle 2x T4: Maya1 Hindi storyteller, distributed-training benchmark, GPU overload attack

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account).
**Best way to run:** *Save Version -> Save & Run All (Commit)*. It runs in the background (up to 12 h) and keeps
every output file; the browser can be closed. Expected time: about 5-6 h (dataset ~75 min, benchmark ~1 h,
fine-tune 2 h + evaluation ~25 min, attack demo ~40 min).

What it produces (in `/kaggle/working`, all in `scooby_results.zip` at the end):
1. `bench_results.json`: 8 distributed-training strategies on the same LoRA fine-tune, same data, same global batch
2. `ft_out/`: the LoRA adapter, held-out loss and Whisper CER before vs after, generated wavs (base vs fine-tuned)
3. `attack_results.json`: SCOOBY's RL agent vs no agent while one T4 is overloaded (3 repeats each)

Fixes over the first notebook: real DDP (it was FSDP NO_SHARD), fp32 LoRA weights + loss scaling (fp16 AdamW drops
small updates), Maya1's official prompt (the text-end token 128009 was missing), long clips skipped instead of cut
(cutting removed the end-of-speech token), the same global batch and data for every strategy with a per-step loss
check, real-token throughput, 20 measured steps with std, communication share from the profiler, held-out episodes
for evaluation, HSDP not run (with 2 GPUs it is identical to FSDP; it needs >= 4), full errors shown.
"""),
    code("""
# 1. Install (torchao is removed: peft imports it and the preinstalled version breaks the import)
!apt-get update -qq && apt-get install -y -qq ffmpeg > /dev/null
!pip uninstall -y -q torchao
!pip install -q "yt-dlp[default] @ https://github.com/yt-dlp/yt-dlp/archive/refs/heads/master.zip"
!pip install -q transformers accelerate peft snac soundfile tqdm noisereduce librosa pandas
!pip install -q fastapi uvicorn httpx websockets gymnasium stable-baselines3 sb3-contrib
"""),
    code("""
# 2. Check the hardware
import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
n = torch.cuda.device_count()
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f"GPU {i}: {p.name} {p.total_memory / 2**30:.1f} GB")
assert n == 2, "Select Accelerator: GPU T4 x2"
!df -h /kaggle/working | tail -1
"""),
    md("## 3. Dataset: 15 Hindi storytelling episodes -> clean clips, Whisper transcripts, SNAC audio tokens"),
    code(prep),
    code("""
# Reuse a dataset attached as input (Add Input -> the maya1_hindi_dataset zip) if there is one; else build it (~75 min)
import glob, os, shutil
found = glob.glob("/kaggle/input/**/train_manifest.jsonl", recursive=True)
os.makedirs("/kaggle/working/dataset", exist_ok=True)
if found:
    shutil.copy(found[0], "/kaggle/working/dataset/train_manifest.jsonl")
    print("using attached dataset:", found[0])
elif not os.path.exists("/kaggle/working/dataset/train_manifest.jsonl"):
    !python /kaggle/working/prepare_dataset.py
import json, collections
rows = [json.loads(l) for l in open("/kaggle/working/dataset/train_manifest.jsonl", encoding="utf-8")]
per_ep = collections.Counter(os.path.basename(r["audio_path"]).split("_")[0] for r in rows)
print(len(rows), "clips; per episode:", dict(sorted(per_ep.items())))
print("episodes 14 and 15 are held out for evaluation (never trained on)")
"""),
    md("## 4. Distributed-training strategy benchmark (W2)"),
    writefile("dt_bench.py", "dt_bench.py"),
    code("""
import subprocess, sys, json, os, pandas as pd
STRATS = ["single", "ddp", "zero1", "zero2", "zero3", "zero3_offload", "pp", "cp"]
WHAT = {"single": "1 GPU, 2 accumulation steps", "ddp": "DDP: full copy per GPU, all-reduce grads",
        "zero1": "DDP + optimizer state sharded (ZeroRedundancyOptimizer)", "zero2": "FSDP SHARD_GRAD_OP (grads + optimizer sharded)",
        "zero3": "FSDP FULL_SHARD (params + grads + optimizer sharded)", "zero3_offload": "FSDP FULL_SHARD + params on CPU",
        "pp": "pipeline, 2 stages, 1F1B, 2 micro-batches", "cp": "context parallel: each sequence split in time (ring attention)"}
os.chdir("/kaggle/working")
bench = []
for s in STRATS:
    n = 1 if s == "single" else 2
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={n}", "--master_port=29511", "dt_bench.py", "--strategy", s]
    print(f">>> {s}: {WHAT[s]}", flush=True)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=45 * 60)
        res = [json.loads(l[13:]) for l in p.stdout.splitlines() if l.startswith("BENCH_RESULT ")]
        if res:
            bench.append(res[0]); print("   ", {k: v for k, v in res[0].items() if k != "losses"})
        else:
            bench.append({"strategy": s, "ok": False, "error": "crashed (see log)"})
            print("    FAILED. last lines of the log:\\n" + "\\n".join((p.stdout + p.stderr).splitlines()[-40:]))
    except subprocess.TimeoutExpired:
        bench.append({"strategy": s, "ok": False, "error": "timeout 45 min"}); print("    TIMEOUT")
    json.dump(bench, open("bench_results.json", "w"), indent=1)
"""),
    code("""
# Results + sanity check: every strategy sees the same 2 sequences per step, so its per-step loss must match 1 GPU
import pandas as pd
ref = next((b["losses"] for b in bench if b["strategy"] == "single" and b.get("ok")), None)
tab = []
for b in bench:
    r = {"strategy": b["strategy"], "what": WHAT[b["strategy"]]}
    if b.get("ok"):
        r.update({"tokens/s": b["real_tokens_per_s"], "step s": f'{b["step_s_mean"]} ± {b["step_s_std"]}',
                  "peak GB (max GPU)": b["peak_mem_gb_max_gpu"], "comm share": b["comm_share"],
                  "max |loss - 1 GPU|": round(max(abs(x - y) for x, y in zip(b["losses"], ref)), 4) if ref else None})
    else:
        r["error"] = b.get("error")
    tab.append(r)
display(pd.DataFrame(tab))
print("loss check: differences of ~0.01 are fp16 rounding; a strategy that changes the maths differs by much more")
"""),
    md("## 5. LoRA fine-tune (DDP) + before/after evaluation on held-out episodes"),
    writefile("finetune.py", "finetune.py"),
    code("""
!cd /kaggle/working && python -m torch.distributed.run --nproc_per_node=2 --master_port=29512 finetune.py --epochs 2 --minutes 120 2>&1 | grep -E "FT_|Error|error|Traceback" | grep -v Warning
"""),
    code("""
import json
r = json.load(open("/kaggle/working/ft_out/ft_result.json"))["result"]
for k, v in r.items(): print(f"{k:24s} {v}")
from IPython.display import Audio, display
for i in range(3):
    for name in ("base", "finetuned"):
        f = f"/kaggle/working/ft_out/{i:02d}_{name}.wav"
        if os.path.exists(f): print(i, name); display(Audio(f))
"""),
    md("""
## 6. SCOOBY GPU overload attack on real NVIDIA GPUs (RL agent vs no agent)
3 training nodes on 2 T4s: `mac-m2` and `win-gpu-1` share GPU 0, `win-gpu-0` is alone on GPU 1 (the names come from
the laptop plan). The attack hits `win-gpu-0`: a real process that takes GPU 1's compute, then fills its memory to
92% (levels 1 -> 3, 20 s each, 90 s). Throughput = trained samples per second from the controller's step history.
Each run: 60 s normal training, then the 90 s attack. Same model, workload and attack in every run.
"""),
    code("""
!rm -rf /kaggle/working/scooby && git clone -q -b feat/scooby-demo https://github.com/RajvanshMalhotra/final_year_project.git /kaggle/working/scooby
!cd /kaggle/working/scooby && git log --oneline -1
"""),
    code("""
import subprocess, time, os, signal, json, httpx, statistics
D = "/kaggle/working/scooby"
def run(agent, port):
    env = dict(os.environ, SCOOBY_NUM_GPUS="2")
    log = open(f"/kaggle/working/attack_{agent}_{port}.log", "w")
    p = subprocess.Popen([sys.executable, "-m", "demo.controller", "--port", str(port), "--store-port", str(port + 1000),
                          "--agent", agent, "--device", "cuda", "--no-emulate", "--model-size", "gpu", "--manual-load"],
                         cwd=D, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):                                  # wait until all 3 nodes train
            try:
                s = httpx.get(url + "/api/state", timeout=2).json()
                if sum(n["status"] == "training" for n in s["nodes"]) == 3 and s["history"]: break
            except Exception: pass
            time.sleep(1)
        time.sleep(60); t_att = time.time()
        r = httpx.post(url + "/api/attack", json={"node": "win-gpu-0", "ramp_s": 20, "duration": 90}, timeout=10)
        assert r.status_code == 200, r.text
        time.sleep(95)
        s = httpx.get(url + "/api/state", params={}, timeout=5).json()
        h = s["history"]
        rate = lambda a, b: [x["samples_s"] for x in h if a <= x["t"] < b]
        before, during = rate(t_att - 60, t_att), rate(t_att, t_att + 90)
        ev = [e for e in s["events"] if e.get("kind") in ("crash", "evict", "agent", "dead", "rebalance") or "crash" in json.dumps(e)]
        return {"agent": agent, "samples_s_before": round(statistics.mean(before), 2), "samples_s_during": round(statistics.mean(during), 2),
                "kept_pct": round(100 * statistics.mean(during) / statistics.mean(before), 1),
                "steps_before": len(before), "steps_during": len(during), "decisions": s["decisions"][-10:], "events": ev[-15:]}
    finally:
        os.killpg(p.pid, signal.SIGTERM); time.sleep(5)
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        subprocess.run("pkill -f demo[.]node; pkill -f demo[.]stressor", shell=True); time.sleep(5)

attack = []
for rep in range(3):
    for agent in ("rl", "off"):                               # interleaved, so drift hits both equally
        try:
            r = run(agent, 8100 + 10 * len(attack)); r["repeat"] = rep
        except Exception as e:
            r = {"agent": agent, "repeat": rep, "error": repr(e)}
        attack.append(r); print({k: v for k, v in r.items() if k not in ("decisions", "events")}, flush=True)
        json.dump(attack, open("/kaggle/working/attack_results.json", "w"), indent=1)
for a in ("rl", "off"):
    v = [r["kept_pct"] for r in attack if r["agent"] == a and "kept_pct" in r]
    if v: print(f"{a:4s}: throughput kept during the attack {statistics.mean(v):.1f}% (runs: {v})")
"""),
    code("""
# 7. Everything in one file (Output tab -> scooby_results.zip). The LoRA adapter is ~150 MB.
!cd /kaggle/working && zip -qr scooby_results.zip bench_results.json attack_results.json attack_*.log ft_out && ls -lh scooby_results.zip
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "SCOOBY_Kaggle_T4x2.ipynb")
json.dump(nb, open(out, "w"), indent=1, ensure_ascii=False)
print(out, len(cells), "cells")

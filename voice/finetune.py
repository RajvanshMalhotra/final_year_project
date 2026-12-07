"""LoRA fine-tune of Maya1 on the Hindi storytelling clips with DDP on 2x T4, then a before/after evaluation on the
held-out episodes (never trained on):

  1. held-out loss on the real audio tokens (teacher forced), base vs fine-tuned: the clean, low-noise metric
  2. speech: rank 0 generates each held-out sentence with the base model (adapter off) and the fine-tuned model
     (adapter on), same sampling seed, decodes with SNAC, transcribes with Whisper (Hindi) and reports the
     character error rate (CER) against the real transcript; the wavs are saved for a listening test

    torchrun --nproc_per_node 2 finetune.py --epochs 2 --minutes 120
Prints `FT_RESULT {json}`; writes /kaggle/working/ft_out/.
"""
import argparse
import json
import math
import os
import random
import re
import time

import torch
import torch.distributed as dist
import torch.nn as nn

from dt_bench import MODEL_ID, build, collate, lm_loss, load_rows

OUT = "/kaggle/working/ft_out"
SNAC_LO, SNAC_HI, OFFSET, EOS_SPEECH = 128266, 156937, 128266, 128258


@torch.no_grad()
def heldout_loss(model, rows, seq_len, device, rank, world):
    model.eval()
    tot, n = torch.zeros(2, device=device), 0
    for b in rows[rank::world]:
        ids, lab = collate([b], seq_len)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(input_ids=ids.to(device)).logits
        k = (lab[:, 1:] != -100).sum().item()
        tot += torch.tensor([lm_loss(lg, lab.to(device)).item() * k, k], device=device)
    dist.all_reduce(tot)
    model.train()
    return round((tot[0] / tot[1]).item(), 4)


def unpack(tokens):
    """Model card decoding: 7 tokens per frame -> SNAC levels with 1, 2 and 4 codes per frame."""
    t = [x for x in tokens if SNAC_LO <= x <= SNAC_HI]
    t = t[:len(t) // 7 * 7]
    l1, l2, l3 = [], [], []
    for i in range(0, len(t), 7):
        f = [(x - OFFSET) % 4096 for x in t[i:i + 7]]
        l1.append(f[0]); l2 += [f[1], f[4]]; l3 += [f[2], f[3], f[5], f[6]]
    return l1, l2, l3


def cer(ref, hyp):
    norm = lambda s: re.sub(r"[\s\.,!?।\"'\-–—:;()]", "", s)
    r, h = norm(ref), norm(hyp)
    if not r:
        return None
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / len(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/kaggle/working/dataset/train_manifest.jsonl")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=120, help="training time budget; stops at the first limit")
    ap.add_argument("--accum", type=int, default=4, help="sequences per GPU per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--heldout", default="14,15")
    ap.add_argument("--n-speech", type=int, default=20, help="held-out sentences for the speech (CER) test")
    a = ap.parse_args()
    a.strategy = "ddp"

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    os.makedirs(OUT, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    held = {f"{int(x):02d}" for x in a.heldout.split(",")}
    train, sk_tr = load_rows(a.manifest, tok, a.seq_len, "train", held)
    test, sk_te = load_rows(a.manifest, tok, a.seq_len, "test", held)
    assert train and test, f"train {len(train)} / test {len(test)} rows: check --heldout against the file names"

    peft_model = build(a, rank, world, device).to(device)
    loss_base = heldout_loss(peft_model, test, a.seq_len, device, rank, world)   # LoRA B = 0: exactly the base model
    model = nn.parallel.DistributedDataParallel(peft_model, device_ids=[local])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")
    steps_per_epoch = len(train) // (world * a.accum)
    total = steps_per_epoch * a.epochs
    warm = max(1, total // 20)
    lr_at = lambda s: a.lr * min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total))))
    log, step, t0 = [], 0, time.time()
    stop = torch.zeros(1, device=device)
    for ep in range(a.epochs):
        order = list(range(len(train)))
        random.Random(100 + ep).shuffle(order)
        mine = order[rank::world]
        for s in range(steps_per_epoch):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for k in range(a.accum):
                ids, lab = collate([train[mine[s * a.accum + k]]], a.seq_len)
                ctx = model.no_sync() if k < a.accum - 1 else torch.enable_grad()
                with ctx:
                    with torch.autocast("cuda", dtype=torch.float16):
                        lg = model(input_ids=ids.to(device)).logits
                    loss = lm_loss(lg, lab.to(device)) / a.accum
                    scaler.scale(loss).backward()
                tot += loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            step += 1
            if rank == 0 and step % 10 == 0:
                log.append({"step": step, "epoch": ep, "loss": round(tot, 4), "min": round((time.time() - t0) / 60, 1)})
                print("FT_STEP", json.dumps(log[-1]), flush=True)
            stop[0] = float((time.time() - t0) / 60 > a.minutes)
            dist.all_reduce(stop)                           # both ranks stop at the same step
            if stop.item():
                break
        if stop.item():
            break
    train_min = round((time.time() - t0) / 60, 1)
    loss_ft = heldout_loss(peft_model, test, a.seq_len, device, rank, world)
    if rank == 0:
        peft_model.save_pretrained(f"{OUT}/maya1_hindi_lora")
    dist.barrier()
    del model
    dist.destroy_process_group()
    if rank != 0:
        return

    # ---- speech test on rank 0: base (adapter off) vs fine-tuned (adapter on), same seed per sentence
    from snac import SNAC
    from transformers import pipeline
    import soundfile as sf
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-medium", dtype=torch.float16, device=local)
    peft_model.eval()
    core = peft_model.base_model.model                  # generation needs the KV cache; training had it off
    core.gradient_checkpointing_disable()
    core.config.use_cache = True
    random.Random(7).shuffle(test)
    rows = []
    for i, (ids, lab, r) in enumerate(test[:a.n_speech]):
        prompt = [x for x, y in zip(ids, lab) if y == -100]           # the prefix up to the speech-start token
        row = {"i": i, "text": r["text"], "description": r["voice_description"]}
        for name in ("base", "finetuned"):
            torch.manual_seed(1000 + i)
            gen_kw = dict(max_new_tokens=2048, do_sample=True, temperature=0.4, top_p=0.9, repetition_penalty=1.1,
                          eos_token_id=EOS_SPEECH, pad_token_id=128001)
            x = torch.tensor([prompt], device=device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                if name == "base":
                    with peft_model.disable_adapter():
                        out = peft_model.generate(input_ids=x, **gen_kw)
                else:
                    out = peft_model.generate(input_ids=x, **gen_kw)
            l1, l2, l3 = unpack(out[0, len(prompt):].tolist())
            if len(l1) < 4:
                row[name] = {"cer": None, "seconds": 0, "note": "no audio tokens generated"}
                continue
            codes = [torch.tensor(l, device=device).unsqueeze(0) for l in (l1, l2, l3)]
            with torch.no_grad():
                wav = snac.decode(codes).squeeze().float().cpu().numpy()
            path = f"{OUT}/{i:02d}_{name}.wav"
            sf.write(path, wav, 24000)
            hyp = asr({"raw": __import__("librosa").resample(wav, orig_sr=24000, target_sr=16000), "sampling_rate": 16000},
                      generate_kwargs={"language": "hindi", "task": "transcribe"})["text"]
            row[name] = {"cer": cer(r["text"], hyp), "seconds": round(len(wav) / 24000, 1), "asr": hyp}
        rows.append(row)
        print("FT_SPEECH", json.dumps(row, ensure_ascii=False), flush=True)
    json.dump(rows, open(f"{OUT}/speech_test.json", "w"), ensure_ascii=False, indent=1)

    def mean_cer(name):
        v = [r[name]["cer"] for r in rows if r.get(name) and r[name]["cer"] is not None]
        return (round(sum(v) / len(v), 3), len(v)) if v else (None, 0)
    paired = [(r["base"]["cer"], r["finetuned"]["cer"]) for r in rows
              if r["base"]["cer"] is not None and r["finetuned"]["cer"] is not None]
    better = sum(f < b for b, f in paired); worse = sum(f > b for b, f in paired)
    res = {"train_rows": len(train), "test_rows": len(test), "skipped_too_long": sk_tr + sk_te,
           "heldout_episodes": sorted(held), "optimizer_steps": step, "train_minutes": train_min,
           "heldout_loss_base": loss_base, "heldout_loss_finetuned": loss_ft,
           "cer_base": mean_cer("base"), "cer_finetuned": mean_cer("finetuned"),
           "cer_paired_n": len(paired), "cer_finetuned_better": better, "cer_finetuned_worse": worse,
           "note": "CER via whisper-medium (Hindi) on generated audio; one sample per sentence and model, same seed"}
    json.dump({"result": res, "train_log": log}, open(f"{OUT}/ft_result.json", "w"), indent=1)
    print("FT_RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

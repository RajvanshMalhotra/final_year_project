"""W2 distributed-training strategy benchmark on Kaggle 2x T4, while LoRA-fine-tuning Maya1 (3.3B Llama TTS) on the
Hindi storytelling clips from prepare_dataset.py. Corrected version of the first notebook (7 Dec):

  * real DDP (DistributedDataParallel), not FSDP NO_SHARD under the name "DDP"
  * ZeRO-1 (DDP + ZeroRedundancyOptimizer), ZeRO-2 (FSDP SHARD_GRAD_OP), ZeRO-3 (FSDP FULL_SHARD), ZeRO-3 + CPU offload
  * LoRA weights kept in fp32 (fp16 AdamW loses small updates: eps 1e-8 is below fp16 resolution); the frozen base is
    fp16; compute under fp16 autocast with a loss scaler (T4 has no bf16)
  * Maya1's official prompt format (the first notebook dropped the text-end token 128009)
  * clips longer than --seq-len are skipped, not truncated (truncation cut off the end-of-speech token)
  * the SAME global batch for every strategy (2 sequences per step; 1 GPU uses 2 accumulation steps), same data order,
    lora_dropout 0, same seed -> the per-step loss must match across strategies (sanity check: a strategy that changes
    the maths shows up here)
  * tokens/s counts real (non-padding) tokens; 3 warmup + 20 measured steps, mean and std; peak memory = max over GPUs;
    communication share from a profiler trace of 2 extra steps (NCCL kernel time / step time, rank 0)
  * HSDP is NOT run: with 2 GPUs its mesh is (1 replica x 2 shards), which is exactly FSDP; it needs >= 4 GPUs

    torchrun --nproc_per_node 2 dt_bench.py --strategy ddp      (single: torchrun --nproc_per_node 1 ... single)
Prints one line `BENCH_RESULT {json}` from rank 0.
"""
import argparse
import functools
import json
import os
import random
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

MODEL_ID = "maya-research/maya1"
SOH, EOH, SOA, SOS, EOS_SPEECH, TEXT_EOT, BOS = 128259, 128260, 128261, 128257, 128258, 128009, 128000
PAD = 128001
GLOBAL_BATCH = 2


def encode(tok, item):
    """Maya1 build_prompt (model card): SOH BOS <description="..."> text EOT EOH SOA SOS | audio codes | end-of-speech."""
    text = f'<description="{item["voice_description"]}"> {item["text"]}'
    prefix = [SOH, BOS] + tok.encode(text, add_special_tokens=False) + [TEXT_EOT, EOH, SOA, SOS]
    audio = list(item["snac_tokens"]) + [EOS_SPEECH]
    return prefix + audio, [-100] * len(prefix) + audio


def load_rows(manifest, tok, seq_len, split, heldout_videos):
    rows = [json.loads(l) for l in open(manifest, encoding="utf-8") if l.strip()]
    out, skipped = [], 0
    for r in rows:
        vid = os.path.basename(r["audio_path"]).split("_")[0]
        if (vid in heldout_videos) != (split == "test"):
            continue
        ids, lab = encode(tok, r)
        if len(ids) > seq_len:
            skipped += 1
            continue
        out.append((ids, lab, r))
    return out, skipped


def collate(batch, seq_len):
    ids = torch.full((len(batch), seq_len), PAD, dtype=torch.long)
    lab = torch.full((len(batch), seq_len), -100, dtype=torch.long)
    for i, (a, b, _) in enumerate(batch):
        ids[i, :len(a)] = torch.tensor(a)
        lab[i, :len(b)] = torch.tensor(b)
    return ids, lab


def lm_loss(logits, labels):
    """Mean over target tokens, next-token shifted (same as HF), computed in fp32."""
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1),
                           ignore_index=-100)


class Stage(nn.Module):
    """One pipeline stage: a contiguous slice of decoder layers (+ embeddings on the first, norm + head on the last).
    Each layer is activation-checkpointed so memory is comparable with the other strategies."""

    def __init__(self, causal_lm, idx, n):
        super().__init__()
        m = causal_lm.model
        L = len(m.layers)
        per = L // n
        lo, hi = idx * per, (L if idx == n - 1 else (idx + 1) * per)
        self.embed = m.embed_tokens if idx == 0 else None
        self.rotary = m.rotary_emb
        self.layers = nn.ModuleList(m.layers[lo:hi])
        self.norm = m.norm if idx == n - 1 else None
        self.head = causal_lm.lm_head if idx == n - 1 else None

    def _layer(self, layer, h, pos, pe):
        out = layer(h, attention_mask=None, position_ids=pos, position_embeddings=pe)
        return out[0] if isinstance(out, tuple) else out     # newer transformers return the tensor, older a tuple

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16):
            h = self.embed(x) if self.embed is not None else x
            pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
            pe = self.rotary(h, pos)
            for layer in self.layers:
                h = checkpoint(self._layer, layer, h, pos, pe, use_reentrant=False)
            return self.head(self.norm(h)) if self.head is not None else h


def build(args, rank, world, device):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    # stagger loading: Kaggle has ~29 GB host RAM for both processes
    for r in range(world):
        if r == rank:
            base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, low_cpu_mem_usage=True,
                                                        attn_implementation="sdpa")
        if world > 1:
            dist.barrier()
    base.config.use_cache = False
    if args.strategy != "pp":
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    cfg = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    torch.manual_seed(0)                                   # identical LoRA init on every rank and every strategy
    model = get_peft_model(base, cfg)
    for n_, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()                        # fp32 LoRA master weights
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True,
                    choices=["single", "ddp", "zero1", "zero2", "zero3", "zero3_offload", "pp", "cp"])
    ap.add_argument("--manifest", default="/kaggle/working/dataset/train_manifest.jsonl")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--heldout", default="14,15", help="playlist indices kept out of training (test split)")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    st = args.strategy
    assert (st == "single") == (world == 1), "single runs on 1 GPU, every other strategy on 2"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    held = {f"{int(x):02d}" for x in args.heldout.split(",")}
    rows, skipped = load_rows(args.manifest, tok, args.seq_len, "train", held)
    random.Random(0).shuffle(rows)
    n_total = args.warmup + args.steps

    def global_batch(step):                                # the same 2 sequences at step s, whatever the strategy
        i = (step * GLOBAL_BATCH) % (len(rows) - GLOBAL_BATCH)
        return rows[i:i + GLOBAL_BATCH]

    model = build(args, rank, world, device)
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy, MixedPrecision, CPUOffload
    from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
    scaler = torch.amp.GradScaler("cuda")
    sched = None
    if st in ("single", "cp"):
        model = model.to(device)
    elif st in ("ddp", "zero1"):
        model = nn.parallel.DistributedDataParallel(model.to(device), device_ids=[local])
    elif st.startswith("zero"):
        from peft.utils.other import fsdp_auto_wrap_policy
        model = FSDP(model, auto_wrap_policy=fsdp_auto_wrap_policy(model),
                     sharding_strategy=ShardingStrategy.SHARD_GRAD_OP if st == "zero2" else ShardingStrategy.FULL_SHARD,
                     mixed_precision=MixedPrecision(param_dtype=torch.float16, reduce_dtype=torch.float32,
                                                    buffer_dtype=torch.float16),
                     cpu_offload=CPUOffload(offload_params=True) if st == "zero3_offload" else None,
                     device_id=None if st == "zero3_offload" else local, use_orig_params=True,
                     sync_module_states=False)
        scaler = ShardedGradScaler()
    elif st == "pp":
        from torch.distributed.pipelining import PipelineStage, Schedule1F1B
        stage_mod = Stage(model.base_model.model, rank, world).to(device)
        model = stage_mod
        stage = PipelineStage(stage_mod, rank, world, device)
        scale = 1024.0                                     # static loss scale for the pipeline (no dynamic scaler API)
        sched = Schedule1F1B(stage, n_microbatches=GLOBAL_BATCH, loss_fn=lambda lg, y: lm_loss(lg, y) * scale)

    params = [p for p in model.parameters() if p.requires_grad]
    if st == "zero1":
        from torch.distributed.optim import ZeroRedundancyOptimizer
        opt = ZeroRedundancyOptimizer(params, optimizer_class=torch.optim.AdamW, lr=args.lr)
    else:
        opt = torch.optim.AdamW(params, lr=args.lr)

    def run_step(step):
        """One optimizer step on the global batch. Returns (loss of the global batch, real tokens)."""
        batch = global_batch(step)
        real = sum(len(b[0]) for b in batch)
        opt.zero_grad(set_to_none=True)
        if st == "single":
            tot = 0.0
            for b in batch:                                # 2 accumulation steps of 1 sequence
                ids, lab = collate([b], args.seq_len)
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = model(input_ids=ids.to(device)).logits
                loss = lm_loss(lg, lab.to(device)) / GLOBAL_BATCH
                scaler.scale(loss).backward()
                tot += loss.item()
            scaler.step(opt); scaler.update()
            return tot, real
        if st in ("ddp", "zero1") or st.startswith("zero"):
            ids, lab = collate([batch[rank]], args.seq_len)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(input_ids=ids.to(device)).logits
            loss = lm_loss(lg, lab.to(device))
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            t = loss.detach().clone(); dist.all_reduce(t); return t.item() / world, real
        if st == "pp":
            ids, lab = collate(batch, args.seq_len)
            losses = []
            if rank == 0:
                sched.step(ids.to(device))
            else:
                sched.step(target=lab.to(device), losses=losses)
            for p in params:
                if p.grad is not None:
                    p.grad.div_(scale)
            opt.step()
            t = torch.tensor([sum(l.item() for l in losses) / scale / GLOBAL_BATCH if losses else 0.0], device=device)
            dist.broadcast(t, src=world - 1)
            return t.item(), real
        if st == "cp":
            # both GPUs hold the whole model and split every sequence along time (ring attention). Labels are shifted
            # BEFORE sharding, so each token's target stays with it; loss = global sum / global count.
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.tensor.experimental import context_parallel
            mesh = getattr(run_step, "mesh", None) or init_device_mesh("cuda", (world,), mesh_dim_names=("cp",))
            run_step.mesh = mesh
            tot = 0.0
            for b in batch:
                ids, lab = collate([b], args.seq_len)
                tgt = torch.full_like(lab, -100); tgt[:, :-1] = lab[:, 1:]
                ids, tgt = ids.to(device), tgt.to(device)
                pos = torch.arange(args.seq_len, device=device).unsqueeze(0)
                n_glob = torch.tensor([(tgt != -100).sum().item()], device=device, dtype=torch.float)
                with context_parallel(mesh, buffers=[ids, tgt, pos], buffer_seq_dims=[1, 1, 1]):
                    with torch.autocast("cuda", dtype=torch.float16):
                        lg = model(input_ids=ids, position_ids=pos).logits
                    s = F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), tgt.reshape(-1), ignore_index=-100,
                                        reduction="sum")
                    loss = s / n_glob / GLOBAL_BATCH
                    scaler.scale(loss).backward()
                t = loss.detach().clone(); dist.all_reduce(t); tot += t.item()
            for p in params:
                if p.grad is not None:
                    dist.all_reduce(p.grad)              # each rank holds the gradient of its half of the tokens
            scaler.step(opt); scaler.update()
            return tot, real

    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    times, losses, toks = [], [], []
    err = None
    try:
        for s in range(n_total):
            torch.cuda.synchronize(); dist.barrier(); t0 = time.perf_counter()
            loss, real = run_step(s)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            losses.append(round(loss, 4))
            if s >= args.warmup:
                times.append(dt); toks.append(real)
        # communication share: profile 2 more steps, NCCL kernel time / wall time (rank 0)
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for s in range(n_total, n_total + 2):
                run_step(s)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
        nccl = sum((getattr(e, "device_time_total", 0) or 0) for e in prof.key_averages() if "nccl" in e.key.lower())
        comm_share = round(nccl / 1e6 / wall, 3)
    except torch.cuda.OutOfMemoryError as e:
        err = "out of memory: " + str(e).split("\n")[0][:200]
    peak = torch.tensor([torch.cuda.max_memory_allocated(device) / 2**30], device=device)
    if world > 1:
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    if rank == 0:
        if err:
            res = {"strategy": st, "gpus": world, "ok": False, "error": err, "peak_mem_gb": round(peak.item(), 2)}
        else:
            mean = sum(times) / len(times)
            std = (sum((t - mean) ** 2 for t in times) / (len(times) - 1)) ** 0.5
            res = {"strategy": st, "gpus": world, "ok": True, "seq_len": args.seq_len, "global_batch": GLOBAL_BATCH,
                   "train_rows": len(rows), "skipped_too_long": skipped, "measured_steps": len(times),
                   "step_s_mean": round(mean, 3), "step_s_std": round(std, 3),
                   "real_tokens_per_s": round(sum(toks) / sum(times), 1),
                   "peak_mem_gb_max_gpu": round(peak.item(), 2), "comm_share": comm_share, "losses": losses,
                   "torch": torch.__version__}
        print("BENCH_RESULT " + json.dumps(res), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

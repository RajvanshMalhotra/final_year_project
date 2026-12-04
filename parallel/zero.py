"""
P1 ZeRO-1 and ZeRO-2, written by hand so the idea is visible.

The parameters are viewed as one long vector cut into `world` equal chunks (last one
padded). Rank r owns chunk r.
  ZeRO-1: all ranks get the full averaged gradient; AdamW state exists only for own chunk.
  ZeRO-2: each rank also receives (and keeps) only the averaged gradient of its own chunk.
After the update every rank gathers all chunks, so each again holds the full weights.

Limit (say this in the report): autograd still builds the full local gradient before it is
reduced. DeepSpeed reduces bucket by bucket DURING backward, so it lowers peak memory
more than this teaching version does.
"""
import torch
import torch.distributed as dist

from demo.tinygpt import loss_fn
from parallel.common import Context, parse_args


def main() -> None:
    ctx = Context(parse_args(lambda ap: ap.add_argument("--stage", type=int, choices=[1, 2], default=1)))
    if ctx.world < 2:
        raise SystemExit("use torchrun --nproc_per_node=2 or more")
    stage, rank, world = ctx.args.stage, ctx.rank, ctx.world
    model = ctx.model()
    params = list(model.parameters())
    total = sum(p.numel() for p in params)
    chunk = (total + world - 1) // world

    def flatten(tensors):
        flat = torch.zeros(chunk * world, device=ctx.device)
        flat[:total] = torch.cat([t.reshape(-1) for t in tensors])
        return flat

    own = torch.nn.Parameter(flatten([p.detach() for p in params]).chunk(world)[rank].clone())
    opt = ctx.optimizer([own])  # optimizer state is 1/world of the model

    def step(i):
        model.zero_grad(set_to_none=True)
        loss = loss_fn(model, *ctx.rows(i))
        loss.backward()
        flat = flatten([p.grad for p in params])
        model.zero_grad(set_to_none=True)
        if stage == 1:
            dist.all_reduce(flat)
            own.grad = flat.chunk(world)[rank] / world
        else:
            parts = [c.clone() for c in flat.chunk(world)]
            del flat
            for owner, part in enumerate(parts):
                dist.reduce(part, dst=owner)  # sum arrives only at the owner
            own.grad = parts[rank] / world
            del parts
        opt.step()
        own.grad = None
        gathered = [torch.empty_like(own) for _ in range(world)]
        dist.all_gather(gathered, own.detach())
        full, at = torch.cat(gathered), 0
        with torch.no_grad():
            for p in params:
                p.copy_(full[at:at + p.numel()].view_as(p))
                at += p.numel()
        return ctx.mean(loss.item())

    ctx.run(f"zero{stage}", model, step,
            extra={"optimizer_params_per_rank": own.numel(), "total_params": total})


if __name__ == "__main__":
    main()

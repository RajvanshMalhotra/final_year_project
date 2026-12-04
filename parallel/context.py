"""
P4 Context parallel: each rank processes one slice of every sequence.

Attention at position t needs keys/values of all positions <= t, so ranks all-gather K and V
(with a matching backward) and apply a causal mask for their own offset.

This is the all-gather variant, NOT Ring Attention: it splits the compute and the
activations, but each rank still holds the full K and V during attention.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F

from parallel.common import Context, parse_args


class AllGather(torch.autograd.Function):
    """Concatenate along the sequence axis. Backward: sum every rank's gradient, keep own slice."""

    @staticmethod
    def forward(ctx, x):
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, x.contiguous())
        return torch.cat(parts, dim=2)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad)
        return grad.chunk(dist.get_world_size(), dim=2)[dist.get_rank()].contiguous()


def forward_slice(model, idx, offset):
    """Same maths as TinyGPT.forward, for positions offset .. offset+T-1."""
    B, T = idx.shape
    pos = torch.arange(offset, offset + T, device=idx.device)
    x = model.tok(idx) + model.pos(pos)
    keys = torch.arange(T * dist.get_world_size(), device=idx.device)
    mask = keys[None, :] <= pos[:, None]  # [local queries, all keys]
    for b in model.blocks:
        D = x.shape[2]
        q, k, v = b.qkv(b.ln1(x)).split(D, dim=2)
        q, k, v = (t.reshape(B, T, b.heads, D // b.heads).transpose(1, 2) for t in (q, k, v))
        k, v = AllGather.apply(k), AllGather.apply(v)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + b.proj(a.transpose(1, 2).reshape(B, T, D))
        x = x + b.mlp(b.ln2(x))
    return model.head(model.ln(x))


def main() -> None:
    ctx = Context(parse_args())
    if ctx.world < 2:
        raise SystemExit("use torchrun --nproc_per_node=2 or more")
    if ctx.args.ctx % ctx.world:
        raise SystemExit("--ctx must divide evenly by the number of processes")
    model = ctx.model()
    opt = ctx.optimizer(model.parameters())
    n = ctx.args.ctx // ctx.world
    start = ctx.rank * n

    def step(i):
        x, y = ctx.batch(i)
        opt.zero_grad(set_to_none=False)
        logits = forward_slice(model, x[:, start:start + n], start)
        # this rank's share of the GLOBAL mean loss
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               y[:, start:start + n].reshape(-1), reduction="sum") / y.numel()
        loss.backward()
        for p in model.parameters():
            dist.all_reduce(p.grad)  # SUM: shares add up to the full gradient
        opt.step()
        total = loss.detach().clone()
        dist.all_reduce(total)
        return total.item()

    ctx.run("context", model, step)


if __name__ == "__main__":
    main()

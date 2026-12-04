"""P1 DDP: every rank holds the whole model, takes part of the batch, gradients are averaged."""
from torch.nn.parallel import DistributedDataParallel

from demo.tinygpt import loss_fn
from parallel.common import Context, parse_args


def main() -> None:
    ctx = Context(parse_args())
    if ctx.world < 2:
        raise SystemExit("use torchrun --nproc_per_node=2 or more")
    model = ctx.model()
    ids = [ctx.device.index] if ctx.device.type == "cuda" else None
    wrapped = DistributedDataParallel(model, device_ids=ids)
    opt = ctx.optimizer(wrapped.parameters())

    def step(i):
        opt.zero_grad()
        loss = loss_fn(wrapped, *ctx.rows(i))
        loss.backward()  # DDP all-reduces (averages) the gradients here
        opt.step()
        return ctx.mean(loss.item())

    ctx.run("ddp", model, step)


if __name__ == "__main__":
    main()

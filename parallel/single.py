"""Baseline: one process, whole batch. Every other method must match its losses."""
from demo.tinygpt import loss_fn
from parallel.common import Context, parse_args


def main() -> None:
    ctx = Context(parse_args())
    if ctx.world != 1:
        raise SystemExit("run the baseline with one process: python -m parallel.single")
    model = ctx.model()
    opt = ctx.optimizer(model.parameters())

    def step(i):
        opt.zero_grad()
        loss = loss_fn(model, *ctx.batch(i))
        loss.backward()
        opt.step()
        return loss.item()

    ctx.run("single", model, step)


if __name__ == "__main__":
    main()

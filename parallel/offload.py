"""
P4 CPU offload (ZeRO-Offload style): master weights, gradients and AdamW state live in CPU
RAM; the device keeps only the working copy of the weights. --activations also parks the
tensors saved for backward in CPU RAM.

Works with 1 or more processes. Memory is only saved when the device is a GPU; on CPU
this checks correctness only.
"""
import contextlib

import torch
import torch.distributed as dist

from demo.tinygpt import loss_fn
from parallel.common import Context, parse_args


def main() -> None:
    ctx = Context(parse_args(lambda ap: ap.add_argument("--activations", action="store_true")))
    model = ctx.model()
    params = list(model.parameters())
    masters = [torch.nn.Parameter(p.detach().to("cpu", copy=True)) for p in params]
    opt = ctx.optimizer(masters)

    def step(i):
        model.zero_grad(set_to_none=True)
        parked = (torch.autograd.graph.save_on_cpu(pin_memory=ctx.device.type == "cuda")
                  if ctx.args.activations else contextlib.nullcontext())
        with parked:
            loss = loss_fn(model, *ctx.rows(i))
        loss.backward()
        for p, m in zip(params, masters):
            if ctx.world > 1:
                dist.all_reduce(p.grad)
                p.grad /= ctx.world
            m.grad = p.grad.to("cpu", copy=True)
            p.grad = None
        opt.step()  # runs on the CPU
        with torch.no_grad():
            for p, m in zip(params, masters):
                p.copy_(m)
        return ctx.mean(loss.item())

    name = "offload_activations" if ctx.args.activations else "offload"
    ctx.run(name, model, step)


if __name__ == "__main__":
    main()

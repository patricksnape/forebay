import torch
from torch.profiler import profile, schedule

import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0),
        forebay.Image(),
    )
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    .to_torch("cuda:0")
)
model = torch.nn.Conv2d(3, 8, 3).cuda()


def save(prof: profile) -> None:
    prof.export_chrome_trace("data/run-torch.json")
    forebay.add_to_torch_trace("data/run-torch.json")


with (
    forebay.trace(),
    profile(
        schedule=schedule(wait=5, warmup=2, active=5, repeat=1),
        on_trace_ready=save,
    ) as prof,
):
    for step, batch in pipe.steps():
        model(batch["image"].float()).mean().backward()
        prof.step()
        if step == 15:
            break

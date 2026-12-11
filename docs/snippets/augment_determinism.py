import torch

import forebay

ds = forebay.Dataset("data/shapes/ds")
OPS = (
    forebay.RandomScaleCrop((96, 96)),
    forebay.HFlip(0.5),
    forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
    forebay.RandomErasing(0.5),
)


def images(
    seed: int = 7, world_size: int = 1, rank: int = 0, steps: int = 4, start: int | None = None
) -> list[torch.Tensor] | None:
    """Return this rank's slice of the first `steps` image batches, from a global batch of 16."""
    pipe = (
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=16, seed=seed, world_size=world_size, rank=rank)
        )
        .image()
        .transform(forebay.RandomResizedCrop(128), forebay.HFlip(), *OPS)
        .to_torch("cuda:0")
    )
    out = []
    for step, batch in pipe.steps(start):
        out.append(batch["image"].clone())
        if len(out) == steps:
            return out


ref = images()
print("same run twice:     ", all(torch.equal(a, b) for a, b in zip(ref, images())))
print("resumed at step 3:  ", torch.equal(ref[3], images(start=3, steps=1)[0]))
r0, r1 = images(world_size=2, rank=0), images(world_size=2, rank=1)
print(
    "2 ranks == 1 rank:  ", all(torch.equal(torch.cat([a, b]), c) for a, b, c in zip(r0, r1, ref))
)
print("another seed differs:", not torch.equal(images(seed=8)[0], ref[0]))

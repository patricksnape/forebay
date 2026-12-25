import torch

import forebay

ds = forebay.Dataset("data/shapes/ds")
OPS = (
    forebay.RandomScale((0.9, 1.5), stretch=1.1),
    forebay.HFlip(0.5),
    forebay.RandomCrop(96),
    forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
    forebay.RandomErasing(0.5),
)


def images(
    seed: int = 7,
    world_size: int = 1,
    rank: int = 0,
    steps: int = 4,
    start: int | None = None,
) -> list[torch.Tensor] | None:
    """Return this rank's slice of the first `steps` image batches, from a
    global batch of 16."""
    pipe = (
        forebay.Pipeline(
            forebay.Plan(
                ds,
                global_batch_size=16,
                seed=seed,
                world_size=world_size,
                rank=rank,
            ),
            forebay.Image(),
        )
        .transform(forebay.RandomResizedCrop(128), forebay.HFlip(), *OPS)
        .to_torch("cuda:0")
    )
    out = []
    for step, batch in pipe.steps(start):
        out.append(batch["image"].clone())
        if len(out) == steps:
            return out


ref = images()
same_twice = all(torch.equal(a, b) for a, b in zip(ref, images()))
assert same_twice
print("same run twice:     ", same_twice)
resumed = torch.equal(ref[3], images(start=3, steps=1)[0])
assert resumed
print("resumed at step 3:  ", resumed)
r0, r1 = images(world_size=2, rank=0), images(world_size=2, rank=1)
ranks_agree = all(
    torch.equal(torch.cat([a, b]), c) for a, b, c in zip(r0, r1, ref)
)
assert ranks_agree
print("2 ranks == 1 rank:  ", ranks_agree)
seed_differs = not torch.equal(images(seed=8)[0], ref[0])
assert seed_differs
print("another seed differs:", seed_differs)

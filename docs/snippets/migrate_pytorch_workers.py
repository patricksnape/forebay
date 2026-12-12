# forebay has no worker processes behind num_workers, prefetch_factor, pin_memory and
# persistent_workers. Their counterparts are threads, a lookahead and a buffer pool, and the batches
# do not depend on any of them.
import torch

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=32, seed=0)
base = (
    forebay.Pipeline(plan)
    .image()
    .transform(
        forebay.RandomResizedCrop(64),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
        forebay.Normalize((0.5,) * 3, (0.25,) * 3),
    )
)


def first_steps(pipe: forebay.Pipeline, n: int = 3) -> list[tuple[list[int], torch.Tensor]]:
    """The rows and a copy of the images of the first `n` steps."""
    out = []
    for step, batch in pipe:
        out.append((batch["row"].tolist(), batch["image"].clone()))
        if len(out) == n:
            return out


few = forebay.Tuning(loader=forebay.tuning.Loader(threads=2, lookahead=2))
many = forebay.Tuning(
    loader=forebay.tuning.Loader(threads=8, lookahead=8, max_batches_out=6, prefetch=1)
)
few, many = (
    first_steps(base.to_torch("cuda:0", tuning=few)),
    first_steps(base.to_torch("cuda:0", tuning=many)),
)
same = all(a[0] == b[0] and torch.equal(a[1], b[1]) for a, b in zip(few, many))
assert same
print(
    "threads=2 lookahead=2 vs threads=8 lookahead=8:",
    same,
)

# The same knobs as a per-machine profile, to save and load. forebay.tune measures one.
profile = forebay.Tuning(
    loader=forebay.tuning.Loader(threads=4, lookahead=6),
    image=forebay.tuning.Image(staging_buffers=8),
)
print(profile)
pipe = base.to_torch("cuda:0", tuning=profile)

import torch

import forebay

ds = forebay.Dataset("data/shapes/ds")
OPS = (forebay.RandomScaleCrop((96, 96)), forebay.HFlip(0.5), forebay.ColorJitter(0.4, 0.4, 0.4, 0.1), forebay.RandomErasing(0.5))


def images(seed=7, rank=(1, 0), steps=4, start=None):
    """The first `steps` batches of `image` (global batch 16; this rank reads its slice of each)."""
    pipe = forebay.Pipeline(forebay.Plan(ds, batch=16, seed=seed, rank=rank)).image(size=128).augment(*OPS).to_torch("cuda:0")
    out = []
    for step, batch in pipe.iter(start):
        out.append(batch["image"].clone())
        if len(out) == steps:
            return out


ref = images()
print("same run twice:     ", all(torch.equal(a, b) for a, b in zip(ref, images())))
print("resumed at step 3:  ", torch.equal(ref[3], images(start=3, steps=1)[0]))
r0, r1 = images(rank=(2, 0)), images(rank=(2, 1))
print("2 ranks == 1 rank:  ", all(torch.equal(torch.cat([a, b]), c) for a, b, c in zip(r0, r1, ref)))
print("another seed differs:", not torch.equal(images(seed=8)[0], ref[0]))

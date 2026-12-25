from collections import Counter

import forebay

ds = forebay.Dataset("data/sized")  # has width / height attributes
BUCKETS = [(64, 128), (96, 96), (128, 64)]  # (h, w) output shapes

plan = forebay.Plan(
    ds, global_batch_size=8, seed=0, batching=forebay.Buckets(sizes=BUCKETS)
)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize(None, fit=forebay.Fit.COVER), forebay.HFlip())
    .to_torch("cuda:0")
)
shapes = Counter()
for step, batch in pipe.steps():
    shapes[tuple(batch["image"].shape)] += 1  # one bucket per batch
    if step == 23:
        break
print("batches per shape over 24 steps:", dict(shapes))

# Your own assignment instead of the nearest aspect ratio: a bucket index per
# row.
n = forebay.attributes(ds).rows
plan = forebay.Plan(
    ds,
    global_batch_size=8,
    seed=0,
    batching=forebay.Buckets(sizes=BUCKETS, of=[i % 3 for i in range(n)]),
)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize(None, fit=forebay.Fit.COVER), forebay.HFlip())
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    print(
        "bucket_of=...:", tuple(batch["image"].shape), "bucket", batch["bucket"]
    )
    break

# For detection: draw the short side per image, cap the long side, and pad onto
# one canvas per step.
pipe = (
    forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=8, seed=0), forebay.Image()
    )
    .transform(
        forebay.ResizeShortestEdge((96, 128), max_size=192),
        forebay.Pad(multiple_of=32),
        forebay.HFlip(),
    )
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    print(
        "SHORT_EDGE:",
        tuple(batch["image"].shape),
        "image_size (h, w):",
        batch["image_size"][:3].tolist(),
    )
    break

from collections import Counter

import forebay

ds = forebay.Dataset("data/sized")                         # has width / height attributes
BUCKETS = [(64, 128), (96, 96), (128, 64)]            # (h, w) output shapes

pipe = (forebay.Pipeline(forebay.Plan(ds, batch=8, seed=0))
        .image(size=96, crop=forebay.Crop.COVER, buckets=BUCKETS)
        .to_torch("cuda:0"))
shapes = Counter()
for step, batch in pipe:
    shapes[tuple(batch["image"].shape)] += 1          # one bucket per batch
    if step == 23:
        break
print("batches per shape over 24 steps:", dict(shapes))

# Your own assignment instead of the nearest aspect ratio: a bucket index per row.
n = forebay.attributes(ds).rows
pipe = (forebay.Pipeline(forebay.Plan(ds, batch=8, seed=0))
        .image(size=96, crop=forebay.Crop.COVER, buckets=BUCKETS, bucket_of=[i % 3 for i in range(n)])
        .to_torch("cuda:0"))
for step, batch in pipe:
    print("bucket_of=...:", tuple(batch["image"].shape), "bucket", batch["bucket"])
    break

# Detection: the short side drawn per image, the long side capped, padded onto one canvas per step.
pipe = (forebay.Pipeline(forebay.Plan(ds, batch=8, seed=0))
        .image(crop=forebay.Crop.SHORT_EDGE, short_edge=(96, 128), max_size=192, size_divisibility=32)
        .to_torch("cuda:0"))
for step, batch in pipe:
    print("SHORT_EDGE:", tuple(batch["image"].shape), "image_size (h, w):", batch["image_size"][:3].tolist())
    break

"""Variable-size image batches: buckets by aspect ratio (width / height attributes), every batch one
bucket with that bucket's shape, rows == Plan.view, resume, letterbox bars small (nearest aspect),
GPU decoded pool + buckets. python bench/spec/check_image_buckets.py URI"""
import sys

import numpy as np
import forebay as fb

uri = sys.argv[1]
BUCKETS = [(160, 224), (192, 192), (224, 160)]


def pipe(**plan):
    return (fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=32, seed=2, batching=fb.Buckets(sizes=BUCKETS), **plan),
                        fb.Image()).transform(fb.Resize(None, fit=fb.Fit.CONTAIN)).to_torch("cuda:0"))


p = pipe()
bk = p._image_buckets()
print("rows per bucket:", np.bincount(bk, minlength=3).tolist())
v = p.plan.view(steps=40)
seen, rows, black = set(), [], []
for i, (_, b) in enumerate(p.steps()):
    r = b["row"].tolist()
    assert len({int(bk[x]) for x in r}) == 1, "batch mixes buckets"
    h, w = BUCKETS[b["bucket"]]
    assert tuple(b["image"].shape) == (32, 3, h, w), b["image"].shape
    seen.add(b["bucket"])
    rows += r
    black.append((b["image"].float().sum(1) < 6).float().mean().item())
    if i == 39:
        break
assert rows == v.samples["row"].tolist(), "rows != Plan.view"
r2 = []
for i, (_, b) in enumerate(pipe().steps(start_step=20)):
    r2 += b["row"].tolist()
    if i == 4:
        break
assert r2 == rows[20 * 32:25 * 32], "resume differs"
print(f"40 batches: buckets {sorted(seen)}, shapes per bucket, rows == Plan.view, resume ok; "
      f"letterbox black share {np.mean(black):.3f}")
pp = (fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=32, seed=2, weights=fb.Mixture("label", repeat={0: 4}),
                          window=fb.StorageWindow(reuse=4, pool_mb=64, block_mb=4), batching=fb.Buckets(sizes=BUCKETS)),
                  fb.Image()).transform(fb.RandomResizedCrop(None), fb.HFlip()).to_torch("cuda:0", tuning=fb.Tuning(image=fb.tuning.Image(gpu_pool_mb=512))))
for i, (_, b) in enumerate(pp.steps()):
    h, w = BUCKETS[b["bucket"]]
    assert tuple(b["image"].shape[2:]) == (h, w)
    if i == 30:
        break
print("random crops + GPU decoded pool + buckets ok; counters", {k: v for k, v in pp._state["stats"]["lanes"][0].counters().items() if k.startswith("pool")})
print("ok")

import io

import numpy as np
from PIL import Image

import forebay
from forebay import writer

# 800 small JPEGs of noise in four classes (about 10 MB), written as one packed
# dataset in a random order.
rng = np.random.default_rng(0)
jpegs, classes = [], []
for i in range(800):
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)).save(
        buf, "JPEG", quality=90
    )
    jpegs.append(buf.getvalue())
    classes.append(["cat", "dog", "fox", "owl"][rng.integers(4)])
schema = {"image": writer.Blob(), "class": str}
kinds = {"image": forebay.kinds.Kind(forebay.Codec.JPEG, forebay.Role.IMAGE)}
with writer.Writer("data/reuse_ds", schema, kinds=kinds, overwrite=True) as w:
    w.write({"image": jpegs, "class": classes})
ds = forebay.Dataset("data/reuse_ds")

# Oversampling in the plan: the owls three times per epoch, the other classes
# once.
more_owls = forebay.Mixture("class", repeat={"owl": 3})
plans = {
    "global shuffle": dict(shuffle=forebay.Shuffle.GLOBAL),
    "window, reuse=1": dict(
        window=forebay.StorageWindow(reuse=1, pool_mb=2, block_mb=1)
    ),
    "window, reuse=3": dict(
        window=forebay.StorageWindow(reuse=3, pool_mb=2, block_mb=1)
    ),
}
print(f"{'plan':16} {'uses':>5} {'rows':>5} {'reads':>6} {'MB read':>8}")
for name, kw in plans.items():
    plan = forebay.Plan(
        ds, global_batch_size=50, seed=0, weights=more_owls, **kw
    )
    pipe = (
        forebay.Pipeline(plan)
        .image()
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    )
    # the plan's first 20 steps, with no IO and no GPU
    view = pipe.plan_view(steps=20)
    (s,) = view.sql(
        "SELECT COUNT(*) AS uses, COUNT(DISTINCT row) AS rows FROM samples"
    )
    (r,) = view.sql(
        "SELECT SUM(gets) AS gets, SUM(fetched) / 1e6 AS mb FROM steps"
    )
    print(
        f"{name:16} {s['uses']:5d} {s['rows']:5d} {round(r['gets']):6d} {r['mb']:8.2f}"
    )

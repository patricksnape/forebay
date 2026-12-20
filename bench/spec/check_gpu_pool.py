"""GPU decoded pool (images, window plans): batches are identical whatever the pool size (hits are
cut from pooled whole decodes, misses decode whole), the pool really hits under reuse, rows match
Plan.view, and a resumed run matches. python bench/spec/check_gpu_pool.py URI"""
import sys

import numpy as np
import torch
import forebay as fb

uri = sys.argv[1]
STEPS = 60


def pipe(pool_mb, start=0, jpeg=fb.Jpeg.CPU):
    plan = fb.Plan(fb.Dataset(uri), global_batch_size=32, seed=3,
                   weights=fb.Mixture("label", repeat={i: 4 for i in range(0, 1000, 2)}),
                   window=fb.StorageWindow(reuse=4, pool_mb=32, block_mb=4))
    p = fb.Pipeline(plan, fb.Image(jpeg=jpeg)).transform(fb.RandomResizedCrop(160), fb.HFlip()).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=6, lookahead=3),
                                                                                image=fb.tuning.Image(gpu_pool_mb=pool_mb)))
    return (p.steps(start_step=start) if start else p), p


def run(pool_mb, start=0, steps=STEPS, jpeg=fb.Jpeg.CPU):
    it, p = pipe(pool_mb, start, jpeg)
    imgs, rows = [], []
    for i, (_, b) in enumerate(it):
        imgs.append(b["image"].cpu())
        rows += b["row"].tolist()
        if i == steps - 1:
            break
    lane = p._state["stats"]["lanes"][0]
    c = dict(lane.counters())
    it.close() if hasattr(it, "close") else None
    return torch.stack(imgs), rows, c, p


big, rows, cb, p = run(512)
small, rows2, cs, _ = run(1)
assert rows == rows2 == p.plan.view(steps=STEPS).samples["row"].tolist(), "rows differ"
assert torch.equal(big, small), f"pixels depend on the pool: {(big != small).float().mean():.4%} differ"
assert cb["pool_hits"] > 0 and cb["staging_full"] == 0 == cs["staging_full"], (cb, cs)
print(f"pool 512 MB: {cb['pool_hits']} hits, {cb['pool_fills']} fills, {cb['pool_misses']} misses; "
      f"pool 1 MB: {cs['pool_hits']} hits, {cs['pool_misses']} misses; {STEPS} batches identical")
# Plan.view models the hits from the dataset's width / height (the lane: from the headers it
# reads); the lane counts a use when placing it, which runs ahead of the consumed steps.
import numpy as np  # noqa: E402

for mb, c in ((512, cb), (1, cs)):
    _, pp = pipe(mb)
    v = pp.view(steps=STEPS + 20)  # (the pipeline's own planner: its tuning sizes the pool)
    cum = np.cumsum(v.steps["pool_hits"])
    lo, hi = int(cum[STEPS - 1]), int(cum[-1])
    print(f"pool {mb} MB: Plan.view hits {lo} (..{hi} with read-ahead), lane {c['pool_hits']}")
    assert lo <= c["pool_hits"] <= hi, (mb, lo, hi, c["pool_hits"])
    assert v.samples["pool_hit"].sum() == cum[-1]
e1 = pipe(512)[1].view(steps=STEPS).estimate(decode_ms_per_sample=1.0, step_ms=0.0)
e0 = pipe(1)[1].view(steps=STEPS).estimate(decode_ms_per_sample=1.0, step_ms=0.0)
print(f"estimate decode: pool 1 MB {e0['decode_ms'].sum():.0f} ms -> 512 MB {e1['decode_ms'].sum():.0f} ms")
assert e1["decode_ms"].sum() < e0["decode_ms"].sum()
# GPU JPEG (nvJPEG) fills the pool from its device buffers: pooled == unpooled there too.
gbig, grows, gcb, _ = run(512, jpeg=fb.Jpeg.GPU)
gsmall, _, gcs, _ = run(1, jpeg=fb.Jpeg.GPU)
assert grows == rows and torch.equal(gbig, gsmall), "GPU JPEG: pixels depend on the pool"
assert gcb["pool_hits"] == cb["pool_hits"] and gcb["gpu_jpeg"] > 0, (gcb, cb)
print(f"GPU JPEG: pool 512 MB {gcb['pool_hits']} hits == pool 1 MB pixels; nvJPEG decoded {gcb['gpu_jpeg']}")
res, rows3, _, _ = run(512, start=40, steps=8)
assert rows3 == rows[40 * 32:48 * 32] and torch.equal(res, big[40:48]), "resume differs"
print("resume at step 40: identical")

"""GPU decoded pool (images, window plans): batches are identical whatever the pool size (hits are
cut from pooled whole decodes, misses decode whole), the pool really hits under reuse, rows match
plan_view, and a resumed run matches. python bench/spec/check_gpu_pool.py URI"""
import sys

import numpy as np
import torch
import forebay as fb

uri = sys.argv[1]
STEPS = 60


def pipe(pool_mb, start=0):
    plan = fb.Plan(fb.Dataset(uri), batch=32, seed=3,
                   weights=fb.Mixture("label", repeat={i: 4 for i in range(0, 1000, 2)}),
                   window=fb.Window(reuse=4, pool_mb=32, block_mb=4, gpu_pool_mb=pool_mb))
    p = fb.Pipeline(plan).image(160).to_torch("cuda:0", threads=6, lookahead=3)
    return (p.iter(start_step=start) if start else p), p


def run(pool_mb, start=0, steps=STEPS):
    it, p = pipe(pool_mb, start)
    imgs, rows = [], []
    for i, (_, b) in enumerate(it):
        imgs.append(b["image"].cpu())
        rows += list(b["row"])
        if i == steps - 1:
            break
    lane = p._state["stats"]["lanes"][0]
    c = dict(lane.counters())
    it.close() if hasattr(it, "close") else None
    return torch.stack(imgs), rows, c, p


big, rows, cb, p = run(512)
small, rows2, cs, _ = run(1)
assert rows == rows2 == p.plan_view(steps=STEPS).samples["row"].tolist(), "rows differ"
assert torch.equal(big, small), f"pixels depend on the pool: {(big != small).float().mean():.4%} differ"
assert cb["pool_hits"] > 0 and cb["staging_full"] == 0 == cs["staging_full"], (cb, cs)
print(f"pool 512 MB: {cb['pool_hits']} hits, {cb['pool_fills']} fills, {cb['pool_misses']} misses; "
      f"pool 1 MB: {cs['pool_hits']} hits, {cs['pool_misses']} misses; {STEPS} batches identical")
res, rows3, _, _ = run(512, start=40, steps=8)
assert rows3 == rows[40 * 32:48 * 32] and torch.equal(res, big[40:48]), "resume differs"
print("resume at step 40: identical")

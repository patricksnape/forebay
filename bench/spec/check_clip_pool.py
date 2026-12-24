"""GPU decoded pool for image clips (300VW JPEG frames, window plans): frames keyed by (epoch,
row), cut from the pool with each clip's own box; clips of one unit served several times by a window (reuse 4)
overlap and reuse frames. Batches are identical whatever the pool size; the pool hits.
python bench/spec/check_clip_pool.py URI  (run from bench/loadbench)"""
import sys

import torch
import forebay as fb
from loadbench.loaders import tracking

uri = sys.argv[1]
W = "/home/psnape/.cache/claude-scratch/datasets/body/w7"
T = 16


def run(pool_mb, n=12):
    p = tracking.jpeg_pipeline(uri, W, batch=4, frames=T, window=fb.StorageWindow(reuse=4, pool_mb=128, block_mb=16))
    p = p.to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8), image=fb.tuning.Image(gpu_pool_mb=pool_mb)))
    it, out = p.steps(), []
    for i, (_, b) in enumerate(it):
        r = b["row"]
        out.append((r.tolist() if torch.is_tensor(r) else list(r), b["image"].clone()))
        if i == n - 1:
            break
    it.close()
    c = {}
    for lane in p._state["stats"]["lanes"]:
        c.update(lane.counters())
    return out, c


big, cb = run(2048)
small, cs = run(1)
for (ra, a), (rb, b) in zip(big, small):
    assert ra == rb, "rows differ"
    assert torch.equal(a, b), f"clip frames depend on the pool: {(a != b).float().mean():.4%} differ"
print(f"clips (T {T}, window reuse 4): pool 2048 MB {cb.get('pool_hits')} hits / {cb.get('pool_fills')} fills / "
      f"{cb.get('pool_misses')} misses; pool 1 MB {cs.get('pool_hits')} hits; 12 batches identical")
assert cb["pool_hits"] > 0
print("ok")

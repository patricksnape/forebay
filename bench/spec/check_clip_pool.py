"""GPU decoded pool for image clips (300VW JPEG frames, window plans): frames keyed by (epoch,
row), cut from the pool with each clip's own box; overlapping clip windows (stride < T) reuse
frames. Batches are identical whatever the pool size; the pool hits.
python bench/spec/check_clip_pool.py URI  (run from bench/loadbench)"""
import sys
from dataclasses import replace

import torch
import forebay as fb
from loadbench.loaders import tracking

uri = sys.argv[1]
W = "/home/psnape/.cache/claude-scratch/datasets/body/w7"
gen = tracking.forebay_jpeg(uri, W, batch=4, frames=16, threads=8)
next(gen)
base = gen.gi_frame.f_locals["pipe"]
gen.close()
T = base._image.clips.frames
im = replace(base._image, clips=replace(base._image.clips, window_stride=4).windowed())  # stride 4 < T


def run(pool_mb, n=12):
    plan = replace(base.plan, window=fb.StorageWindow(reuse=1, pool_mb=128, block_mb=16))
    p = replace(fb.Pipeline(plan), _image=im).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8),
                                                                          image=fb.tuning.Image(gpu_pool_mb=pool_mb)))
    it, out = iter(p), []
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
print(f"clips (T {T}, stride 4): pool 2048 MB {cb.get('pool_hits')} hits / {cb.get('pool_fills')} fills / "
      f"{cb.get('pool_misses')} misses; pool 1 MB {cs.get('pool_hits')} hits; 12 batches identical")
assert cb["pool_hits"] > 0
print("ok")

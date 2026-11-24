"""Image clips (300VW JPEG frames) on window plans: clip rows match plan_view (also resumed), and
throughput / GETs vs classic. python bench/spec/check_clip_window.py URI  (run from bench/loadbench)"""
import sys
import time
from dataclasses import replace

import numpy as np
import forebay as fb
from loadbench.loaders import tracking

uri = sys.argv[1]
W = "/home/psnape/.cache/claude-scratch/datasets/body/w7"
kw = dict(endpoint="http://localhost:9000") if uri.startswith("s3") else {}
gen = tracking.forebay_jpeg(uri, W, batch=4, frames=32, threads=8, **kw)
next(gen)
base = gen.gi_frame.f_locals["pipe"]
gen.close()


def make(start=0, **plan):
    p = replace(fb.Pipeline(replace(base.plan, **plan)), _image=base._image).to_torch("cuda:0", threads=8)
    return (p.iter(start_step=start) if start else p), p


WIN = {"window": fb.Window(reuse=1, pool_mb=256, block_mb=32)}
it, p = make(**WIN)
v = p.plan_view(steps=20)
rows = []
for i, (_, b) in enumerate(it):
    rows += np.asarray(b["row"]).reshape(-1, 32)[:, 0].tolist()
    if i == 19:
        break
assert rows == v.samples["row"].tolist(), "clip rows differ"
it2, _ = make(start=8, **WIN)
rows2 = []
for i, (_, b) in enumerate(it2):
    rows2 += np.asarray(b["row"]).reshape(-1, 32)[:, 0].tolist()
    if i == 3:
        break
assert rows2 == v.samples["row"][32:48].tolist(), "resume differs"
print(f"window: 80 clips match plan_view, resume matches; {v.summary()['gets_per_sample']:.3f} GETs/clip predicted")
for name, plan in (("classic", {}), ("window 32 MB", WIN)):
    it, p = make(**plan)
    for i, _ in enumerate(it):
        if i == 5: t = time.perf_counter()
        if i == 155: break
    print(f"{name}: {150 * 4 / (time.perf_counter() - t):.0f} clips/s; {p.stats()['io'][0].split(', limit')[0]}")

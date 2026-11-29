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
    p = replace(fb.Pipeline(replace(base.plan, **plan)), _image=base._image).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8)))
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
def windowed(stride):
    """The same clips as T-row windows every `stride` rows (fb.Clips(window_stride=))."""
    return replace(base._image, clips=replace(base._image.clips, window_stride=stride).windowed())


T = base._image.clips.frames
# Windows: plan_view = lane, every clip inside its window, no row read twice within a block.
im = windowed(T)
p = replace(fb.Pipeline(replace(base.plan, **WIN)), _image=im).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8)))
v = p.plan_view(steps=150)  # GETs/clip over 150 steps (20 are dominated by the first window)
rows = []
for i, (_, b) in enumerate(p):
    rows.append(np.asarray(b["row"]).reshape(-1, T))
    if i == 19:
        break
rows = np.concatenate(rows)
assert rows[:, 0].tolist() == v.samples["row"][:80].tolist(), "windowed clip rows differ"
assert (np.diff(rows, axis=1) == 1).all(), "window frames not consecutive"
print(f"windows of {T}: {len(im.clips.units)} units (from {len(base._image.clips.units)}); 80 clips match "
      f"plan_view; {v.summary()['gets_per_sample']:.3f} GETs/clip predicted")

for name, plan, img in (("classic", {}, None), ("window 32 MB", WIN, None),
                        (f"window 32 MB, windows {T}", WIN, windowed(T)),
                        (f"window 32 MB, windows {T}, reuse 2", {"window": fb.Window(reuse=2, pool_mb=256, block_mb=32)},
                         windowed(T)),
                        (f"window 32 MB, windows stride {T // 4}", WIN, windowed(max(1, T // 4)))):
    it, p = make(**plan)
    if img is not None:
        p = replace(p, _image=img)
        it = p
    for i, _ in enumerate(it):
        if i == 5: t = time.perf_counter()
        if i == 155: break
    io = p.stats()['io'][0]
    io = io.split("; window reads: ")[-1]  # window plans read through the window scheduler
    print(f"{name}: {150 * 4 / (time.perf_counter() - t):.0f} clips/s; {io.split(', limit')[0]}")

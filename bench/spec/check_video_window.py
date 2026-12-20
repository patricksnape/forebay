"""Video on window plans: rows match Plan.view (also resumed), and throughput / GETs vs classic.
python bench/spec/check_video_window.py URI"""
import sys
import time

import forebay as fb

uri = sys.argv[1]
kw = dict(endpoint="http://localhost:9000") if uri.startswith("s3") else {}


def pipe(start=0, **plan):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri, **kw), global_batch_size=8, units=fb.Clips(frames=16, stride=4), **plan),
                     fb.Video()).transform(fb.Resize((224, 224)))
         .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(lookahead=4))))
    return (p.steps(start_step=start) if start else p), p


W = {"window": fb.StorageWindow(reuse=1, pool_mb=128, block_mb=16)}
it, p = pipe(**W)
v = p.plan.view(steps=20)
rows = []
for i, (_, b) in enumerate(it):
    rows += b["row"].tolist()
    if i == 19:
        break
assert rows == v.samples["row"].tolist(), "rows differ"
it2, _ = pipe(start=8, **W)
rows2 = []
for i, (_, b) in enumerate(it2):
    rows2 += b["row"].tolist()
    if i == 3:
        break
assert rows2 == v.samples["row"][64:96].tolist(), "resume differs"
print(f"window: 160 clips match Plan.view, resume matches; {v.summary()['gets_per_sample'] if 'gets_per_sample' in v.summary() else 'n/a'}")

for name, plan in (("classic", {}), ("window 16 MB", W)):
    it, p = pipe(**plan)
    for i, _ in enumerate(it):
        if i == 5: t = time.perf_counter()
        if i == 65: break
    print(f"{name}: {60 * 8 / (time.perf_counter() - t):.0f} clips/s; {p.stats()['io'][0].split(', limit')[0]}")

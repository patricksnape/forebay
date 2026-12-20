"""Audio on window plans and the spec: delivered rows match Plan.view (also resumed), buckets become
a Homogeneous rule, where / weights apply, and padding. python bench/spec/check_audio_window.py URI"""
import sys
import time

import numpy as np
import forebay as fb

uri = sys.argv[1]
kw = dict(endpoint="http://localhost:9000") if uri.startswith("s3") else {}
B = (4, 8, 11, 13, 14, 15, 16, 18)


def pipe(start=0, buckets=B, **plan):
    p = fb.Pipeline(fb.Plan(fb.Dataset(uri, **kw), global_batch_size=32, batching=fb.Buckets(seconds=buckets), **plan),
                    fb.Audio(rate=16000)).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8)))
    return (p.steps(start_step=start) if start else p), p


def check(name, steps=40, **plan):
    it, p = pipe(**plan)
    v = p.plan.view(steps=steps)
    rows, bks = [], []
    for i, (_, b) in enumerate(it):
        rows += b["row"].tolist(); bks += [b["bucket"]] * len(b["row"])
        if i + 1 == steps:
            break
    assert rows == v.samples["row"].tolist(), f"{name}: rows differ"
    it2, _ = pipe(start=10, **plan)
    rows2 = []
    for i, (_, b) in enumerate(it2):
        rows2 += b["row"].tolist()
        if i == 4:
            break
    assert rows2 == v.samples["row"][10 * 32:15 * 32].tolist(), f"{name}: resume differs"
    s = v.summary()
    homog = np.mean([len(set(v.samples["bucket"][v.samples["step"] == st])) == 1 for st in np.unique(v.samples["step"])])
    print(f"{name}: {len(rows)} rows match, resume matches; padding {100 * s['padded_fraction']:.1f}%; "
          f"single-bucket batches {100 * homog:.0f}%; {s['gets_per_sample']:.3f} GETs/clip")


check("classic buckets")
check("window, buckets -> Homogeneous", window=fb.StorageWindow(reuse=1, block_mb=4))
check("window, where duration > 10", window=fb.StorageWindow(reuse=1, block_mb=4), where="duration > 10")
check("window, Balance(speaker)", window=fb.StorageWindow(reuse=1, block_mb=4), weights=fb.Balance("speaker"))

for name, plan in (("classic", {}), ("window 4 MB", {"window": fb.StorageWindow(reuse=1, block_mb=4)})):
    it, p = pipe(**plan)
    for i, _ in enumerate(it):
        if i == 5: t = time.perf_counter()
        if i == 105: break
    print(f"{name}: {100 * 32 / (time.perf_counter() - t):.0f} clips/s; {p.stats()['io'][0].split(', limit')[0]}")

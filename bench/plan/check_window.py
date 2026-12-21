"""Window plans in the image lane: delivered rows/labels match Plan.view (also resumed), rules hold,
and reuse cuts reads. python bench/plan/check_window.py URI"""
import sys, time

import numpy as np
import torch
import forebay as fb

uri = sys.argv[1]
kw = dict(endpoint="http://localhost:9000") if uri.startswith("s3") else {}
n_rows = fb.Pipeline(fb.Plan(fb.Dataset(uri, **kw), global_batch_size=64), fb.Image(), fb.Fields("label")).transform(fb.RandomResizedCrop(224), fb.HFlip()).plan.view(steps=1).epoch_samples
rng = np.random.default_rng(0)
weights = np.where(rng.random(n_rows) < 0.01, 10.0, 1.0)  # 1% of rows x10


def pipe(start=0, **plan):
    p = fb.Pipeline(fb.Plan(fb.Dataset(uri, **kw), global_batch_size=64, **plan), fb.Image(), fb.Fields("label")).transform(fb.RandomResizedCrop(224), fb.HFlip()).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=10)))
    return p.steps(start_step=start) if start else p, p


def check(name, steps=30, **plan):
    it, p = pipe(**plan)
    view = p.plan.view(steps=steps)
    rows, labels = [], []
    for i, (_, b) in enumerate(it):
        rows += b["row"].tolist(); labels += b["label"].cpu().tolist()
        if i + 1 == steps:
            break
    assert rows == view.samples["row"].tolist(), f"{name}: rows differ"
    assert labels == view.samples["label"].tolist(), f"{name}: labels differ"
    it2, _ = pipe(start=10, **plan)
    rows2 = []
    for i, (_, b) in enumerate(it2):
        rows2 += b["row"].tolist()
        if i == 4:
            break
    assert rows2 == view.samples["row"][10 * 64:15 * 64].tolist(), f"{name}: resume differs"
    wf = view.steps["well_formed"].mean()
    print(f"{name}: {len(rows)} rows match, resume at 10 matches; well-formed {100 * wf:.1f}%; "
          f"{view.summary()['gets_per_sample']:.3f} GETs/sample")


check("window reuse 4", window=fb.StorageWindow(reuse=4))
check("window + distinct(label)", window=fb.StorageWindow(reuse=1), rule=fb.Distinct())
check("window + perbatch:4(label)", window=fb.StorageWindow(reuse=1), rule=fb.PerBatch(k=4))
check("1% x10, reuse 10", window=fb.StorageWindow(reuse=10), weights=tuple(weights))

for reuse in (1, 10):
    it, p = pipe(window=fb.StorageWindow(reuse=reuse), weights=tuple(weights))
    v = p.plan.view(steps=150).summary()
    for i, _ in enumerate(it):
        if i == 5: t = time.perf_counter()
        if i == 155: break
    torch.cuda.synchronize()
    io = p.stats()["io"][0]
    print(f"1% x10, reuse {reuse:2d}: {150 * 64 / (time.perf_counter() - t):.0f} img/s; predicted {v['gets_per_sample']:.3f} "
          f"GETs/sample; lane {io.split(', limit')[0]}")

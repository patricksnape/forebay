"""Tensors on window plans: rows match Plan.view (also resumed), weights with reuse.
python bench/spec/check_tensor_window.py URI"""
import sys
import time

import numpy as np
import forebay as fb

uri = sys.argv[1]
kw = dict(endpoint="http://localhost:9000") if uri.startswith("s3") else {}


def pipe(start=0, **plan):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri, **kw), global_batch_size=8, **plan), fb.Tensor("latent", dtype=fb.DType.BFLOAT16, shape=(16, 21, 60, 104)), fb.Tensor("text", dtype=fb.DType.BFLOAT16, shape=(512, 4096))).to_torch("cuda:0"))
    return (p.steps(start_step=start) if start else p), p


n = pipe()[1].plan.view(steps=1).epoch_samples
w = tuple(np.where(np.arange(n) % 20 == 0, 10.0, 1.0))  # 5% of rows x10
for name, plan in (("window reuse 1", {"window": fb.StorageWindow(reuse=1, pool_mb=512, block_mb=64)}),
                   ("5% x10, reuse 10", {"window": fb.StorageWindow(reuse=10, pool_mb=512, block_mb=64), "weights": w})):
    it, p = pipe(**plan)
    v = p.plan.view(steps=40)
    rows = []
    for i, (_, b) in enumerate(it):
        rows += b["row"].tolist()
        if i == 39:
            break
    assert rows == v.samples["row"].tolist(), f"{name}: rows differ"
    it2, _ = pipe(start=10, **plan)
    rows2 = []
    for i, (_, b) in enumerate(it2):
        rows2 += b["row"].tolist()
        if i == 4:
            break
    assert rows2 == v.samples["row"][80:120].tolist(), f"{name}: resume differs"
    print(f"{name}: 320 rows match, resume matches; {v.summary()['gets_per_sample']:.2f} GETs/item predicted")

for name, plan in (("classic, 5% x10", {"weights": w}), ("window reuse 10, 5% x10", {"window": fb.StorageWindow(reuse=10, pool_mb=512, block_mb=64), "weights": w})):
    it, p = pipe(**plan)
    for i, _ in enumerate(it):
        if i == 3: t = time.perf_counter()
        if i == 63: break
    print(f"{name}: {60 * 8 / (time.perf_counter() - t):.0f} items/s; {p.stats()['io'][0].split(', limit')[0]}")

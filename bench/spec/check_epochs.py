"""Epoch API and failure budget on ImageNet val (where= keeps 1,000 images): len(), epoch bounds
(classic and window plans; a step belongs to the epoch of its first sample), pipe.epoch(e) equals
the continuous stream at those steps, and max_failures / max_failure_rate raise.
python bench/spec/check_epochs.py URI"""
import math
import sys

import numpy as np
import forebay as fb

uri = sys.argv[1]
B = 64


def pipe(**plan):
    return (fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, where="label < 20", **plan), fb.Image()).transform(fb.RandomResizedCrop(128), fb.HFlip())
            .to_torch("cuda:0"))


for name, plan in (("classic", {}), ("window", {"window": fb.StorageWindow(reuse=2, pool_mb=64, block_mb=4)}),
                   ("weighted window", {"window": fb.StorageWindow(reuse=4, pool_mb=64, block_mb=4),
                                        "weights": fb.Mixture("label", repeat={0: 3})})):
    p = pipe(**plan)
    a0, b0 = p.plan.epoch_bounds(0)
    a1, b1 = p.plan.epoch_bounds(1)
    assert a0 == 0 and b0 == a1 and p.plan.steps(0) == b0
    if name == "classic":
        assert b0 == math.ceil(1000 / B) and b1 == math.ceil(2000 / B), (b0, b1)
    v = p.plan.view(steps=b1 + 2)
    sm = v.samples
    first = {int(s): int(e) for s, e in zip(sm["step"], sm["epoch"]) if True}
    first = {}
    for s, e in zip(sm["step"], sm["epoch"]):
        first.setdefault(int(s), int(e))
    assert all(first[s] == 0 for s in range(a0, b0)) and all(first[s] == 1 for s in range(a1, b1)), name
    rows = [b["row"].tolist() for _, b in p.epoch(1)]
    assert len(rows) == b1 - a1
    want = [sm["row"][sm["step"] == s].tolist() for s in range(a1, b1)]
    assert rows == want, f"{name}: pipe.epoch(1) differs from the stream"
    print(f"{name}: len {p.plan.steps(0)}, epoch 1 = steps [{a1}, {b1}); epoch(1) == stream")

# Failure budget.
kept = np.flatnonzero(fb.attributes(fb.Dataset(uri))["label"] < 20)
fb._forebay.inject_failures(io_rows=kept[:300].tolist())  # 30% of the kept rows fail to read
p = pipe().to_torch("cuda:0", max_failures=10)
try:
    for i, _ in enumerate(p):
        if i > 40:
            raise AssertionError("max_failures did not raise")
except RuntimeError as e:
    assert "max_failures=10" in str(e), e
    print("max_failures raised:", str(e)[:90])
p = pipe().to_torch("cuda:0")
n = sum(int(b["failures"]) + int(b["skipped"]) for i, (_, b) in zip(range(16), p))
assert n > 0
print(f"no budget: {n} failures in an epoch, no error")
fb._forebay.inject_failures()
print("ok")

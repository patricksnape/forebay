"""Pipeline.python on ImageNet val: per-sample cv2 decode + random crop (from the sample's rng) +
resize; identical batches for 1 and 8 threads, rows == Plan.view, resume, window plan + weights,
epoch API, extra reads (2x2 mosaic), on_error replace / raise, GPU delivery.
python bench/spec/check_python_stage.py URI"""
import sys
import time

import cv2
import numpy as np
import torch
import forebay as fb

uri = sys.argv[1]
B = 16


def decode(buf, rng, size=64):
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = int(rng.integers(min(h, w) // 2, min(h, w) + 1))
    y, x = int(rng.integers(0, h - s + 1)), int(rng.integers(0, w - s + 1))
    return cv2.resize(img[y:y + s, x:x + s], (size, size), interpolation=cv2.INTER_AREA)


def fn(sample):
    return {"image": decode(sample["image"], np.random.default_rng(sample["draw"] % (1 << 64))), "label": sample["label"]}


def pipe(threads=8, device=None, **plan):
    return (fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, seed=1, where="label < 50", **plan), fb.Fields("label"),
                        fb.Python(fn, columns=["image"], device=device)).tuned(fb.Tuning(python=fb.tuning.Python(threads=threads))))


def take(p, n, start=None):
    out = []
    for i, (s, b) in enumerate(p.steps(start_step=start) if start else p):
        out.append(b)
        if i == n - 1:
            break
    return out


seen = {}


def probe(sample):
    seen["type"] = type(sample["image"]).__name__
    arr = np.frombuffer(sample["image"], np.uint8)
    seen["zero_copy"] = not arr.flags.owndata and memoryview(sample["image"]).readonly
    return fn(sample)


take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, seed=1, where="label < 50"), fb.Fields("label"), fb.Python(probe)), 1)
assert seen == {"type": "Blob", "zero_copy": True}, seen
cb = take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, seed=1, where="label < 50"), fb.Fields("label"), fb.Python(fn, columns=["image"], blobs=fb.Blobs.BYTES)), 4)
a, b = take(pipe(1), 12), take(pipe(8), 12)
assert all(np.array_equal(x["image"], y["image"]) for x, y in zip(cb, a)), "views != bytes"
print("blobs are zero-copy views (Blob, buffer protocol); identical to blobs=fb.Blobs.BYTES")
assert all(np.array_equal(x["image"], y["image"]) for x, y in zip(a, b)), "threads change the output"
v = pipe().plan.view(steps=12)
assert sum((x["row"] for x in a), []) == v.samples["row"].tolist(), "rows != Plan.view"
r = take(pipe(), 4, start=8)
assert all(np.array_equal(x["image"], y["image"]) for x, y in zip(r, a[8:12])), "resume differs"
print(f"1 vs 8 threads identical, rows == Plan.view, resume ok; batch {a[0]['image'].shape} {a[0]['label'][:4]}")

w = pipe(window=fb.StorageWindow(reuse=4, pool_mb=64, block_mb=4), weights=fb.Mixture("label", repeat={0: 4}))
wb = take(w, 8)
assert sum((x["row"] for x in wb), []) == w.plan.view(steps=8).samples["row"].tolist()
p = pipe()
a0, b0 = p.plan.epoch_bounds(0)
print(f"window + weights ok; epoch 0 = {p.plan.steps(0)} steps ({a0}, {b0}); {w.stats()['io'][0].split('; window reads')[0][:60]}")


def mosaic(sample):
    rng = np.random.default_rng(sample["draw"] % (1 << 64))
    extra = sample["read"](rng.integers(0, 50000, 3), ["image"])
    tiles = [decode(sample["image"], rng, 32)] + [decode(e["image"], rng, 32) for e in extra]
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


m1 = take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, seed=1), fb.Python(mosaic)).tuned(fb.Tuning(python=fb.tuning.Python(threads=2))), 3)
m2 = take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, seed=1), fb.Python(mosaic)).tuned(fb.Tuning(python=fb.tuning.Python(threads=8))), 3)
assert m1[0].shape == (B, 64, 64, 3) and all(np.array_equal(x, y) for x, y in zip(m1, m2))
print("mosaic with extra reads: deterministic", m1[0].shape)


def flaky(sample):
    if sample["row"] % 7 == 0:
        raise ValueError("bad sample")
    return fn(sample)


fb_ = take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, seed=1), fb.Fields("label"), fb.Python(flaky, on_error=fb.OnError.REPLACE)), 5)
print("on_error=replace: failures", [x["failures"] for x in fb_])
try:
    take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=B, seed=1), fb.Fields("label"), fb.Python(flaky)), 5)
    raise AssertionError("did not raise")
except ValueError:
    print("on_error=raise: raised")
g = take(pipe(device="cuda:0"), 2)
assert g[0]["image"].is_cuda
p = pipe()
t = time.perf_counter()
n = sum(len(x["row"]) for x in take(p, 100))
print(f"GPU delivery ok; {n / (time.perf_counter() - t):.0f} samples/s with 8 threads (cv2 decode + crop)")
print(p.explain())
print("ok")

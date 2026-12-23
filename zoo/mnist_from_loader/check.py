"""PyTorch's MNIST loader vs forebay after from_loader: the same pixels and labels for every sample.

Both are deterministic (no random augmentation), so every delivered sample is compared exactly with torchvision's
for the same index.
python zoo/mnist_from_loader/check.py MNIST_ROOT OUT  (MNIST_ROOT holds MNIST/raw/; OUT: where to write)
"""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report  # noqa: E402

import forebay_loader  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

root, out = sys.argv[1:3]
r = Report("mnist_from_loader")
t = time.perf_counter()
ix = forebay_loader.convert(reference.dataset(root, transform=None), out)
r.check("from_loader wrote every sample", ix.rows == 60000, rows=ix.rows, seconds=round(time.perf_counter() - t, 1))

ref = reference.dataset(root)
pipe = forebay_loader.pipeline(out, batch=256).to_torch("cuda:0")
worst, labels_ok, n, seen = 0.0, 0, 0, set()
for step, b in pipe.epoch(0):
    x, y = b["image"].cpu(), b["label"].cpu()
    for k, row in enumerate(b["row"].tolist()):
        if b["epoch"][k] != 0:
            continue
        want, label = ref[row]
        worst = max(worst, float((x[k] - want).abs().max()))
        labels_ok += int(y[k]) == label
        seen.add(row)
        n += 1
r.check("pixels equal torchvision's ToTensor + Normalize", worst < 1e-5, max_abs_diff=worst, samples=n)
r.check("labels equal", labels_ok == n, equal=labels_ok, samples=n)
r.check("an epoch reads every sample once", len(seen) == 60000 and n == 60000, samples=n, distinct=len(seen))
r.check("batches are the example's shape and dtype", tuple(x.shape[1:]) == (1, 28, 28) and x.dtype == torch.float32,
        shape=str(tuple(x.shape)), dtype=str(x.dtype))
# The optimized torch loader: an epoch of its batches, found again among torchvision's samples.
want = torch.stack([ref[i][0] for i in range(2000)])
images = reference.dataset(root, transform=None).data
key = {images[i].numpy().tobytes(): i for i in range(2000)}
found, worst, seen = 0, 0.0, 0
for k, (x, y) in enumerate(O.loader(root, 64)):
    seen += len(x)
    raw = (x * 0.3081 + 0.1307).mul(255).round().to(torch.uint8)[:, 0].cpu().numpy()
    for j in range(len(x)):
        i = key.get(raw[j].tobytes())
        if i is not None:
            found += 1
            worst = max(worst, float((x[j].cpu() - want[i]).abs().max()), abs(int(y[j]) - ref[i][1]))
    if k + 1 == 60000 // 64:
        break
r.check("optimized torch: pixels and labels == torchvision's", worst < 1e-5 and found >= 1990, max_abs_diff=worst,
        compared=found, delivered=seen)
r.done()

"""CINIC-10 from its Lance release: the lance-deeplearning-recipes loader vs forebay, row for row.

For the rows forebay delivers, the recipe's own dataset class gives the label and the test transform's
pixels; the training input must equal them up to its horizontal flip, applied to about half the images.
python zoo/cinic10_lance/check.py CINIC_LANCE  (a split of the Lance release, e.g. cinic_test.lance)
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report  # noqa: E402

import forebay  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402

uri = sys.argv[1]
if not os.path.exists(os.path.join(uri, "_forebay")):
    forebay.index.lance(uri, uri, blobs=["image"], columns=["label", "filename"])
r = Report("cinic10_lance")
B, STEPS = 64, 40
ref = reference.CustomImageDataset(reference.CLASSES, uri, transform=reference.transform_test)


def batches(augment: bool) -> list[tuple[list[int], torch.Tensor, torch.Tensor]]:
    out = []
    pipe = forebay_loader.pipeline(uri, batch=B, seed=0, augment=augment).to_torch("cuda:0")
    for step, b in pipe.steps():
        out.append((b["row"].tolist(), b["image"].cpu(), b["label"].cpu()))
        if step + 1 == STEPS:
            break
    return out


plain, train = batches(False), batches(True)
rows = [i for rs, _, _ in plain for i in rs]
r.check("both inputs deliver the same rows", rows == [i for rs, _, _ in train for i in rs], rows=len(rows))

labels_ok, max_diff, flipped, matched = 0, 0.0, 0, 0
for (rs, x, y), (_, xt, _) in zip(plain, train, strict=True):
    for k, row in enumerate(rs):
        img, label = ref[row]
        labels_ok += int(y[k]) == label
        max_diff = max(max_diff, float((x[k] - img).abs().max()))
        same = torch.allclose(xt[k], x[k], atol=1e-5)
        mirrored = torch.allclose(xt[k], x[k].flip(-1), atol=1e-5)
        matched += same or mirrored
        flipped += mirrored and not same
n = len(rows)
r.check("labels equal the recipe's class indices", labels_ok == n, equal=labels_ok, rows=n)
r.check("pixels equal the recipe's test transform", max_diff < 1e-5, max_abs_diff=max_diff)
r.check("training input is the test input or its mirror", matched == n, matched=matched, rows=n)
rate, noise = flipped / n, 3 * np.sqrt(0.25 / n)
r.check("flip rate about 0.5", abs(rate - 0.5) < noise, rate=rate, tolerance=noise)
# The optimized torch loader without its flip, against the recipe's test transform.
import reference_optimized as O  # noqa: E402

pick = np.random.default_rng(0).integers(0, len(ref), 256).tolist()
x, y = O.Batches(uri).__getitems__(pick)
norm = reference.transform_test.transforms[-1]
got = norm(x.permute(0, 3, 1, 2).flip(1).float() / 255)
want = [ref[i] for i in pick]
worst = max(float((g - w).abs().max()) for g, (w, _) in zip(got, want))
r.check("optimized torch: pixels and labels == the recipe's", worst < 1e-5 and y.tolist() == [c for _, c in want],
        max_abs_diff=worst, rows=len(pick))
r.done()

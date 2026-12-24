"""Metric learning (P x K batches): pytorch-metric-learning MPerClassSampler vs forebay
Balance + PerBatch. Compares batch structure (P classes x m rows, distinct rows), class frequency
(equal for every class), per-sample usage and the delivered rows (engine == plan.view()).
python zoo/metric_learning/check.py IMAGE_LANCE (labels: the dataset's `label` column)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report, expected_tv, frequencies, tv  # noqa: E402

import forebay  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

uri = sys.argv[1]
M, B = 4, 64
r = Report("metric_learning")
labels = np.asarray(forebay.attributes(forebay.Dataset(uri))["label"], np.int64)
C = len(np.unique(labels))
ref = reference.batches(labels, M, B, seed=0)
E = len(ref)
pipe = forebay_loader.pipeline(uri, M, B, E, seed=0)
view = pipe.plan.view(steps=E)
rows = view.samples["row"].reshape(E, B)


def structure(batches):
    ok = 0
    dup = 0
    for b in batches:
        lab = labels[np.asarray(b)]
        u, c = np.unique(lab, return_counts=True)
        ok += len(u) == B // M and (c == M).all()
        dup += len(b) - len(set(b))
    return ok / len(batches), dup


ok_ref, dup_ref = structure(ref)
ok_fb, dup_fb = structure(rows)
r.check("reference batches are P x m", ok_ref == 1.0, share=ok_ref)
r.check("forebay batches are P x m", ok_fb >= 0.99, share=ok_fb,
        well_formed=float(pipe.view(steps=E).steps["well_formed"].mean()))
# The reference rotates endlessly (no windows); forebay composes within resident windows and
# completes groups from other resident rows: a residue at window boundaries / the epoch's end.
r.check("repeated rows within batches (< 0.5% of uses)", dup_fb <= dup_ref + 0.005 * E * B,
        forebay=dup_fb, reference=dup_ref)
# Class frequency: both should be uniform over classes.
fr, ff = frequencies(labels[np.concatenate(ref)], C), frequencies(labels[rows.ravel()], C)
noise = expected_tv(E * B, C)
r.check("class frequency ~ uniform (forebay)", tv(ff, np.full(C, 1 / C)) < 3 * noise,
        tv_uniform=tv(ff, np.full(C, 1 / C)), noise=noise)
r.check("class frequency forebay ~ reference", tv(ff, fr) < 4 * noise, tv=tv(ff, fr))
# Per-sample usage within classes: rotation uses every sample of a class about equally.
def usage_cv(rs):
    u = np.bincount(np.asarray(rs).ravel(), minlength=len(labels)).astype(float)
    cv = []
    for c in range(C):
        x = u[labels == c]
        cv.append(x.std() / max(x.mean(), 1e-9))
    return float(np.mean(cv))
r.check("per-sample usage spread (coefficient of variation) comparable", usage_cv(rows) < usage_cv(np.concatenate(ref)) + 0.5,
        forebay=usage_cv(rows), reference=usage_cv(np.concatenate(ref)))
# The lane delivers plan.view()'s rows.
it = pipe.to_torch("cuda:0").steps()
got = []
for i, (_, b) in enumerate(it):
    got.append(b["row"].tolist())
    if i == 4:
        break
it.close()
r.check("engine rows == plan.view() rows", got == rows[:5].tolist())
# The optimized torch loader's transforms against torchvision's PIL ones, with the same draws, on photo-like noise.
import torch  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

pil, ten = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.PILToTensor()]), O.transform()
d = []
for k in range(64):
    g = np.random.default_rng(k)
    small = Image.fromarray(g.integers(0, 256, (12, 16, 3), dtype=np.uint8))
    im = small.resize((int(g.integers(200, 640)), int(g.integers(200, 640))), Image.BICUBIC)
    torch.manual_seed(k)
    want = pil(im)
    torch.manual_seed(k)
    got = ten(v2.functional.pil_to_tensor(im))
    d.append(float((got.float() - want.float()).abs().mean()))
r.check("optimized torch: the same crops and flips as torchvision's PIL transforms (mean abs, uint8)", max(d) < 1,
        mean=float(np.mean(d)), worst=max(d))
r.done()

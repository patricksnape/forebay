"""Patch lane end to end on an ingested MSD task (forebay.ingest.volumes, no preprocess):
Plan.view's patches (class at the centre, pos : neg share), lane batches = numpy crops of the
NIfTI volumes at Plan.view's boxes (padding included), resume, window plans (correctness only; throughput: bench/patch/bench_patches.py).
python bench/patch/check_patches.py URI MSD_TASK_DIR"""
import sys

import nibabel as nib
import numpy as np
import forebay as fb
from forebay.ingest import msd_cases
from forebay.ingest._volumes import _image_dtype

uri, task = sys.argv[1], sys.argv[2]
kw = dict(endpoint="http://localhost:9000") if uri.startswith("s3") else {}
cases = list(msd_cases(task))
SIZE, B, S = (96, 96, 96), 4, 4
_vols = {}


def vol(r):
    """Volume r as ingest stored it (same dtype conversion); a few cached (they are large)."""
    if r not in _vols:
        if len(_vols) >= 6:
            _vols.pop(next(iter(_vols)))
        img, lab = (np.asanyarray(nib.load(p).dataobj) for p in cases[r][:2])
        _vols[r] = (_image_dtype(img), lab.astype(np.uint8))
    return _vols[r]


def crop(a, start, pad):
    out = np.full(SIZE, pad, a.dtype)
    src = tuple(slice(max(s, 0), min(s + p, d)) for s, p, d in zip(start, SIZE, a.shape))
    dst = tuple(slice(x.start - s, x.stop - s) for x, s in zip(src, start))
    out[dst] = a[src]
    return out


def pipe(start=0, **plan):
    boxes = fb.Boxes(size=SIZE, per_row=S, center=fb.Foreground("label", fraction=0.5))
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri, **kw), global_batch_size=B, units=boxes, **plan), fb.Tensor("image", role=fb.Role.IMAGE),
                     fb.Tensor("label", role=fb.Role.MASK, belongs_to="image"))
         .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8, lookahead=4))))
    return (p.steps(start_step=start) if start else p), p


def check(name, steps=8, **plan):
    it, p = pipe(**plan)
    v = p.plan.view(steps=steps)
    sm = v.samples
    # Centres: the class drawn is the label there.
    for i in np.argsort(sm["row"], kind="stable"):
        lab = vol(int(sm["row"][i]))[1]
        c = (sm["center_d"][i], sm["center_h"][i], sm["center_w"][i])
        assert (lab[c] > 0) == (sm["class"][i] > 0), (i, lab[c], sm["class"][i])
    print(f"{name}: centres ok", flush=True)
    n = 0
    for k, (_, b) in enumerate(it):
        img, lab = b["image"].cpu().numpy(), b["label"].cpu().numpy()
        for j in range(B):
            i = k * B + j
            r = int(sm["row"][i])
            st = (int(sm["start_d"][i]), int(sm["start_h"][i]), int(sm["start_w"][i]))
            assert b["row"][j] == r and tuple(b["start"][j].tolist()) == st, "lane != Plan.view"
            vi, vl = vol(r)
            assert np.array_equal(img[j, 0], crop(vi, st, 0)), f"image differs: patch {i} row {r} start {st}"
            assert np.array_equal(lab[j, 0], crop(vl, st, 0)), f"label differs: patch {i}"
            n += 1
        if k == steps - 1:
            break
    it2, _ = pipe(start=steps // 2, **plan)
    _, b = next(iter(it2))
    lo = steps // 2 * B
    assert b["row"].tolist() == sm["row"][lo:lo + B].tolist(), "resume differs"
    print(f"{name}: {n} patches = numpy crops of the NIfTI volumes; fg share {np.mean(sm['class'] > 0):.2f}; "
          f"resume ok; {v.summary().get('gets_per_sample', float('nan')):.2f} GETs/patch predicted")


only = sys.argv[3:]  # e.g. "window": run only these checks
if not only or "classic" in only:
    check("classic")
if not only or "window" in only:
    check("window reuse 4", window=fb.StorageWindow(reuse=S, pool_mb=256, block_mb=64))


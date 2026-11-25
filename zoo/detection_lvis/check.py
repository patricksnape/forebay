"""LVIS detection sampling: detectron2 RepeatFactorTrainingSampler + AspectRatioGroupedDataset vs
forebay RepeatFactor("cats") + Homogeneous("orient"). Compares repeat factors (exact), expected
uses per image (forebay's plan vs r), the share of samples by LVIS frequency class (rare / common /
frequent) and per category, orientation homogeneity, and lane == plan_view.
python zoo/detection_lvis/check.py DATASET (from prepare.py)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report, tv  # noqa: E402

import forebay as fb  # noqa: E402
from forebay.spec import RepeatFactor  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402

uri = sys.argv[1]
B, EPOCHS = 16, 4
meta = json.load(open(os.path.join(uri, "lvis_meta.json")))
cats = meta["cats"]
freq = {int(k): v for k, v in meta["freq"].items()}
pipe = forebay_loader.pipeline(uri, B)
attrs = pipe.attributes()
land = np.asarray([attrs.names["orient"][c] == "landscape" for c in attrs["orient"]]) if hasattr(attrs, "names") \
    else None
r = Report("detection_lvis")
ref, rf = reference.batches(cats, land, B, EPOCHS)
fb_rf = RepeatFactor("cats", thresh=0.001).factors(attrs, np.ones(attrs.rows, bool))
r.check("repeat factors == detectron2's", np.allclose(fb_rf, rf), max_abs=float(np.abs(fb_rf - rf).max()),
        mean=float(rf.mean()))
steps = pipe.epoch_bounds(EPOCHS - 1)[1]  # the first EPOCHS epochs, exactly
v = pipe.plan_view(steps=int(steps))
rows = v.samples["row"]
uses = np.bincount(rows, minlength=len(cats)) / EPOCHS
ref_uses = np.bincount(np.concatenate(ref), minlength=len(cats)) / EPOCHS
corr, corr_ref = float(np.corrcoef(uses, rf)[0, 1]), float(np.corrcoef(ref_uses, rf)[0, 1])
# Both round fractional repeats per epoch, so over a few epochs uses track r with the same noise.
r.check("uses per image track r as detectron2's do", corr >= corr_ref - 0.03 and abs(uses.mean() - rf.mean()) < 0.01,
        corr=corr, corr_reference=corr_ref, mean_uses=float(uses.mean()), mean_r=float(rf.mean()))


def by_freq(rws):
    out = np.zeros(3)
    for i in rws:
        fs = {freq[c] for c in cats[i]}
        out[0 if "r" in fs else 1 if "c" in fs else 2] += 1
    return out / out.sum()


fr, ff = by_freq(np.concatenate(ref)), by_freq(rows)
r.check("share of samples with a rare / common / only-frequent category", tv(ff, fr) < 0.02,
        forebay=str(np.round(ff, 3)), reference=str(np.round(fr, 3)), tv=tv(ff, fr))
C = max(max(c) for c in cats) + 1
def cat_dist(rws):
    h = np.zeros(C)
    for i in rws:
        h[cats[i]] += 1
    return h
cf, cr = cat_dist(rows), cat_dist(np.concatenate(ref))
r.check("category distribution of samples (TV)", tv(cf, cr) < 0.06, tv=tv(cf, cr))
hom = np.mean([len(set(land[b])) == 1 for b in rows.reshape(-1, B)])
r.check("batches of one orientation", hom >= 0.99, share=float(hom), well_formed=float(v.steps["well_formed"].mean()))
it = iter(pipe.to_torch("cuda:0"))
got = []
for i, (_, b) in enumerate(it):
    got.append([int(x) for x in b["row"]])
    if i == 3:
        break
it.close()
r.check("lane rows == plan_view rows", got == rows[: 4 * B].reshape(4, B).tolist())
r.gap("ResizeShortestEdge(short side from (640..800), max_size 1333) + pad to the batch's max size "
      "(size_divisibility 32): forebay outputs one fixed size per lane (letterbox / fit pad only)")
r.gap("instance masks (LVIS polygons -> bitmasks) through the geometric transform")
r.done()

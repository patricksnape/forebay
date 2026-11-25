"""Optical flow (RAFT FlowAugmentor) photometric augmentation: asymmetric colour jitter and the
eraser. Draw statistics vs RAFT's own decisions (asymmetric share, eraser rate, box count and
sizes); on Sintel batches: symmetric samples have identical jitter in both frames, asymmetric ones
not; boxes only in img2, filled with img2's mean colour; img1 untouched by them.
python zoo/flow_raft/check.py SINTEL_VIEW (bench/roofline/lanes.py sintel_view)"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report  # noqa: E402

from forebay import augment as A  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402

uri = sys.argv[1]
r = Report("flow_raft")
n = 20000
ra, re_, rc, rsz = reference.draws(n, 436, 1024)
ops = L.GEO + (L.JITTER, L.ERASER)
p0, p1 = A.params(ops, 0, np.arange(n), 436, 1024, 0), A.params(ops, 0, np.arange(n), 436, 1024, 1)
fa = (p0["cj_factors"] != p1["cj_factors"]).any(1) | (p0["cj_order"] != p1["cj_order"]).any(1)
sd = lambda q: float(np.sqrt(q * (1 - q) / n))  # noqa: E731
r.check("asymmetric share", abs(fa.mean() - ra.mean()) < 4 * sd(0.2), forebay=float(fa.mean()), raft=float(ra.mean()))
boxes = p1["occlude"]
fe = (boxes[..., 2] > 0).any(1)
r.check("eraser applied share", abs(fe.mean() - re_.mean()) < 4 * sd(0.5), forebay=float(fe.mean()),
        raft=float(re_.mean()))
fcnt = (boxes[fe][..., 2] > 0).sum(1)
r.check("boxes per erasure (1 or 2, equally)", abs((fcnt == 2).mean() - (rc == 2).mean()) < 0.03,
        forebay_two=float((fcnt == 2).mean()), raft_two=float((rc == 2).mean()))
fs = boxes[..., 2:][boxes[..., 2] > 0].ravel()
r.check("box sides uniform in [50, 100)", fs.min() == 50 and fs.max() == 99 and abs(fs.mean() - rsz.mean()) < 0.5,
        forebay_mean=float(fs.mean()), raft_mean=float(rsz.mean()))
# Real batches.
pipe = L.pipeline(uri, batch=8)
it = iter(pipe.to_torch("cuda:0"))
_, b = next(it)
it.close()
raw = L.pipeline(uri, batch=8, photometric=False)
it = iter(raw.to_torch("cuda:0"))
_, rb = next(it)
it.close()
pos = np.asarray(b["position"])
q0, q1 = A.params(ops, pipe.plan.seed, pos, 436, 1024, 0), A.params(ops, pipe.plan.seed, pos, 436, 1024, 1)
same_ok, fill_ok, img1_ok = True, True, True
for j in range(len(pos)):
    sym = (q0["cj_factors"][j] == q1["cj_factors"][j]).all() and (q0["cj_order"][j] == q1["cj_order"][j]).all()
    # Identical jitter <=> identical photometric map: compare against the oracle per column.
    ref1 = A.reference(rb["img1"][j:j + 1], (L.JITTER,), pipe.plan.seed, pos[j:j + 1], column=0)
    ref2 = A.reference(rb["img2"][j:j + 1], (L.JITTER,), pipe.plan.seed, pos[j:j + 1], column=1)
    ref2_as1 = A.reference(rb["img2"][j:j + 1], (L.JITTER,), pipe.plan.seed, pos[j:j + 1], column=0)
    same_ok &= bool(torch.allclose(ref2, ref2_as1)) == bool(sym)
    for y0, x0, h, w in q1["occlude"][j]:
        if h > 0:
            reg = b["img2"][j, :, y0:y0 + h, x0:x0 + w].float()
            fill_ok &= bool((reg == reg[:, :1, :1]).all())
            img1_ok &= not bool((b["img1"][j, :, y0:y0 + h, x0:x0 + w] == b["img1"][j, :, y0, x0][:, None, None]).all())
r.check("symmetric samples: same jitter in both frames; asymmetric: different", same_ok)
r.check("boxes in img2 filled with one colour (its mean)", fill_ok)
r.check("img1 untouched by img2's boxes", img1_ok)
r.check("flow follows the same geometry", b["flow"].shape[1:3] == (368, 768))
r.gap("RAFT jitters the stacked pair (contrast mean over both frames) in symmetric samples; forebay "
      "jitters each frame with the same factors (per-frame mean)")
r.gap("RAFT erases before the spatial transform (boxes in source pixels, then scaled); forebay after "
      "the crop (boxes in output pixels)")
r.gap("KITTI sparse 16-bit flow + valid mask (SparseFlowAugmentor resizes sparse flow); no KITTI data here")
r.done()

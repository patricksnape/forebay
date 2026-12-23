"""Medical 3D patches: MONAI RandCropByPosNegLabeld (spleen tutorial) vs forebay patches.
Over 8 MSD Spleen volumes: share of crop centres on foreground (~ pos / (pos + neg)), share of
background centres in air (MONAI excludes HU <= -57; forebay too when ingested with
image_threshold, not without), centre position histograms per axis (TV), and patch voxels ==
the tutorial's scaled raw crop at forebay's planned start.
python zoo/medical_monai/check.py TASK09_SPLEEN DATA_DIR (from prepare.py)"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report, tv  # noqa: E402

from forebay.tools.ingest_volumes import msd_cases  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402

task, data = sys.argv[1:3]
SIZE, HALF = 96, 48
r = Report("medical_monai")
cases = list(msd_cases(task))[:8]
vols = [reference.load(c) for c in cases]
mon = [reference.centres(img, lab, seed=k) for k, (img, lab) in enumerate(vols)]


def stats(centres_per_case):
    fg, air, nbg, hist = 0, 0, 0, [np.zeros(8) for _ in range(3)]
    n = 0
    for (img, lab), cs in zip(vols, centres_per_case):
        for c in cs:
            n += 1
            if lab[tuple(c)] > 0:
                fg += 1
            else:
                nbg += 1
                air += img[tuple(c)] <= -57
            for a in range(3):
                if lab.shape[a] >= SIZE:  # (shorter axes: the crop spans them, centres differ by convention)
                    hist[a][min(7, int(8 * c[a] / lab.shape[a]))] += 1
    return fg / n, air / max(nbg, 1), hist


def forebay_centres(uri, steps=200):
    v = forebay_loader.pipeline(uri).plan.view(steps=steps)
    sm = v.samples
    out = [[] for _ in vols]
    for row, sd, sh, sw in zip(sm["row"], sm["start_d"], sm["start_h"], sm["start_w"]):
        shape = vols[int(row)][1].shape
        # The crop's centre voxel, MONAI's corrected centre: start + size / 2, or (an axis shorter
        # than the patch, which the crop spans: allow_smaller) the axis' middle.
        out[int(row)].append([int(s) + HALF if d >= SIZE else d // 2 for s, d in zip((sd, sh, sw), shape)])
    return out, v


mf, mair, mh = stats(mon)
_v = forebay_loader.pipeline(os.path.join(data, "spleen8-thr")).plan.view(steps=200).samples
drawn_fg = float((_v["class"] > 0).mean())
air_drawn = np.mean([vols[int(rw)][0][d, h, w] <= -57 for rw, d, h, w, c in
                     zip(_v["row"], _v["centre_d"], _v["centre_h"], _v["centre_w"], _v["class"]) if c == 0])
r.check("drawn centres: foreground share = pos / (pos + neg), no background centre in air",
        abs(drawn_fg - 0.5) < 0.04 and air_drawn == 0, foreground=drawn_fg, background_in_air=float(air_drawn))
fc, view = forebay_centres(os.path.join(data, "spleen8-thr"))
ff, fair, fh = stats(fc)
pc, _ = forebay_centres(os.path.join(data, "spleen8-plain"))
pf, pair, _ = stats(pc)
r.check("centres on foreground ~ pos / (pos + neg)", abs(ff - mf) < 0.05, forebay=ff, monai=mf)
sd = float(np.sqrt(mair * (1 - mair) / 600))  # ~600+ background centres each
r.check("background corrected centres in air (image_threshold) as MONAI", abs(fair - mair) < 3 * sd and pair > mair + 5 * sd,
        forebay=fair, monai=mair, forebay_without_threshold=pair, noise_sd=sd)
tvs = [tv(a, b) for a, b in zip(fh, mh)]
r.check("centre position per axis (TV of 8-bin histograms)", max(tvs) < 0.1, d=tvs[0], h=tvs[1], w=tvs[2])
# Patch voxels: the lane's patch == the tutorial's scaled raw crop at forebay's planned start.
it = iter(forebay_loader.pipeline(os.path.join(data, "spleen8-thr")).to_torch("cuda:0"))
_, b = next(it)
it.close()
worst = 0.0
for j in range(len(b["row"])):
    img = vols[int(b["row"][j])][0]
    if min(img.shape) < SIZE:
        continue  # (padded patches: checked by bench/patch/check_patches.py)
    s = [int(x) for x in b["start"][j]]
    ref = reference.scale(img[s[0]:s[0] + SIZE, s[1]:s[1] + SIZE, s[2]:s[2] + SIZE])
    worst = max(worst, float((b["image"][j, 0].cpu().double().numpy() - ref).__abs__().max()))
r.check("patch voxels == scaled raw crop at the planned start", worst < 1e-6, max_abs=worst)
# The optimized torch loader (MONAI's fast recipe) against the tutorial's transforms, with the same random state.
import reference_optimized as O  # noqa: E402

worst, equal = 0.0, True
slow, fast = reference.transforms(), O.transforms()
for k, (a, lab, *_) in enumerate(cases[:4]):
    slow.set_random_state(k), fast.set_random_state(k)
    for x, y in zip(slow({"image": a, "label": lab}), fast({"image": a, "label": lab})):
        worst = max(worst, float((x["image"].as_tensor() - y["image"].cpu()).abs().max()))
        equal &= bool((x["label"].as_tensor() == y["label"].cpu()).all())
r.check("optimized torch: patches == the tutorial transforms' for the same draws", worst < 1e-6 and equal, max_abs=worst)
r.gap("MONAI pipelines usually resample first (Spacingd, Orientationd); forebay patches are cut from "
      "volumes as ingested (resample at ingest with preprocess=)")
r.done()

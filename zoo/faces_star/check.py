"""Face alignment clips (300VW, STAR's augmentation): forebay video units + landmarks +
augment(HFlip with 300W pairs, normal RandomAffine) vs STAR's Flip / GetRandomGeometryMatrix /
Transform (ported). Draw distributions vs STAR's; mechanics: forebay's augmented clip == one cv2
warp of its unaugmented clip by the same matrix (STAR's Transform), landmarks == the mapped points;
semantics: the 300W pairs keep the subject's right eye corner (36) left of the left one (45).
python zoo/faces_star/check.py VIDEO_LANCE META_DIR (bench/loadbench convert_300vw: w7/lance, w7; prepare.py's
annotation sets are written first when absent)"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import prepare  # noqa: E402
import reference as R  # noqa: E402

uri, meta = sys.argv[1:3]
prepare.main(meta)
r = Report("faces_star")
S, N = 256, 20000


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    g = np.concatenate([a, b])
    d = np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b)).max()
    return float(d), float(1.63 * np.sqrt((len(a) + len(b)) / (len(a) * len(b))))


star = R.draws(N, S)
g = forebay.geometric.params(list(L.GEO), np.arange(N), S, S)
lin = np.linalg.inv(g["affine_inv"])[:, :2, :2]
f_rot = np.arctan2(lin[:, 1, 0], lin[:, 0, 0])
f_scale = np.sqrt(np.abs(np.linalg.det(lin)))
r.check("flip rate (0.5)", abs((g["fx"] < 0).mean() - np.mean([d[0] for d in star])) < 0.015,
        forebay=float((g["fx"] < 0).mean()), star=float(np.mean([d[0] for d in star])))
d, c = ks(f_rot, np.asarray([d[1] for d in star]))
r.check("rotation N(0, 18 deg) (KS)", d < c, ks=d, critical=c, forebay_std_deg=float(np.degrees(f_rot.std())))
d, c = ks(f_scale, np.asarray([d[2] for d in star]))
r.check("scale N(1, 0.1) (KS)", d < c, ks=d, critical=c)
# Shift: the affine's translation of the output centre (forebay x size; STAR x (size - 1)).
ctr = np.array([S / 2, S / 2, 1.0])
f_shift = (np.linalg.inv(g["affine_inv"]) @ ctr)[:, 0] - S / 2
d, c = ks(f_shift, np.asarray([d[3][0] for d in star]) * S / (S - 1))
r.check("shift N(0, 0.05 size) (KS)", d < c, ks=d, critical=c)

# Mechanics on real clips.
import cv2  # noqa: E402

aug = L.pipeline(uri, meta, batch=8)
raw = L.pipeline(uri, meta, batch=8, augment=False)
it = aug.to_torch("cuda:0").steps()
_, ab = next(it)
it.close()
it = raw.to_torch("cuda:0").steps()
_, rb = next(it)
it.close()
draws = ab["draw"]
pr = forebay.geometric.params(list(L.GEO), draws, S, S)
pix, lmk_err = [], 0.0
for i in range(len(draws)):
    F = pr["fwd"][i]  # output <- input, continuous coordinates (pixel centres at +0.5)
    T, Ti = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]]), np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1.0]])
    M = (Ti @ F @ T)[:2].astype(np.float64)  # cv2: integer pixel centres
    for t in range(rb["video"].shape[1]):
        src = rb["video"][i, t].permute(1, 2, 0).cpu().numpy()
        ref = cv2.warpAffine(src, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        got = ab["video"][i, t].permute(1, 2, 0).cpu().float().numpy()
        got = got * 255.0 if ab["video"].is_floating_point() else got  # (a geometric-only chain keeps uint8)
        inner = np.zeros((S, S), bool)
        inner[2:-2, 2:-2] = True
        pix.append(np.abs(got - ref.astype(np.float32))[inner].mean())
    p = rb["lmk"][i].cpu().numpy()
    q = p @ M[:, :2].T + M[:, 2]  # (pixel-index landmarks: the same matrix as the pixels)
    if pr["fx"][i] < 0:
        perm = np.arange(68)
        for a, b2 in R.FLIP_300W:
            perm[a], perm[b2] = b2, a
        q = q[:, perm]
    lmk_err = max(lmk_err, float(np.abs(q - ab["lmk"][i].cpu().numpy()).max()))
r.check("augmented clip == one cv2 warp of the raw clip by the same matrix (mean abs uint8)", np.mean(pix) < 1.0,
        mean=float(np.mean(pix)), worst=float(max(pix)))
r.check("landmarks == the mapped (and, flipped, re-paired) points", lmk_err < 1e-3, max_px=lmk_err)


def eye_order(pipe, steps=6):
    it = pipe.to_torch("cuda:0").steps()
    ok = []
    for k, (_, b) in enumerate(it):
        lm = b["lmk"].cpu().numpy()
        ok.append((lm[..., 36, 0] < lm[..., 45, 0]).reshape(-1))
        if k == steps:
            break
    it.close()
    return float(np.concatenate(ok).mean())


no_pairs = L.pipeline(uri, meta, batch=8, augment=False).transform(
    forebay.HFlip(0.5), L.GEO[1], columns=("video",))
r.check("subject's right eye (36) left of left eye (45): with pairs as unaugmented, without pairs not",
        eye_order(aug) > 0.95 and eye_order(no_pairs) < 0.7, raw=eye_order(raw), with_pairs=eye_order(aug),
        without_pairs=eye_order(no_pairs))
# The optimized torch loader against the STAR clip dataset, with the same draws.
import reference_optimized as O  # noqa: E402
from reference_clips import StarClips  # noqa: E402

star_ds, opt_ds, rng, pix, same = StarClips(meta), O.Clips(meta), np.random.default_rng, [], True
for i in range(0, len(star_ds), len(star_ds) // 24):
    np.random.default_rng = lambda i=i: rng(i)
    (a, pa), (b, pb) = star_ds[i], opt_ds[i]
    pix.append(float((b.numpy()[..., ::-1].transpose(0, 3, 1, 2) - 255 * a.numpy()).__abs__().mean()))
    same &= bool(torch.equal(pa, pb))
np.random.default_rng = rng
r.check("optimized torch: clips == the STAR loader's (mean abs, uint8 levels), landmarks equal", max(pix) < 0.5 and same,
        mean=float(np.mean(pix)), worst=max(pix))
r.gap("STAR texture augmentation: occlusion (black box of its own size distribution), box blur, two-sided "
      "gamma, uniform-noise fusion: forebay has RandomErasing / GaussianBlur / RandomGamma, not these exact ops")
r.gap("STAR flips the source before the crop and crops with align_corners scale (S - 1) / size; forebay flips within "
      "the crop and scales S / size (0.4% at 256): landmarks follow forebay's pixels exactly in either convention "
      "(points_index: pixel-index coordinates, as 300VW / WFLW / STAR store them)")
r.done()

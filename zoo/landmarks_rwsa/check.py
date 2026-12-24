"""Face alignment on WFLW (STAR / RwSa's training data path): forebay one-frame image clips (face
box crop) + landmarks + augment (HFlip with the WFLW pairs, normal RandomAffine, RwSa's texture ops
as general ops, BGR normalisation) + heatmaps, against RwSa's own AlignmentDataset.
- the crop: forebay's unaugmented face == RwSa's (GetCropMatrix warp), landmarks equal;
- mechanics: the augmented face == one cv2 warp of the unaugmented one by forebay's matrix,
  landmarks == the mapped (and, flipped, re-paired) points;
- draw distributions vs RwSa's (flip, rotation, scale, shift; occlusion, blur, gamma, noise, gray);
- heatmaps == RwSa's encoder on the same landmarks; contour heatmaps vs RwSa's edge maps (reported).
python zoo/landmarks_rwsa/check.py DATASET META_DIR RWSA_REPO TRAIN_TSV IMAGE_DIR"""
import math
import os
import random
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

uri, meta, repo, tsv, image_dir = sys.argv[1:6]
prepare.faces(uri, meta)  # (the region set `faces`, written once)
r = Report("landmarks_rwsa")
S, N = R.SIZE, 20000
R.env()


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    g = np.concatenate([a, b])
    d = np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b)).max()
    return float(d), float(1.63 * np.sqrt((len(a) + len(b)) / (len(a) * len(b))))


# ---- Draw distributions: RwSa's formulas (data/augmentation.py) with Python's random, as it draws them.
random.seed(0)
np.random.seed(0)
rw = dict(flip=[], rot=[], scale=[], shift=[], occ=[], occ_h=[], occ_w=[], blur=[], gamma=[], noise=[], gray=[])
for _ in range(N):
    rw["flip"].append(random.random() < 0.5)
    rw["shift"].append(np.random.normal(0, 0.05, 2) * (S - 1))
    rw["rot"].append(np.random.normal(0, math.pi / 180 * 18))
    rw["scale"].append(np.random.normal(1, 0.1))
    occ = random.random() < 0.4
    rw["occ"].append(occ)
    if occ:
        rh = 0.2 + 0.6 * random.random()
        rwd = rh - 0.2 + 0.4 * random.random()
        cy, cx = int((S - 1) * random.random()), int((S - 1) * random.random())
        dh, dw = int(S / 2 * rh), int(S / 2 * rwd)
        rw["occ_h"].append(2 * (dh // 2) + 1)  # (rows y0..y1 inclusive, before clipping)
        rw["occ_w"].append(2 * (dw // 2) + 1)
    if random.random() < 0.3:
        k = int(S * 0.05 * random.random())
        rw["blur"].append(k if k > 1 else 0)
    else:
        rw["blur"].append(0)
    if random.random() < 0.2:
        rw["gamma"].append(0.25 + 0.75 * random.random() if random.random() < 0.5 else 1.0 + 3.0 * random.random())
    else:
        rw["gamma"].append(1.0)
    rw["noise"].append(0.5 * random.random() if random.random() < 0.2 else 0.0)
    rw["gray"].append(random.random() < 0.2)

pos = np.arange(N)
g = forebay.geometric.params(list(L.GEO), pos, S, S)
lin = np.linalg.inv(g["affine_inv"])[:, :2, :2]
r.check("flip rate (0.5)", abs((g["fx"] < 0).mean() - np.mean(rw["flip"])) < 0.015, forebay=float((g["fx"] < 0).mean()),
        rwsa=float(np.mean(rw["flip"])))
d, c = ks(np.arctan2(lin[:, 1, 0], lin[:, 0, 0]), np.array(rw["rot"]))
r.check("rotation N(0, 18 deg) (KS)", d < c, ks=d, critical=c)
d, c = ks(np.sqrt(np.abs(np.linalg.det(lin))), np.array(rw["scale"]))
r.check("scale N(1, 0.1) (KS)", d < c, ks=d, critical=c)
a = forebay.augment.params(list(L.GEO + L.TEXTURE), pos, S, S)
bx = a["occlude"][:, 0]
on = bx[:, 2] > 0
r.check("occlusion rate (0.4)", abs(on.mean() - np.mean(rw["occ"])) < 0.015, forebay=float(on.mean()),
        rwsa=float(np.mean(rw["occ"])))
qs = np.linspace(0.02, 0.98, 49)
dh = float(np.abs(np.quantile(bx[on, 2], qs) - np.quantile(rw["occ_h"], qs)).max())
dw = float(np.abs(np.quantile(bx[on, 3], qs) - np.quantile(rw["occ_w"], qs)).max())
r.check("occlusion box height / width quantiles within 2 px (RwSa: odd sides)", dh <= 2 and dw <= 2, height_px=dh,
        width_px=dw)
kf = np.where(a["blur_on"], a["ksize"], 0)
tv = 0.5 * np.abs(np.bincount(kf, minlength=14)[:14] / N - np.bincount(rw["blur"], minlength=14)[:14] / N).sum()
r.check("box blur kernel size distribution (TV < 0.02)", tv < 0.02, tv=float(tv))
d, c = ks(a["gamma"], np.array(rw["gamma"]))
r.check("gamma: 0.2 x (U[0.25, 1] or U[1, 4]) (KS)", d < c, ks=d, critical=c)
d, c = ks(a["noise_alpha"], np.array(rw["noise"]))
r.check("noise fusion alpha: 0.2 x U[0, 0.5] (KS)", d < c, ks=d, critical=c)
r.check("grayscale rate (0.2)", abs(a["gray"].mean() - np.mean(rw["gray"])) < 0.015, forebay=float(a["gray"].mean()))

# ---- The crop and the mechanics on real faces.
import cv2  # noqa: E402

ds = R.dataset(repo, tsv, image_dir, train=False)  # (RwSa without augmentation: the crop only)
raw = L.pipeline(uri, meta, batch=16, augment=False)
geo = L.pipeline(uri, meta, batch=16, texture=False)
it = raw.to_torch("cuda:0").steps()
_, rb = next(it)
it.close()
it = geo.to_torch("cuda:0").steps()
_, gb = next(it)
it.close()
units = rb["unit"]
pix, lmk = [], 0.0
for i, u in enumerate(units):
    s = ds[int(u)]
    ref = s["data"].numpy()  # BGR, [-1, 1]
    got = rb["image"][i].cpu().numpy()
    pix.append(float(np.abs(got - ref).mean() * 127.5))
    rp = ((s["label"][0].numpy() + 1) * S - 1) / 2  # RwSa's _norm_points inverted: output pixels
    lmk = max(lmk, float(np.abs(rp - rb["lmk"][i].cpu().numpy()).max()))
r.check("unaugmented face == RwSa's crop (mean abs, uint8 levels)", np.mean(pix) < 3.0, mean=float(np.mean(pix)),
        worst=float(max(pix)))
r.check("unaugmented landmarks == RwSa's (px)", lmk < 1e-2, max_px=lmk)

T, Ti = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]]), np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1.0]])
pr = forebay.geometric.params(list(L.GEO), gb["draw"], S, S)
perm = np.arange(98)
for p, q in R.FLIP_WFLW:
    perm[p], perm[q] = q, perm[p]
pix, lerr = [], 0.0
inner = np.zeros((S, S), bool)
inner[2:-2, 2:-2] = True
for i in range(len(units)):
    M = (Ti @ pr["fwd"][i] @ T)[:2]  # cv2: integer pixel centres
    src = rb["image"][i].permute(1, 2, 0).cpu().numpy()
    ref = cv2.warpAffine(src, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(-1, -1, -1))
    got = gb["image"][i].permute(1, 2, 0).cpu().numpy()
    pix.append(float(np.abs(got - ref)[inner].mean() * 127.5))
    q = rb["lmk"][i].cpu().numpy() @ M[:, :2].T + M[:, 2]
    if pr["fx"][i] < 0:
        q = q[perm]
    lerr = max(lerr, float(np.abs(q - gb["lmk"][i].cpu().numpy()).max()))
r.check("augmented face == one cv2 warp of the unaugmented face by the same matrix (mean abs, uint8 levels)",
        np.mean(pix) < 1.0, mean=float(np.mean(pix)), worst=float(max(pix)))
r.check("landmarks == the mapped (and, flipped, re-paired) points", lerr < 1e-3, max_px=lerr)

# ---- Labels.
sys.path.insert(0, repo)
from data.encoder_default import get_encoder  # noqa: E402

enc = get_encoder(S, S)
herr = max(float(np.abs(enc.generate_heatmap(gb["lmk"][i].cpu().numpy()).numpy() - gb["heatmap"][i].cpu().numpy()).max())
           for i in range(len(units)))
r.check("heatmaps == RwSa's encoder on the same landmarks", herr < 1e-6, max_abs=herr)
cb = L.pipeline(uri, meta, batch=16, texture=False, contours=True)
it = cb.to_torch("cuda:0").steps()
_, cbb = next(it)
it.close()
ds_e = R.dataset(repo, tsv, image_dir, train=False)
cos = []
for i in range(len(units)):
    pts = cbb["lmk"][i].cpu().numpy()
    em = ds_e._generate_edgemap(pts).numpy().max(0)  # RwSa's 9 edge maps, their union
    cm = cbb["contour"][i].cpu().numpy().max(0)  # forebay's contour heatmaps, their union
    cos.append(float((em * cm).sum() / (np.linalg.norm(em) * np.linalg.norm(cm) + 1e-12)))
# The optimized torch loader against RwSa's dataset, with the same draws (and the same bytes for its noise).
import reference_optimized as O  # noqa: E402

ds = R.dataset(repo, tsv, image_dir, train=True, edge_maps=False)
opt, urandom, px, pts_err, hm_err = O.Faces(ds), os.urandom, [], 0.0, 0.0
for k, i in enumerate(np.linspace(0, len(ds) - 1, 64).astype(int)):
    os.urandom = lambda n, k=k: np.random.default_rng(k).bytes(n)
    random.seed(k), np.random.seed(k)
    s = ds[int(i)]
    random.seed(k), np.random.seed(k)
    img, pts = opt[int(i)]
    px.append(float((img.permute(2, 0, 1) - (s["data"] * 127.5 + 127.5)).abs().mean()))
    pts_err = max(pts_err, float(((2 * pts + 1) / S - 1).clamp(-1, 1).sub(s["label"][0]).abs().max() * S / 2))
    hm_err = max(hm_err, float((O.heatmaps(pts[None].cuda(), S)[0].cpu() - s["label"][1]).abs().max()))
os.urandom = urandom
r.check("optimized torch: faces == RwSa's with every augmentation (mean abs, uint8 levels)", np.mean(px) < 0.5,
        mean=float(np.mean(px)), worst=max(px))
r.check("optimized torch: landmarks (px) and heatmaps == RwSa's", pts_err < 0.02 and hm_err < 0.02, max_px=pts_err,
        heatmap_max_abs=hm_err)
r.gap(f"edge maps are not produced: Heatmaps(contours=, along=) stretch each point along its face part instead "
      f"(straight segments; RwSa fits splines through the points); their union vs RwSa's edge maps' union: cosine "
      f"similarity {np.mean(cos):.3f} (min {min(cos):.3f})")
r.gap("texture op order: RwSa occlusion -> box blur -> gamma -> noise -> grayscale, in uint8 (gamma and noise "
      "truncate); forebay grayscale -> gamma -> box blur -> noise -> occlusion (last, sharp-edged), in float")
r.gap("shift sigma 0.05 x 256 (forebay) vs 0.05 x 255 (RwSa's align_corners)")
r.done()

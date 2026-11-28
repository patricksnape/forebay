"""forebay: WFLW faces for STAR / RwSa training. One-frame image clips: each unit is a face (its
image's row and RwSa's tsv crop box), so only the face box is decoded (libjpeg-turbo region + DCT
scaling) and resized to 256^2. A map stage puts the face's 98 landmarks (pixel-index coordinates)
into the crop; .augment runs RwSa's whole augmentation in the fused kernels: HFlip with the WFLW
pairs, RandomAffine (normal: rotation sigma 18 degrees, scale sigma 0.1, shift sigma 0.05), the
texture ops (grayscale 0.2, two-sided gamma 0.2, box blur 0.3, uniform-noise fusion 0.2, black
occlusion 0.4) and the [-1, 1] BGR normalisation; .heatmaps draws the 98 64^2 heatmap labels on the
GPU (snap: RwSa's encoder exactly). batch["image"] float32 [B, 3, 256, 256], batch["lmk"] [B, 98, 2]
(output pixels), batch["heatmap"] [B, 98, 64, 64]."""
import os

import numpy as np
import torch

import forebay as fb
from reference import CONTOURS, FLIP_WFLW, SIZE

GEO = (fb.HFlip(0.5, pairs=FLIP_WFLW), fb.RandomAffine(degrees=18, scale=0.1, translate=(0.05, 0.05), dist=fb.Dist.NORMAL))
TEXTURE = (fb.RandomGrayscale(0.2), fb.RandomGamma(((0.25, 1.0), (1.0, 4.0)), p=0.2), fb.BoxBlur((0.0, 0.05 * SIZE), p=0.3),
           fb.RandomNoise((0.0, 0.5), p=0.2), fb.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), bgr=True),
           fb.Occlude(0.4, (1, 1), (0.1, 0.4), relative=True, aspect_jitter=0.1, centred=True, fill=0))
NORM = fb.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), bgr=True)
HEATMAPS = fb.Heatmaps(sigma=1.5, stride=4, snap=True, coords=fb.Coords.INDEX)
#: Heatmaps stretched along the face's contours: an edge-map-like ridge from the landmarks alone
#: (sigma 0.75, along 0.5: the closest to RwSa's edge maps in a sweep, cosine 0.80).
CONTOUR_HEATMAPS = fb.Heatmaps(sigma=0.75, stride=4, along=0.5, contours=CONTOURS, coords=fb.Coords.INDEX, out="contour")


def units(meta):
    u = np.load(os.path.join(meta, "units.npz"))
    return u, [(int(r), 1, tuple(map(float, b))) for r, b in zip(u["row"], u["box"])]


class Landmarks:
    """Map stage: batch["lmk"] float32 [B, 98, 2], each face's landmarks in its crop's pixels; the
    one-frame clips squeezed to images [B, 3, S, S] (views)."""

    def __init__(self, lmk, size):
        self.lmk, self.size = lmk, size

    def __call__(self, b):
        out = dict(b)
        unit = np.asarray(b["unit"])
        crop = np.asarray(b["crop"])[:, 0]
        pts = fb.geometric.crop_points(self.lmk[unit], crop, self.size, coords=fb.Coords.INDEX)
        out["image"] = b["image"][:, 0]
        out["crop"] = crop
        out["lmk"] = torch.as_tensor(pts.astype(np.float32), device=b["image"].device)
        return out


def pipeline(uri, meta, batch=32, size=SIZE, seed=0, augment=True, texture=True, labels=True, contours=False):
    """augment=False: the crop only (RwSa's GetCropMatrix), normalised."""
    u, table = units(meta)
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=batch, seed=seed))
         .image(size=size, clips={"frames": 1, "units": table, "jitter": (0.0, 0.0)})
         .map(Landmarks(u["lmk"], size)))
    ops = (GEO if augment else ()) + (TEXTURE if augment and texture else (NORM,))
    p = p.augment(*ops, columns=("image",), targets={"lmk": fb.Role.POINTS_INDEX})
    if labels:
        p = p.heatmaps(HEATMAPS)
    if contours:
        p = p.heatmaps(CONTOUR_HEATMAPS)
    return p

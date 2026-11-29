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

import forebay
from reference import CONTOURS, FLIP_WFLW, SIZE

GEO = (forebay.HFlip(0.5, pairs=FLIP_WFLW), forebay.RandomAffine(degrees=18, scale=0.1, translate=(0.05, 0.05), dist=forebay.Dist.NORMAL))
TEXTURE = (forebay.RandomGrayscale(0.2), forebay.RandomGamma(((0.25, 1.0), (1.0, 4.0)), p=0.2), forebay.BoxBlur((0.0, 0.05 * SIZE), p=0.3),
           forebay.RandomNoise((0.0, 0.5), p=0.2), forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), bgr=True),
           forebay.Occlude(0.4, (1, 1), (0.1, 0.4), relative=True, aspect_jitter=0.1, centred=True, fill=0))
NORM = forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), bgr=True)
HEATMAPS = forebay.Heatmaps(sigma=1.5, stride=4, snap=True, coords=forebay.Coords.INDEX)
#: Heatmaps stretched along the face's contours: an edge-map-like ridge from the landmarks alone
#: (sigma 0.75, along 0.5: the closest to RwSa's edge maps in a sweep, cosine 0.80).
CONTOUR_HEATMAPS = forebay.Heatmaps(sigma=0.75, stride=4, along=0.5, contours=CONTOURS, coords=forebay.Coords.INDEX, out="contour")


def units(meta):
    u = np.load(os.path.join(meta, "units.npz"))
    return u, forebay.ClipUnits(first=u["row"], rows=np.ones(len(u["row"]), np.int64), box=u["box"])


class Landmarks:
    """Map stage: batch["lmk"] float32 [B, 98, 2], each face's landmarks in its crop's pixels; the
    one-frame clips squeezed to images [B, 3, S, S] (views)."""

    def __init__(self, lmk, size):
        self.lmk, self.size = lmk, size

    def __call__(self, b):
        out = dict(b)
        unit = np.asarray(b["unit"])
        crop = np.asarray(b["crop"])[:, 0]
        pts = forebay.geometric.crop_points(self.lmk[unit], crop, self.size, coords=forebay.Coords.INDEX)
        out["image"] = b["image"][:, 0]
        out["crop"] = crop
        out["lmk"] = torch.as_tensor(pts.astype(np.float32), device=b["image"].device)
        return out


def pipeline(uri, meta, batch=32, size=SIZE, seed=0, augment=True, texture=True, labels=True, contours=False):
    """augment=False: the crop only (RwSa's GetCropMatrix), normalised."""
    u, table = units(meta)
    p = (forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed))
         .image(size=size, clips=forebay.Clips(1, table))
         .map(Landmarks(u["lmk"], size)))
    ops = (GEO if augment else ()) + (TEXTURE if augment and texture else (NORM,))
    p = p.augment(*ops, columns=("image",), targets={"lmk": forebay.Role.POINTS_INDEX})
    if labels:
        p = p.heatmaps(HEATMAPS)
    if contours:
        p = p.heatmaps(CONTOUR_HEATMAPS)
    return p

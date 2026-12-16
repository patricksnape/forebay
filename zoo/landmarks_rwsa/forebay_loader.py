"""WFLW faces for STAR / RwSa training, loaded with forebay.

Each unit is one face: its image's row and RwSa's crop box from the tsv. The
image lane reads each face as a one-frame clip, so only the face box is decoded
(a libjpeg-turbo region decode with DCT scaling). A map stage moves the
landmarks into the crop, `.transform` runs RwSa's whole augmentation in the
fused kernels, and `.heatmaps` draws the heatmap labels on the GPU.

The batch holds:

- `batch["image"]`: float32 [B, 3, 256, 256], BGR in [-1, 1].
- `batch["lmk"]`: [B, 98, 2], the landmarks in output pixels.
- `batch["heatmap"]`: [B, 98, 64, 64], one heatmap per landmark.
"""

import os

import numpy as np
import torch
from numpy.typing import NDArray

import forebay

from reference import CONTOURS, FLIP_WFLW, SIZE

# RwSa's geometric augmentation: a flip that swaps WFLW's left and right
# landmarks, and an affine warp with normally distributed rotation, scale and
# shift.
GEO = (
    forebay.HFlip(0.5, pairs=FLIP_WFLW),
    forebay.RandomAffine(
        degrees=18, scale=0.1, translate=(0.05, 0.05), dist=forebay.Dist.NORMAL
    ),
)
# RwSa's texture augmentation, with its [-1, 1] BGR normalisation before the
# occlusion.
TEXTURE = (
    forebay.RandomGrayscale(0.2),
    forebay.RandomGamma(((0.25, 1.0), (1.0, 4.0)), p=0.2),
    forebay.BoxBlur((0.0, 0.05 * SIZE), p=0.3),
    forebay.RandomNoise((0.0, 0.5), p=0.2),
    forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), bgr=True),
    forebay.Occlude(
        0.4,
        (1, 1),
        (0.1, 0.4),
        relative=True,
        aspect_jitter=0.1,
        centred=True,
        fill=0,
    ),
)
NORM = forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5), bgr=True)
# `snap` places each Gaussian as RwSa's encoder does, so the labels match it
# exactly.
HEATMAPS = forebay.Heatmaps(
    sigma=1.5, stride=4, snap=True, coords=forebay.Coords.INDEX
)
# : Heatmaps stretched along the face's contours, which give an edge-map-like
# ridge from the : landmarks alone. In a sweep, sigma 0.75 with along 0.5 came
# closest to RwSa's edge maps : (cosine 0.80).
CONTOUR_HEATMAPS = forebay.Heatmaps(
    sigma=0.75,
    stride=4,
    along=0.5,
    contours=CONTOURS,
    coords=forebay.Coords.INDEX,
    out="contour",
)


def units(meta: str) -> tuple[np.lib.npyio.NpzFile, forebay.ClipUnits]:
    """Load the face units that prepare.py wrote, and make them one-frame clip
    units."""
    u = np.load(os.path.join(meta, "units.npz"))
    return u, forebay.ClipUnits(
        first=u["row"], rows=np.ones(len(u["row"]), np.int64), box=u["box"]
    )


class Landmarks:
    """Map stage that moves each face's landmarks into its crop's pixels.

    It adds `batch["lmk"]` (float32 [B, 98, 2]) and squeezes the one-frame clips
    to images [B, 3, S, S]. The squeeze makes views, not copies.
    """

    def __init__(self, lmk: NDArray[np.floating], size: int) -> None:
        self.lmk, self.size = lmk, size

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        out = dict(b)
        unit = b["unit"]
        crop = np.asarray(b["crop"])[:, 0]
        # WFLW stores pixel-index landmarks, so they are placed with
        # Coords.INDEX.
        pts = forebay.geometric.crop_points(
            self.lmk[unit], crop, self.size, coords=forebay.Coords.INDEX
        )
        out["image"] = b["image"][:, 0]
        out["crop"] = crop
        out["lmk"] = torch.as_tensor(
            pts.astype(np.float32), device=b["image"].device
        )
        return out


def pipeline(
    uri: str,
    meta: str,
    batch: int = 32,
    size: int = SIZE,
    seed: int = 0,
    augment: bool = True,
    texture: bool = True,
    labels: bool = True,
    contours: bool = False,
) -> forebay.Pipeline:
    """Build the WFLW training pipeline.

    With `augment=False` the pipeline only crops the face (RwSa's GetCropMatrix)
    and normalises it. `labels` adds the landmark heatmaps and `contours` adds
    the contour heatmaps.
    """
    u, table = units(meta)
    p = (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(uri), global_batch_size=batch, seed=seed
            )
        )
        .image(clips=forebay.Clips(1, table))
        .transform(forebay.Resize((size, size)))
        .map(Landmarks(u["lmk"], size))
    )
    ops = (GEO if augment else ()) + (
        TEXTURE if augment and texture else (NORM,)
    )
    p = p.transform(
        *ops, columns=("image",), targets={"lmk": forebay.Role.POINTS_INDEX}
    )
    if labels:
        p = p.heatmaps(HEATMAPS)
    if contours:
        p = p.heatmaps(CONTOUR_HEATMAPS)
    return p

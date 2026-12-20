"""Class-balanced grouping and sampling (mmdet3d CBGS) on Argoverse 2, loaded
with forebay.

The data is indexed as it is: one row per lidar sweep, with the 7 ring cameras'
frames. Sampling weights balance the sweeps over their categories as CBGS does,
and an epoch has CBGS's length. The batch holds:

- one image per camera, uncropped at 1/4 resolution;
- `batch["timestamp_ns"]`: int64 [B, 6], the lidar times of the previous 5
  sweeps within the same log and the sweep's own, with
  `batch["timestamp_ns_is_pad"]` marking the ones before the log's start.
"""

from collections.abc import Sequence

import numpy as np
from prepare import CAMS

import forebay


def pipeline(
    uri: str,
    cats: Sequence[Sequence[int]],
    num_classes: int,
    batch: int = 4,
    seed: int = 0,
    cameras: Sequence[str] = CAMS,
    size: tuple[int, int] = (256, 512),
) -> forebay.Pipeline:
    # CBGS's epoch is C x int(D / C) for C categories, where D counts each sweep
    # once per category it holds.
    n_c = np.zeros(num_classes)
    for cs in cats:
        for c in set(cs):
            n_c[c] += 1
    epoch = int(n_c.sum() / num_classes) * num_classes
    p = forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(uri),
            global_batch_size=batch,
            seed=seed,
            # Summed shares give each sweep the sum of its categories' shares,
            # which is CBGS.
            weights=forebay.Balance("cats", multi=forebay.Multi.SUM),
            epoch_size=float(epoch),
        ),
        *[forebay.Image(c) for c in cameras],
        forebay.Fields(
            "timestamp_ns", rows=forebay.RowOffsets(range(-5, 1), group="log")
        ),
    )
    for c in cameras:
        p = p.transform(forebay.Resize(size), columns=[c])
    return p

"""forebay on AV2 as-is (index_table rows of lidar sweeps + 7 ring cameras): Balance over the
sweep's categories with multi=forebay.Multi.SUM (CBGS), epoch C x int(D / C); the 7 cameras as 7 image lanes
(crop=forebay.Crop.NONE at 1/4 resolution); the previous 5 sweeps' rows within the log by .offsets."""
import numpy as np

import forebay
from prepare import CAMS


def pipeline(uri, cats, num_classes, batch=4, seed=0, cameras=CAMS, size=(256, 512)):
    n_c = np.zeros(num_classes)
    for cs in cats:
        for c in set(cs):
            n_c[c] += 1
    epoch = int(n_c.sum() / num_classes) * num_classes
    p = forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed, weights=forebay.Balance("cats", multi=forebay.Multi.SUM),
                            epoch_size=float(epoch)))
    for c in cameras:
        p = p.image(column=c, size=size, crop=forebay.Crop.NONE)
    logs = p.attributes()["log"]
    return p.offsets(np.arange(len(cats)), range(-5, 1), groups=logs, key="row", out="sweeps")

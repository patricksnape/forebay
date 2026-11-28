import numpy as np
import torch

import forebay as fb

annot = np.load("data/shapes/annot.npz")


class Points:
    def __call__(self, b):
        rows = np.asarray(b["row"])
        return {**b, "points": torch.from_numpy(annot["points"][rows]).to(b["image"].device)}   # float [B, 3, 2]


plan = fb.Plan(fb.Dataset("data/shapes/ds"), batch=8, seed=0, shuffle=fb.Shuffle.NONE)
pipe = (fb.Pipeline(plan).image(size=128, crop=fb.Crop.NONE, flip=False).map(Points())
        .augment(fb.HFlip(0.5, pairs=((0, 1),)), fb.RandomAffine(degrees=20), targets={"points": fb.Role.POINTS})
        .heatmaps(fb.Heatmaps(column="points", sigma=2.0, stride=4, coords=fb.Coords.CONTINUOUS))
        .to_torch("cuda:0"))
_, b = next(iter(pipe))
hm, pts = b["heatmap"], b["points"]
print("heatmap", hm.dtype, tuple(hm.shape), " points", tuple(pts.shape))
peak = hm.flatten(2).argmax(2)                                # per sample and point: where the heatmap peaks
py, px = (peak // hm.shape[-1]).float() * 4 + 2, (peak % hm.shape[-1]).float() * 4 + 2
print("peak - point, max over the batch (input pixels):", round((torch.stack([px, py], -1) - pts).abs().max().item(), 2))

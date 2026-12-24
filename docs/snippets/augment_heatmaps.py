import numpy as np
import torch

import forebay

annot = np.load("data/shapes/annot.npz")


class Points:
    """Map stage: attach each sample's three points as a GPU column."""

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        rows = b["row"]
        return {
            **b,
            "points": torch.from_numpy(annot["points"][rows]).to(
                b["image"].device
            ),
        }  # float [B, 3, 2]


plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"),
    global_batch_size=8,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize((128, 128)))
    # Continuous coordinates (pixel centres at +0.5), following the image.
    .map(
        Points(),
        targets={
            "points": forebay.Target(forebay.Role.POINTS, belongs_to="image")
        },
    )
    .transform(
        forebay.HFlip(0.5, pairs=((0, 1),)), forebay.RandomAffine(degrees=20)
    )
    # The stage draws the image's points, in the coordinates their role says.
    .heatmaps(forebay.Heatmaps(sigma=2.0, stride=4))
    .to_torch("cuda:0")
)
_, b = next(pipe.steps())
hm, pts = b["heatmap"], b["points"]
print("heatmap", hm.dtype, tuple(hm.shape), " points", tuple(pts.shape))
peak = hm.flatten(2).argmax(2)  # per sample and point: where the heatmap peaks
py, px = (
    (peak // hm.shape[-1]).float() * 4 + 2,
    (peak % hm.shape[-1]).float() * 4 + 2,
)
print(
    "peak - point, max over the batch (input pixels):",
    round((torch.stack([px, py], -1) - pts).abs().max().item(), 2),
)

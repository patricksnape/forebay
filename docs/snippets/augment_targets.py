import numpy as np
import torch

import forebay

# The toy annotations of data/shapes: per image a mask, a box and three corner
# points.
annot = np.load("data/shapes/annot.npz")


class Annotations:
    """Map stage: attach each sample's annotations (by dataset row) as GPU
    columns."""

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        rows, dev = b["row"], b["image"].device
        return {
            **b,
            # uint8 [B, H, W]
            "mask": torch.from_numpy(annot["masks"][rows]).to(dev),
            # float [B, 1, 4], xyxy
            "boxes": torch.from_numpy(annot["boxes"][rows])[:, None].to(dev),
            # float [B, 3, 2], xy
            "points": torch.from_numpy(annot["points"][rows]).to(dev),
        }


plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"),
    global_batch_size=8,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
# What each key the map adds is: it follows the image's geometry by its role.
targets = {
    "mask": forebay.Target(forebay.Role.MASK, belongs_to="image"),
    "boxes": forebay.Target(forebay.Role.BOXES, belongs_to="image"),
    "points": forebay.Target(forebay.Role.POINTS, belongs_to="image"),
}
base = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize((128, 128)))
    .map(Annotations(), targets=targets)
)
ops = (
    forebay.RandomScale((1.0, 1.25), stretch=1.1),
    forebay.HFlip(0.5),
    forebay.RandomCrop(96),
)

# Geometric ops only: every target follows by its role, and the image stays
# uint8.
geo = base.transform(*ops).to_torch("cuda:0")
# With photometric ops they run in one fused pass (computed in float32, cast
# back to uint8 since there is no Normalize or explicit dtype=).
aug = base.transform(*ops, forebay.ColorJitter(0.4, 0.4, 0.4, 0.05)).to_torch(
    "cuda:0"
)

(_, g), (_, a) = next(geo.steps()), next(aug.steps())
print(
    "geometric:",
    g["image"].dtype,
    tuple(g["image"].shape),
    "| augment:",
    a["image"].dtype,
    tuple(a["image"].shape),
)
print(
    "mask",
    g["mask"].dtype,
    tuple(g["mask"].shape),
    "boxes",
    tuple(g["boxes"].shape),
    "points",
    tuple(g["points"].shape),
)
same_mask = torch.equal(g["mask"], a["mask"])
assert same_mask
same_points = torch.equal(g["points"], a["points"])
assert same_points
print("same draws:", same_mask, same_points)

# The mask and the box moved together (the box is mapped, not clipped to the
# crop):
for i in range(3):
    ys, xs = torch.where(g["mask"][i] > 0)
    print(
        i,
        "box",
        [round(v, 1) for v in g["boxes"][i, 0].tolist()],
        "mask extent",
        [
            xs.min().item(),
            ys.min().item(),
            xs.max().item() + 1,
            ys.max().item() + 1,
        ],
    )

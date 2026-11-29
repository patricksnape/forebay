import numpy as np
import torch

import forebay

# The toy annotations of data/shapes: per image a mask, a box and three corner points.
annot = np.load("data/shapes/annot.npz")


class Annotations:
    """Map stage: attach each sample's annotations (by dataset row) as GPU columns."""

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        rows, dev = np.asarray(b["row"]), b["image"].device
        return {
            **b,
            "mask": torch.from_numpy(annot["masks"][rows]).to(dev),  # uint8 [B, H, W]
            # float [B, 1, 4], xyxy
            "boxes": torch.from_numpy(annot["boxes"][rows])[:, None].to(dev),
            "points": torch.from_numpy(annot["points"][rows]).to(dev),  # float [B, 3, 2], xy
        }


plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"), batch=8, seed=0, shuffle=forebay.Shuffle.NONE
)
base = forebay.Pipeline(plan).image(size=128, crop=forebay.Crop.NONE).map(Annotations())

targets = {"mask": forebay.Role.MASK, "boxes": forebay.Role.BOXES, "points": forebay.Role.POINTS}
ops = (forebay.RandomScaleCrop((96, 96), scale=(0.0, 0.3)), forebay.HFlip(0.5))

# `.geometric` runs the geometric ops only. Every target follows by its role. The image stays uint8.
geo = base.geometric(*ops, targets={"image": forebay.Role.IMAGE, **targets}).to_torch("cuda:0")
# `.augment` fuses them with photometric ops. The image comes out float32 in [0, 1].
aug = base.augment(*ops, forebay.ColorJitter(0.4, 0.4, 0.4, 0.05), targets=targets).to_torch(
    "cuda:0"
)

(_, g), (_, a) = next(iter(geo)), next(iter(aug))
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
print("same draws:", torch.equal(g["mask"], a["mask"]), torch.equal(g["points"], a["points"]))

# The mask and the box moved together (the box is mapped, not clipped to the crop):
for i in range(3):
    ys, xs = torch.where(g["mask"][i] > 0)
    print(
        i,
        "box",
        [round(v, 1) for v in g["boxes"][i, 0].tolist()],
        "mask extent",
        [xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1],
    )

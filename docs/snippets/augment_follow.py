import torch

import forebay

plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"), global_batch_size=8, seed=0
)
pipe = (
    forebay.Pipeline(
        plan,
        forebay.Image(),
        # the masks, PNGs of labels 0 and 1
        forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
        # three corners of each rectangle
        forebay.Tensor(
            "points",
            dtype=forebay.DType.FLOAT32,
            shape=(3, 2),
            role=forebay.Role.POINTS,
            belongs_to="image",
        ),
    )
    .transform(
        forebay.RandomResizedCrop(96, scale=(0.3, 1.0)),
        forebay.HFlip(),
    )
    .to_torch("cuda:0")
)
_, b = next(iter(pipe))
mask = b["mask"][:, 0]  # (decoded as 3 equal channels)
print(
    "image",
    tuple(b["image"].shape),
    "mask",
    tuple(mask.shape),
    "labels",
    mask.unique().tolist(),
)
# Each sample's crop and flip moved the mask and the points with the image:
for i in range(4):
    ys, xs = torch.where(mask[i] > 0)
    extent = [
        xs.min().item(),
        ys.min().item(),
        xs.max().item() + 1,
        ys.max().item() + 1,
    ]
    # the rectangle's top-left corner (top-right when flipped)
    x, y = b["points"][i, 0].tolist()
    flip = "flip" if b["flip"][i] else "    "
    print(i, flip, f"corner ({x:5.1f}, {y:5.1f})", "mask extent", extent)

from typing import Any

import forebay

# 128 x 128 sources
ds = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)
plan = forebay.Plan(
    ds, global_batch_size=2, seed=0, shuffle=forebay.Shuffle.NONE
)


def first(*ops: Any, **kw: Any) -> forebay.Batch:
    """The first batch of 4-frame clips, with the video options `kw` and the
    transforms `ops`."""
    _, b = next(
        iter(
            forebay.Pipeline(plan)
            .video(frames=4, **kw)
            .transform(*ops)
            .to_torch("cuda:0")
        )
    )
    return b


b = first(forebay.Resize((64, 64)))
print("whole frame ", b["video"].shape, b["crop"][0].tolist())
b = first(forebay.Resize((64, 64)), crop=[(16, 16, 80, 80)] * 8)
print("box         ", b["crop"][0].tolist())
b = first(
    forebay.Resize((64, 64)),
    crop=[(16, 16, 80, 80)] * 8,
    crop_jitter=(0.25, 0.25),
)
print(
    "box, jitter ",
    [round(v, 1) for v in b["crop"][0].tolist()],
    [round(v, 1) for v in b["crop"][1].tolist()],
)
b = first(forebay.Resize((64, 96)))
print(
    "squash      ", b["video"].shape, "frame kept whole, stretched to 96 wide"
)
b = first(forebay.Resize((64, 96), fit=forebay.Fit.CONTAIN, fill=(255, 0, 0)))
print(
    "contain     ",
    b["crop"][0].tolist(),
    "red padding pixel",
    b["video"][0, 0, :, 32, 0].tolist(),
    "picture pixel",
    b["video"][0, 0, :, 32, 48].tolist(),
)

# One box per unit, such as a face track, an object or a region of interest.
table = forebay.UnitTable(
    video=(0, 1),
    start=(0.0, 0.0),
    end=(2.0, 2.0),
    box=((0, 0, 64, 64), (64, 64, 128, 128)),
)
plan = forebay.Plan(
    ds, global_batch_size=2, shuffle=forebay.Shuffle.NONE, units=table
)
b = first(forebay.Resize((64, 64)), crop=forebay.VideoCrop.UNITS)
print("unit boxes  ", b["crop"].tolist())

from typing import Any

import forebay

ds = forebay.Dataset("data/vds")  # 8 videos: 6 of 4 s and 2 of 6 s


def first(plan: forebay.Plan, **kw: Any) -> forebay.Batch:
    """The first batch of 8-frame clips under `plan`, with the video options
    `kw`."""
    pipe = (
        forebay.Pipeline(plan)
        .video(frames=8, **kw)
        .transform(forebay.Resize((32, 32)))
    )
    _, b = next(iter(pipe.to_torch("cuda:0")))
    return b


# By default each video is one unit, and its clip starts anywhere in it.
b = first(forebay.Plan(ds, global_batch_size=4, seed=0))
print(
    "videos   units",
    b["unit"].tolist(),
    "rows",
    b["row"].tolist(),
    "starts",
    b["start"].round(2).tolist(),
)

# Segments makes a unit every 2 s, so long videos weigh more. Each clip starts
# inside its unit.
plan = forebay.Plan(
    ds,
    global_batch_size=4,
    shuffle=forebay.Shuffle.NONE,
    units=forebay.Segments(2.0),
)
b = first(plan)
print(
    "segments units",
    b["unit"].tolist(),
    "rows",
    b["row"].tolist(),
    "starts",
    b["start"].round(2).tolist(),
)

# A UnitTable gives your own units as a video row, a start and an end, in
# seconds.
table = forebay.UnitTable(
    video=(3, 3, 5), start=(0.0, 2.0, 1.0), end=(1.0, 4.0, 1.5)
)
b = first(
    forebay.Plan(
        ds, global_batch_size=3, shuffle=forebay.Shuffle.NONE, units=table
    )
)
print(
    "table    units",
    b["unit"].tolist(),
    "rows",
    b["row"].tolist(),
    "starts",
    b["start"].round(2).tolist(),
)

# Multi-view evaluation: 2 clips times 3 crops per video, in video order, with
# one video per batch.
wide = forebay.Dataset("data/mixed_ds")
mv = forebay.UnitTable.multiview(
    wide, clips=2, crops=3, frames=8, stride=2, short=64
)
plan = forebay.Plan(
    wide, global_batch_size=6, shuffle=forebay.Shuffle.NONE, units=mv
)
pipe = (
    forebay.Pipeline(plan)
    .video(frames=8, stride=2, crop=forebay.VideoCrop.UNITS)
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)
_, b = next(iter(pipe))
print("multiview", len(mv.video), "units; batch rows", b["row"].tolist())
print(
    "  video 1 (192 x 96): clip starts",
    [round(float(s), 2) for s in mv.start[6:12]],
    "crop x0",
    [round(c[0]) for c in mv.box[6:12]],
)

import glob
import itertools
import os

import forebay

ds = forebay.Dataset("data/vds")  # 8 videos: 6 of 4 s and 2 of 6 s


def first(plan: forebay.Plan) -> forebay.Batch:
    """The first batch of `plan`'s clips."""
    pipe = forebay.Pipeline(plan, forebay.Video()).transform(
        forebay.Resize((32, 32))
    )
    _, b = next(pipe.to_torch("cuda:0").steps())
    return b


# By default each video is one unit, and its clip starts anywhere in it.
b = first(
    forebay.Plan(ds, global_batch_size=4, seed=0, units=forebay.Clips(frames=8))
)
print(
    "videos   units",
    b["unit"].tolist(),
    "rows",
    b["row"].tolist(),
    "starts",
    b["start"].round(2).tolist(),
)

# Tile makes a unit every 2 s, so long videos weigh more. Each clip starts
# inside its unit.
plan = forebay.Plan(
    ds,
    global_batch_size=4,
    shuffle=forebay.Shuffle.NONE,
    units=forebay.Clips(frames=8, tile=forebay.Tile(2.0)),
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

# Your own spans: an annotation set of a start and an end, in seconds, matched
# to the videos by path.
videos = sorted(
    glob.glob(os.path.abspath("data/videos/**/*.mp4"), recursive=True)
)
ann = forebay.annotations.annotate(ds, "spans")
ann.from_table(
    {
        "path": [videos[3], videos[3], videos[5]],
        "t0": [0.0, 2.0, 1.0],
        "t1": [1.0, 4.0, 1.5],
    },
    on="path",
    start="t0",
    end="t1",
)
ann.commit()
b = first(
    forebay.Plan(
        ds,
        global_batch_size=3,
        shuffle=forebay.Shuffle.NONE,
        units=forebay.Clips(frames=8, within="spans"),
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
plan = forebay.Plan(
    wide,
    global_batch_size=6,
    shuffle=forebay.Shuffle.NONE,
    units=forebay.Clips(
        frames=8,
        stride=2,
        per_row=2,
        align=forebay.Align.EVEN,
        views=forebay.ThreeViews(64),
    ),
)
pipe = (
    forebay.Pipeline(plan, forebay.Video())
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)
(_, b), (_, b1) = itertools.islice(pipe.steps(), 2)
print("multiview", plan.samples(0), "units; batch rows", b["row"].tolist())
print(
    "  video 1 (192 x 96): clip starts",
    b1["start"].round(2).tolist(),
    "crop x0",
    [round(float(c)) for c in b1["crop"][:, 0]],
)

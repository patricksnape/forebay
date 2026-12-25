import glob
import os
from typing import Any

import forebay

# 128 x 128 sources
forebay.index.files("data/crop_vds", "data/videos/*/*.mp4", column="media")
ds = forebay.Dataset("data/crop_vds")
videos = sorted(glob.glob(os.path.abspath("data/videos/*/*.mp4")))
BOX = ("box_x0", "box_y0", "box_x1", "box_y1")

# A box per video, in source pixels, as four annotation columns.
ann = forebay.annotations.annotate(ds, "boxes")
ann.from_table(
    {
        "path": videos,
        **{c: [v] * len(videos) for c, v in zip(BOX, (16, 16, 80, 80))},
    },
    on="path",
)
ann.commit()


def first(clips: forebay.Clips, *ops: Any) -> forebay.Batch:
    """The first batch of `clips`, with the transforms `ops`."""
    plan = forebay.Plan(
        ds,
        global_batch_size=2,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        units=clips,
    )
    pipe = forebay.Pipeline(plan, forebay.Video()).transform(*ops)
    _, b = next(pipe.to_torch("cuda:0").steps())
    return b


clips = forebay.Clips(frames=4)
b = first(clips, forebay.Resize((64, 64)))
print("whole frame ", b["video"].shape, b["crop"][0].tolist())
b = first(clips, forebay.CropBox("box"), forebay.Resize((64, 64)))
print("box         ", b["crop"][0].tolist())
b = first(
    clips,
    forebay.CropBox("box", jitter=(0.25, 0.25)),
    forebay.Resize((64, 64)),
)
print(
    "box, jitter ",
    [round(v, 1) for v in b["crop"][0].tolist()],
    [round(v, 1) for v in b["crop"][1].tolist()],
)
b = first(clips, forebay.Resize((64, 96)))
print(
    "squash      ", b["video"].shape, "frame kept whole, stretched to 96 wide"
)
b = first(
    clips, forebay.Resize((64, 96), fit=forebay.Fit.CONTAIN, fill=(255, 0, 0))
)
print(
    "contain     ",
    b["crop"][0].tolist(),
    "red padding pixel",
    b["video"][0, 0, :, 32, 0].tolist(),
    "picture pixel",
    b["video"][0, 0, :, 32, 48].tolist(),
)

# A box per span, such as a face track, an object or a region of interest: an
# annotation set of spans, each with its box.
ann = forebay.annotations.annotate(ds, "tracks")
ann.from_table(
    {
        "path": videos[:2],
        "t0": [0.0, 0.0],
        "t1": [2.0, 2.0],
        "box_x0": [0, 64],
        "box_y0": [0, 64],
        "box_x1": [64, 128],
        "box_y1": [64, 128],
    },
    on="path",
    start="t0",
    end="t1",
)
ann.commit()
b = first(
    forebay.Clips(frames=4, within="tracks"),
    forebay.CropBox("box"),
    forebay.Resize((64, 64)),
)
print("span boxes  ", b["crop"].tolist())

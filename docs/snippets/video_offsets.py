import itertools

import numpy as np

import forebay

# Video 0 of the cameras dataset (4 s at 16 fps) holds two "episodes": 0.5-2.0 s
# and 2.0-3.5 s.
ds = forebay.Dataset("data/cams")
PERIOD = 1 / 16
spans = [(0.5, 2.0), (2.0, 3.5)]

# One unit per frame. A unit's window starts at its earliest offset, anchor -
# 0.125 s, and `clamp` is the episode's span. Offsets outside the span repeat
# the edge frame and show as frame -1.
start, end, clamp, episode = [], [], [], []
for e, (lo, hi) in enumerate(spans):
    for anchor in np.arange(lo, hi, PERIOD):
        start.append(anchor - 0.125)
        end.append(anchor + PERIOD * 1.001)
        clamp.append((lo, hi))
        episode.append(e)
units = forebay.UnitTable(
    video=(0,) * len(start),
    start=tuple(start),
    end=tuple(end),
    clamp=tuple(clamp),
)
# one number per unit, its index
state = np.arange(len(start), dtype=np.float32)[:, None]

pipe = (
    forebay.Pipeline(
        forebay.Plan(
            ds, global_batch_size=4, shuffle=forebay.Shuffle.NONE, units=units
        )
    )
    .video(frames=2, offsets=[-0.125, 0.0], column="front")
    .transform(forebay.Resize((32, 32)), columns=["front"])
    .offsets(state, deltas=[-2, 0], groups=episode, key="unit", out="state")
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe, 7):
    # the first units of episode 0, and of episode 1 from unit 24
    if step in (0, 6):
        print(
            "units",
            b["unit"].tolist(),
            "\n  frame",
            b["frame"].tolist(),
            "\n  state",
            b["state"][..., 0].tolist(),
            "\n  pad  ",
            b["state_is_pad"].tolist(),
        )

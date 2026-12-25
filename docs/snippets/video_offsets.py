import itertools
import os

import numpy as np

import forebay

# Video 0 of the front camera (4 s at 16 fps) holds two "episodes": 0.5-2.0 s
# and 2.0-3.5 s. As in LeRobot, the dataset has one row per frame, each naming
# the shared video, its time in it, its episode and the robot's state.
PERIOD = 1 / 16
spans = [(0.5, 2.0), (2.0, 3.5)]
rows = []
for e, (lo, hi) in enumerate(spans):
    for t in np.arange(lo, hi, PERIOD):
        rows.append(
            {
                "front": os.path.abspath("data/episodes/front/0.mp4"),
                "timestamp": float(t),
                "episode": e,
                # one number per frame, its index
                "state": float(len(rows)),
            }
        )
forebay.index.table(
    "data/offsets_ds", rows, file_columns={"front": forebay.index.File()}
)
ds = forebay.Dataset("data/offsets_ds")

# One clip per row, its frames at the row's timestamp plus the offsets. An
# offset before the episode's first row repeats that frame and shows as frame
# -1.
plan = forebay.Plan(
    ds,
    global_batch_size=4,
    shuffle=forebay.Shuffle.NONE,
    units=forebay.Clips(
        frames=2,
        offsets=[-0.125, 0.0],
        at=forebay.RowTime("timestamp", clamp="episode"),
        column="front",
    ),
)
pipe = (
    forebay.Pipeline(
        plan,
        forebay.Video("front"),
        # the state two rows back and now, within the episode
        forebay.Fields(
            "state", rows=forebay.RowOffsets([-2, 0], group="episode")
        ),
    )
    .transform(forebay.Resize((32, 32)))
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe.steps(), 7):
    # the first rows of episode 0, and of episode 1 from row 24
    if step in (0, 6):
        print(
            "rows",
            b["row"].tolist(),
            "\n  frame",
            b["frame"].tolist(),
            "\n  state",
            b["state"].tolist(),
            "\n  pad  ",
            b[forebay.keys.is_pad_of("state")].tolist(),
        )

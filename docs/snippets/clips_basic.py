from typing import Any

import forebay

# data/clipds: 256 JPEG rows, the front camera's frames of 4 episodes of 64
# frames, in order, plus a float32 [2, 16, 16] "flow" blob per frame. Each row
# names its episode, and carries the boxes "frame" (the whole frame) and
# "centre".
ds = forebay.Dataset("data/clipds")


def show(name: str, clips: forebay.Clips, *more: Any) -> dict[str, Any]:
    """Print the shapes and rows of one batch of `clips`, and return the
    batch."""
    plan = forebay.Plan(
        ds,
        global_batch_size=4,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        units=clips,
    )
    pipe = forebay.Pipeline(plan, forebay.Image(), *more).transform(
        forebay.Resize((32, 32))
    )
    _, b = next(iter(pipe.to_torch("cuda:0")))
    print(
        f"{name:10} image {tuple(b['image'].shape)} units {b['unit'].tolist()} first/last row {b['row'][:, [0, -1]].tolist()}"
    )
    return b


# One clip per episode, at a random start.
show("random", forebay.Clips(frames=8, group="episode", crop="frame"))
# Every episode cut into back-to-back 8-row clips.
show(
    "windowed",
    forebay.Clips(frames=8, group="episode", crop="frame", cover=True),
)
# Every pair of consecutive rows of each episode: windows of 2 rows, one
# starting on every row (overlapping, as optical flow trains).
pairs = forebay.Clips(
    frames=2,
    group="episode",
    crop="frame",
    tile=forebay.Tile(frames=2, stride=1),
)
show("pairs", pairs)
print(
    "pairs per epoch:",
    forebay.Plan(ds, global_batch_size=4, units=pairs).samples(epoch=0),
)
b = show(
    "extra",
    forebay.Clips(frames=2, group="episode", crop="frame"),
    forebay.Tensor("flow", dtype=forebay.DType.FLOAT32, shape=(2, 16, 16)),
)
print(
    "flow",
    tuple(b["flow"].shape),
    "from the clip's first row:",
    [round(v, 3) for v in b["flow"][:, 0, 0, 0].tolist()],
)

# A box crops every frame of the clip; jitter moves it per clip. Only the box is
# decoded.
b = show(
    "box",
    forebay.Clips(frames=4, group="episode", crop="centre", jitter=(0.2, 0.1)),
)
print(
    "crop of frame 0",
    [round(v, 1) for v in b["crop"][0, 0].tolist()],
    "frame 3",
    [round(v, 1) for v in b["crop"][0, 3].tolist()],
)

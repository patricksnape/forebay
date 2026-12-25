# --8<-- [start:random]
from typing import Any

import forebay

ds = forebay.Dataset("data/clipds")


def show(
    name: str,
    clips: forebay.Clips,
    *more: Any,
    box: tuple[forebay.CropBox, ...] = (),
) -> dict[str, Any]:
    """Show the shape and row numbers of the first batch."""
    plan = forebay.Plan(
        ds,
        global_batch_size=4,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        units=clips,
    )
    pipe = forebay.Pipeline(plan, forebay.Image(), *more).transform(
        *box, forebay.Resize((32, 32))
    )
    _, b = next(pipe.to_torch("cpu").steps())
    print(name, tuple(b["image"].shape), b["row"][:, [0, -1]].tolist())
    return b


# One clip per episode, at a random start.
show("random", forebay.Clips(frames=8, group="episode"))
# --8<-- [end:random]

# --8<-- [start:windows]
# Every episode cut into back-to-back 8-row clips.
show(
    "windowed",
    forebay.Clips(frames=8, group="episode", at=forebay.Grid()),
)
# --8<-- [end:windows]

# --8<-- [start:pairs]
# Every pair of consecutive rows of each episode: windows of 2 rows, one
# starting on every row (overlapping, as optical flow trains).
pairs = forebay.Clips(
    frames=2,
    group="episode",
    tile=forebay.Tile(frames=2, stride=1),
)
show("pairs", pairs)
print(
    "pairs per epoch:",
    forebay.Plan(ds, global_batch_size=4, units=pairs).samples(epoch=0),
)
# --8<-- [end:pairs]

# --8<-- [start:extras]
b = show(
    "extra",
    forebay.Clips(frames=2, group="episode"),
    forebay.Tensor("flow", dtype=forebay.DType.FLOAT32, shape=(2, 16, 16)),
)
print(
    "flow",
    tuple(b["flow"].shape),
    "from the clip's first row:",
    [round(v, 3) for v in b["flow"][:, 0, 0, 0].tolist()],
)
# --8<-- [end:extras]

# --8<-- [start:crop]
# A box crops every frame of the clip; jitter moves it per clip. Only the box is
# decoded.
b = show(
    "box",
    forebay.Clips(frames=4, group="episode"),
    box=(forebay.CropBox("centre", jitter=(0.2, 0.1)),),
)
print(
    "crop of frame 0",
    [round(v, 1) for v in b["crop"][0, 0].tolist()],
    "frame 3",
    [round(v, 1) for v in b["crop"][0, 3].tolist()],
)
# --8<-- [end:crop]

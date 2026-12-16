from typing import Any

import forebay

# data/clipds: 256 JPEG rows, the front camera's frames of 4 episodes of 64
# frames, in order, plus a float32 [2, 16, 16] "flow" blob per frame.
ds = forebay.Dataset("data/clipds")
# One unit per episode.
units = forebay.ClipUnits(
    first=[0, 64, 128, 192], rows=[64] * 4, box=[(0, 0, 128, 128)] * 4
)


def show(name: str, clips: forebay.Clips, **kw: Any) -> dict[str, Any]:
    """Print the shapes and rows of one batch of `clips`, and return the
    batch."""
    pipe = (
        forebay.Pipeline(
            forebay.Plan(
                ds, global_batch_size=4, seed=0, shuffle=forebay.Shuffle.NONE
            )
        )
        .image(clips=clips)
        .transform(forebay.Resize((32, 32)))
    )
    _, b = next(iter(pipe.to_torch("cuda:0")))
    print(
        f"{name:10} image {tuple(b['image'].shape)} units {b['unit'].tolist()} first/last row {b['row'][:, [0, -1]].tolist()}"
    )
    return b


show("random", forebay.Clips(8, units))  # one clip per unit, at a random start
# Every unit split into back-to-back 8-row windows.
show("windowed", forebay.Clips(8, units, window_stride=8))
b = show(
    "extra",
    forebay.Clips(
        2,
        units,
        extra=forebay.ClipExtra("flow", forebay.DType.FLOAT32, (2, 16, 16)),
    ),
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
    forebay.Clips(
        4, forebay.ClipUnits([0], [64], [(32, 32, 96, 96)]), jitter=(0.2, 0.1)
    ),
)
print(
    "crop of frame 0",
    [round(v, 1) for v in b["crop"][0, 0].tolist()],
    "frame 3",
    [round(v, 1) for v in b["crop"][0, 3].tolist()],
)

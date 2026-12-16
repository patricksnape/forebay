import forebay

# 16 fps videos. Row 0 has 96 frames and row 1 has 64.
ds = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)
base = forebay.Pipeline(
    forebay.Plan(ds, global_batch_size=2, seed=0, shuffle=forebay.Shuffle.NONE)
)


def frames(pipe: forebay.Pipeline) -> list[list[int]]:
    """The source frames of each clip in the first batch."""
    _, batch = next(iter(pipe.to_torch("cuda:0")))
    return batch["frame"].tolist()


print(
    "stride=2     ",
    frames(base.video(frames=8, stride=2).transform(forebay.Resize((32, 32))))[
        0
    ],
)
print(
    "fps=4        ",
    frames(base.video(frames=8, fps=4).transform(forebay.Resize((32, 32))))[0],
)
print(
    "offsets      ",
    frames(
        base.video(frames=4, offsets=[-0.25, 0, 0.25, 1.0]).transform(
            forebay.Resize((32, 32))
        )
    )[0],
)
print(
    "spread=2 s   ",
    frames(
        base.video(frames=8, spread=2.0).transform(forebay.Resize((32, 32)))
    )[0],
)
whole = frames(
    base.video(frames=100, whole=True).transform(forebay.Resize((32, 32)))
)
print("whole, row 0 ", whole[0][90:])
print("whole, row 1 ", whole[1][58:70])
print(
    "short=PAD    ",
    frames(base.video(frames=80).transform(forebay.Resize((32, 32))))[1][-20:],
)

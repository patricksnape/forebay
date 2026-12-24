import forebay

# 16 fps videos. Row 0 has 96 frames and row 1 has 64.
ds = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)


def frames(clips: forebay.Clips) -> list[list[int]]:
    """The source frames of each clip in the first batch of `clips`."""
    plan = forebay.Plan(
        ds,
        global_batch_size=2,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        units=clips,
    )
    pipe = forebay.Pipeline(plan, forebay.Video()).transform(
        forebay.Resize((32, 32))
    )
    _, batch = next(pipe.to_torch("cuda:0").steps())
    return batch["frame"].tolist()


print("stride=2     ", frames(forebay.Clips(frames=8, stride=2))[0])
print("fps=4        ", frames(forebay.Clips(frames=8, fps=4))[0])
print(
    "offsets      ",
    frames(forebay.Clips(frames=4, offsets=[-0.25, 0, 0.25, 1.0]))[0],
)
print("spread=2 s   ", frames(forebay.Clips(frames=8, spread=2.0))[0])
whole = frames(forebay.Clips(frames=100, whole=True))
print("whole, row 0 ", whole[0][90:])
print("whole, row 1 ", whole[1][58:70])
print("short=PAD    ", frames(forebay.Clips(frames=80))[1][-20:])

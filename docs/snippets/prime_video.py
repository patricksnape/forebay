import forebay

forebay.index.files(
    "data/vid-src",
    "data/videos/*/*.mp4",
    column="video",
    fields_from_path=forebay.index.PARENT,
)
src = forebay.Dataset("data/vid-src")
clips = forebay.Clips(frames=8, column="video")
pipe = (
    forebay.Pipeline(
        forebay.Plan(src, global_batch_size=4, seed=0, units=clips),
        forebay.Video("video"),
        forebay.Fields("label"),
    )
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)

# A video prime: H.264 re-encoded with a keyframe every 0.5 s, rows in the
# pipeline's read order. forebay.options.Gop.AUTO would measure the GOP for
# these clips instead. The short side is kept because verify compares frames
# with a PSNR floor, which a rescaled synthetic test pattern does not meet.
report = forebay.prime(
    src,
    "data/vid-primed",
    order=pipe,
    transcode={"video": forebay.writer.Video(gop=0.5)},
    verify=4,
)
print(report)

primed = (
    forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset("data/vid-primed"),
            global_batch_size=4,
            seed=0,
            units=clips,
        ),
        forebay.Video("video"),
        forebay.Fields("label"),
    )
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)
for step, batch in primed.steps():
    print(tuple(batch["video"].shape), batch["label"].tolist())
    break

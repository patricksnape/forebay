import forebay

src = "data/vds"  # keyframe every 2 s (32 frames at 16 fps)
primed = "data/vds_gop"


def decoded_per_shown(
    uri: str, at: forebay.Anywhere | forebay.Keyframe
) -> float:
    """How many frames the plan decodes for each frame it shows."""
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=4,
        seed=0,
        units=forebay.Clips(frames=8, at=at),
    )
    return round(plan.view(resolve=True).summary()["decoded_per_shown"], 2)


for at in (forebay.Anywhere(), forebay.Keyframe()):
    name = type(at).__name__
    print(
        f"source, GOP 2 s, {name:8}: {decoded_per_shown(src, at)} frames decoded per frame shown"
    )

# Find the GOP that suits these clips: re-encode a sample at each candidate and
# count the decoded frames.
pipe = forebay.Pipeline(
    forebay.Plan(
        forebay.Dataset(src),
        global_batch_size=4,
        seed=0,
        units=forebay.Clips(frames=8),
    ),
    forebay.Video(),
).transform(forebay.Resize((64, 64)))
spec = forebay.writer.Video(
    gop=forebay.options.Gop.AUTO,
    pipeline=pipe,
    candidates=(0.25, 0.5, 1.0, 2.0),
    sample=4,
    steps=20,
)
print(forebay.gop.choose_gop(pipe, spec=spec))

# Prime with the chosen GOP, here a fixed 0.5 s. The media column is re-encoded
# and its index rebuilt.
forebay.prime(
    forebay.Dataset(src),
    primed,
    transcode={"media": forebay.writer.Video(gop=0.5)},
)
for at in (forebay.Anywhere(), forebay.Keyframe()):
    name = type(at).__name__
    print(
        f"primed,  GOP 0.5 s, {name:8}: {decoded_per_shown(primed, at)} frames decoded per frame shown"
    )

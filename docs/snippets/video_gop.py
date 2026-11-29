import forebay

src = "data/vds"  # keyframe every 2 s (32 frames at 16 fps)
baked = "data/vds_gop"


def decoded_per_shown(uri: str, align: forebay.Align) -> float:
    """How many frames the plan decodes for each frame it shows."""
    pipe = forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=4, seed=0)).video(
        frames=8, size=64, align=align
    )
    return round(pipe.plan_view(resolve=True).summary()["decoded_per_shown"], 2)


for align in (forebay.Align.RANDOM, forebay.Align.KEYFRAME):
    print(
        f"source, GOP 2 s, {align.name:8}: {decoded_per_shown(src, align)} frames decoded per frame shown"
    )

# Find the GOP that suits these clips: re-encode a sample at each candidate and count the decoded
# frames.
pipe = forebay.Pipeline(forebay.Plan(forebay.Dataset(src), batch=4, seed=0)).video(
    frames=8, size=64
)
spec = forebay.Video(
    gop=forebay.Gop.AUTO, pipeline=pipe, candidates=(0.25, 0.5, 1.0, 2.0), sample=4, steps=20
)
print(forebay.choose_gop(pipe, spec).text())

# Bake with the chosen GOP, here a fixed 0.5 s. The media column is re-encoded and its index
# rebuilt.
forebay.bake(src, baked, transcode={"media": forebay.Video(gop=0.5)}, resume=False)
for align in (forebay.Align.RANDOM, forebay.Align.KEYFRAME):
    print(
        f"baked,  GOP 0.5 s, {align.name:8}: {decoded_per_shown(baked, align)} frames decoded per frame shown"
    )

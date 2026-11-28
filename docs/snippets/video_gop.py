import forebay as fb

src = "data/vds"    # keyframe every 2 s (32 frames at 16 fps)
baked = "data/vds_gop"


def decoded_per_shown(uri, align):
    pipe = fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=4, seed=0)).video(frames=8, size=64, align=align)
    return round(pipe.plan_view(resolve=True).summary()["decoded_per_shown"], 2)


for align in (fb.Align.RANDOM, fb.Align.KEYFRAME):
    print(f"source, GOP 2 s, {align.name:8}: {decoded_per_shown(src, align)} frames decoded per frame shown")

# What GOP suits these clips: re-encode a sample at each candidate and count the decoded frames.
pipe = fb.Pipeline(fb.Plan(fb.Dataset(src), batch=4, seed=0)).video(frames=8, size=64)
spec = fb.Video(gop=fb.Gop.AUTO, pipeline=pipe, candidates=(0.25, 0.5, 1.0, 2.0), sample=4, steps=20)
print(fb.choose_gop(pipe, spec).text())

# Bake with the GOP chosen (here a fixed 0.5 s): the media column is re-encoded, its index rebuilt.
fb.bake(src, baked, transcode={"media": fb.Video(gop=0.5)}, resume=False)
for align in (fb.Align.RANDOM, fb.Align.KEYFRAME):
    print(f"baked,  GOP 0.5 s, {align.name:8}: {decoded_per_shown(baked, align)} frames decoded per frame shown")

import forebay as fb
from forebay.tools.index_files import index_files

index_files("data/vid-src", "data/videos/*/*.mp4", column="video", label="parent")
src = fb.Dataset("data/vid-src")
pipe = (fb.Pipeline(fb.Plan(src, batch=4, seed=0)).video(frames=8, size=64, column="video").to_torch("cuda:0"))

# A video bake: H.264 re-encoded with a keyframe every 0.5 s (fb.Gop.AUTO would measure the GOP for
# these clips instead), rows in the pipeline's read order. The short side is kept here: verify compares
# frames with a PSNR floor, which a rescaled synthetic test pattern does not meet.
report = fb.bake(src, "data/vid-baked", order=pipe,
                 transcode={"video": fb.Video(gop=0.5)}, verify=4)
print(report.text())

baked = fb.Pipeline(fb.Plan(fb.Dataset("data/vid-baked"), batch=4, seed=0)).video(
    frames=8, size=64, column="video").to_torch("cuda:0")
for step, batch in baked:
    print(tuple(batch["video"].shape), batch["label"].tolist())
    break

# Evaluation over whole videos: every frame of every video once, in order, in chunks of 24 frames.
import collections

import forebay as fb

ds = fb.Dataset("data/vds")                         # 8 videos of 64 or 96 frames at 16 fps
units = fb.UnitTable.chunks(ds, frames=24)          # back-to-back chunks; each video's last one shorter
pipe = (fb.Pipeline(fb.Plan(ds, batch=4, units=units, shuffle=fb.Shuffle.NONE, last=fb.Last.PARTIAL))
        .video(frames=24, size=64, whole=True)
        .to_torch("cuda:0"))

frames = collections.defaultdict(list)
for step, batch in pipe.epoch(0):
    for row, f in zip(batch["row"], batch["frame"].tolist()):
        frames[int(row)] += [i for i in f if i >= 0]   # -1: padding after a video's last frame
print(len(units.video), "chunks in", len(pipe), "steps")
for row in sorted(frames)[:3]:
    print("video", row, "frames", len(frames[row]), "each once, in order:", frames[row] == list(range(len(frames[row]))))

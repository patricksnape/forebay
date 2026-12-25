# Evaluation over whole videos: every frame of every video once and in order, in
# chunks of 24 frames.
import collections

import forebay

ds = forebay.Dataset("data/vds")  # 8 videos of 64 or 96 frames at 16 fps
# Back-to-back chunks, of which each video's last one is padded.
plan = forebay.Plan(
    ds,
    global_batch_size=4,
    units=forebay.Clips(frames=24, at=forebay.Grid()),
    shuffle=forebay.Shuffle.NONE,
    last=forebay.Last.PARTIAL,
)
pipe = (
    forebay.Pipeline(plan, forebay.Video())
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)

frames = collections.defaultdict(list)
for step, batch in pipe.epoch(0):
    for row, f in zip(batch["row"].tolist(), batch["frame"].tolist()):
        # -1 is padding after a video's last frame
        frames[row] += [i for i in f if i >= 0]
print(plan.samples(0), "chunks in", plan.steps(0), "steps")
for row in sorted(frames)[:3]:
    in_order = frames[row] == list(range(len(frames[row])))
    assert in_order
    print(
        "video",
        row,
        "frames",
        len(frames[row]),
        "each once, in order:",
        in_order,
    )

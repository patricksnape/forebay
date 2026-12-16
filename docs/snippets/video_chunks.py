# Evaluation over whole videos: every frame of every video once and in order, in
# chunks of 24 frames.
import collections

import forebay

ds = forebay.Dataset("data/vds")  # 8 videos of 64 or 96 frames at 16 fps
# Back-to-back chunks, of which each video's last one is shorter.
units = forebay.UnitTable.chunks(ds, frames=24)
pipe = (
    forebay.Pipeline(
        forebay.Plan(
            ds,
            global_batch_size=4,
            units=units,
            shuffle=forebay.Shuffle.NONE,
            last=forebay.Last.PARTIAL,
        )
    )
    .video(frames=24, whole=True)
    .transform(forebay.Resize((64, 64)))
    .to_torch("cuda:0")
)

frames = collections.defaultdict(list)
for step, batch in pipe.epoch(0):
    for row, f in zip(batch["row"].tolist(), batch["frame"].tolist()):
        # -1 is padding after a video's last frame
        frames[row] += [i for i in f if i >= 0]
print(len(units.video), "chunks in", pipe.steps_per_epoch(0), "steps")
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

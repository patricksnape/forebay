# --8<-- [start:intervals]
import glob
import os

import forebay

root = "data/ann_vid"
forebay.index.files(
    root,
    "data/videos/*/*.mp4",
    column="video",
    fields_from_path=forebay.index.PARENT,
)
ds = forebay.Dataset(root)
videos = sorted(glob.glob(os.path.abspath("data/videos/*/*.mp4")))

# Time ranges in seconds, several per video, each with its own attributes.
ann = forebay.annotations.annotate(ds, "actions")
ann.from_table(
    {
        "path": [v for v in videos for _ in (0, 1)],
        "t0": [0.0, 2.5] * len(videos),
        "t1": [2.0, 4.0] * len(videos),
        "action": ["walk", "jump"] * len(videos),
        "score": [0.9, 0.4] * len(videos),
    },
    on="path",
    start="t0",
    end="t1",
    columns={
        "action": forebay.annotations.Category(),
        "score": forebay.annotations.Numeric(),
    },
)
ann.commit()
# --8<-- [end:intervals]

# --8<-- [start:sample]
# Each interval is a unit, so an epoch holds one clip from every interval that
# passes `where`.
plan = forebay.Plan(
    ds,
    global_batch_size=4,
    seed=0,
    units=forebay.Clips(frames=8, within="actions", column="video"),
    where="score > 0.5 and action == 'walk'",
)
pipe = (
    forebay.Pipeline(plan, forebay.Video("video"))
    .transform(forebay.Resize((64, 64)))
    .to_torch("cpu")
)
print(
    plan.samples(0),
    "units per epoch (8 videos x 2 intervals, half pass)",
)
for step, batch in pipe.steps():
    print(
        tuple(batch["video"].shape),
        "starts (s):",
        batch["start"].round(2).tolist(),
    )
    break
# --8<-- [end:sample]

import itertools

import forebay

# 128 x 128 videos in the even rows and 192 x 96 videos in the odd rows.
ds = forebay.Dataset("data/mixed", kind=forebay.SourceKind.FOLDER)
plan = forebay.Plan(ds, global_batch_size=3, shuffle=forebay.Shuffle.NONE)
pipe = (
    forebay.Pipeline(plan)
    .video(frames=4, buckets=[(96, 96), (64, 128)])
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe, 2):
    print(
        step,
        tuple(b["video"].shape),
        "bucket",
        b["bucket"],
        "rows",
        b["row"].tolist(),
    )

# A frame count per bucket, given as (frames, H, W).
pipe = (
    forebay.Pipeline(plan)
    .video(frames=4, buckets=[(8, 96, 96), (4, 64, 128)])
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe, 2):
    print(step, tuple(b["video"].shape))

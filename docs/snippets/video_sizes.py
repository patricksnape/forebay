import itertools

import forebay as fb

ds = fb.Dataset("data/mixed", kind=fb.SourceKind.FOLDER)   # 128 x 128 (even rows) and 192 x 96 (odd rows)
plan = fb.Plan(ds, batch=3, shuffle=fb.Shuffle.NONE)
pipe = fb.Pipeline(plan).video(frames=4, size=[(96, 96), (64, 128)]).to_torch("cuda:0")
for step, b in itertools.islice(pipe, 2):
    print(step, tuple(b["video"].shape), "bucket", b["bucket"], "rows", b["row"])

# A frame count per bucket: (frames, H, W).
pipe = fb.Pipeline(plan).video(frames=4, size=[(8, 96, 96), (4, 64, 128)]).to_torch("cuda:0")
for step, b in itertools.islice(pipe, 2):
    print(step, tuple(b["video"].shape))

import itertools

import forebay

# 24 FLAC files of 1-6 s (row i lasts 1 + i % 6 s)
ds = forebay.Dataset("data/ads")
plan = forebay.Plan(
    ds, global_batch_size=3, seed=0, shuffle=forebay.Shuffle.NONE
)

# Whole clips, zero-padded to the batch's longest; `length` has the real sample
# counts.
pipe = forebay.Pipeline(plan).audio(rate=16000).to_torch("cuda:0")
for step, b in itertools.islice(pipe, 1):
    print(
        "whole  ",
        tuple(b["audio"].shape),
        b["audio"].dtype,
        "length",
        b["length"].tolist(),
    )

# A random window of exactly 1.5 s per clip (shorter clips are padded),
# resampled to 8 kHz.
pipe = forebay.Pipeline(plan).audio(rate=8000, seconds=1.5).to_torch("cuda:0")
for step, b in itertools.islice(pipe, 1):
    print("window ", tuple(b["audio"].shape), "length", b["length"].tolist())

# Clips longer than max_seconds are cut.
pipe = (
    forebay.Pipeline(plan).audio(rate=16000, max_seconds=2.0).to_torch("cuda:0")
)
for step, b in itertools.islice(pipe, 2):
    print("capped ", tuple(b["audio"].shape), "length", b["length"].tolist())

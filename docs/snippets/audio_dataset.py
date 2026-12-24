# --8<-- [start:whole]
import itertools

import forebay

# 24 FLAC files of 1-6 s (row i lasts 1 + i % 6 s)
ds = forebay.Dataset("data/ads")
plan = forebay.Plan(
    ds, global_batch_size=3, seed=0, shuffle=forebay.Shuffle.NONE
)

# Whole clips, zero-padded to the batch's longest; `length` has the real sample
# counts.
pipe = forebay.Pipeline(plan, forebay.Audio(rate=16000)).to_torch("cpu")
for step, b in itertools.islice(pipe.steps(), 1):
    print(
        "whole  ",
        tuple(b["audio"].shape),
        b["audio"].dtype,
        "length",
        b["length"].tolist(),
    )
# --8<-- [end:whole]

# --8<-- [start:window]
# A random window of exactly 1.5 s per clip (shorter clips are padded),
# resampled to 8 kHz.
windows = forebay.Plan(
    ds,
    global_batch_size=3,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
    units=forebay.Spans(seconds=1.5),
)
pipe = forebay.Pipeline(windows, forebay.Audio(rate=8000)).to_torch("cpu")
for step, b in itertools.islice(pipe.steps(), 1):
    print("window ", tuple(b["audio"].shape), "length", b["length"].tolist())
# --8<-- [end:window]

# --8<-- [start:cap]
# Clips longer than max_seconds are cut.
capped = forebay.Plan(
    ds,
    global_batch_size=3,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
    units=forebay.Spans(max_seconds=2.0),
)
pipe = forebay.Pipeline(capped, forebay.Audio(rate=16000)).to_torch("cpu")
for step, b in itertools.islice(pipe.steps(), 2):
    print("capped ", tuple(b["audio"].shape), "length", b["length"].tolist())
# --8<-- [end:cap]

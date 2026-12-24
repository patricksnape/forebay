import itertools

import forebay

ds = forebay.Dataset("data/ads")  # 24 clips: 4 each of 1, 2, ... 6 s
# Clips fall into duration buckets of under 2 s, 2-4 s, 4-6 s and 6 s or more.
# Each batch holds clips of one bucket, as many as fit in 12 s of padded audio
# (clips x the longest clip), and at most 8 clips.
plan = forebay.Plan(
    ds,
    global_batch_size=8,
    seed=0,
    units=forebay.Spans(),
    batching=forebay.Budget(seconds=12.0, buckets=(2, 4, 6)),
    last=forebay.Last.PARTIAL,
)
pipe = forebay.Pipeline(plan, forebay.Audio(rate=16000)).to_torch("cpu")
for step, b in itertools.islice(pipe.steps(), 4):
    n, t = b["audio"].shape
    print(
        f"step {step}: bucket {b['bucket']}, {n} clips x {t / 16000:.0f} s padded = {n * t / 16000:.0f} s,"
        f" lengths {b['length'].tolist()}"
    )

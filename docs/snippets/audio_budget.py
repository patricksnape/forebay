import itertools

import forebay

ds = forebay.Dataset("data/ads")  # 24 clips: 4 each of 1, 2, ... 6 s
# at most 8 clips per batch
plan = forebay.Plan(ds, global_batch_size=8, seed=0)

# Clips fall into duration buckets of under 2 s, 2-4 s, 4-6 s and 6 s or more.
# Each batch holds clips of one bucket, as many as fit in 12 s of padded audio
# (clips x the longest clip).
pipe = (
    forebay.Pipeline(plan)
    .audio(
        rate=16000,
        buckets=(2, 4, 6),
        budget=forebay.Budget(seconds=12.0, flush_epochs=True),
    )
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe, 6):
    n, t = b["audio"].shape
    print(
        f"step {step}: bucket {b['bucket']}, {n} clips x {t / 16000:.0f} s padded = {n * t / 16000:.0f} s,"
        f" lengths {b['length'].tolist()}"
    )

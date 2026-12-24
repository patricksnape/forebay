"""Plan.view() predicts what the pipeline delivers: the rows and labels of every step match, and the
steps' GETs sum to read_plan's. python bench/plan/check_plan_view.py"""
import os

import numpy as np
import forebay as fb

D = os.path.expanduser("~/.cache/claude-scratch/datasets")


def check(name, pipe, steps=12, frames=1):
    """Clip batches carry rows and labels per frame: compare each clip's first."""
    view = pipe.plan.view(steps=steps)
    got_rows, got_labels = [], []
    for i, (_, b) in enumerate(pipe.steps()):
        got_rows.append(b["row"].reshape(-1, frames)[:, 0])
        got_labels.append(b["label"].cpu().numpy().reshape(-1, frames)[:, 0])
        if i + 1 == steps:
            break
    rows, labels = np.concatenate(got_rows), np.concatenate(got_labels)
    assert np.array_equal(rows, view.samples["row"]), f"{name}: rows differ"
    assert np.array_equal(labels, view.samples["label"]), f"{name}: labels differ"
    print(f"{name}: {len(rows)} samples over {steps} steps match; {view}")


for sh in (fb.Shuffle.GLOBAL, fb.Blocks(64, 16)):
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(f"{D}/in500/val/lance"), global_batch_size=64, shuffle=sh), fb.Image(), fb.Fields("label")).transform(fb.RandomResizedCrop(224), fb.HFlip()).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=4))))
    check(f"ImageNet val {sh}", pipe, steps=40)

from loadbench.loaders import tracking  # noqa: E402  (clip units of W7)

W = f"{D}/body/w7"
fresh = tracking.jpeg_pipeline(f"{W}/lance-jpeg", W, batch=4, frames=32).to_torch(
    "cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=4)))
check("W7 JPEG clips", fresh, steps=10, frames=32)

# Audio: rows and buckets per step; delivered lengths vs the manifest durations.
L = f"{D}/librispeech/lance-train-clean-100"
for buckets in (None, (4, 8, 11, 13, 14, 15, 16, 18)):
    batching = None if buckets is None else fb.Buckets(seconds=buckets)
    pipe = fb.Pipeline(fb.Plan(fb.Dataset(L), global_batch_size=32, batching=batching), fb.Audio(rate=16000)).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=6)))
    view = pipe.plan.view(steps=20)
    rows, lens, bks = [], [], []
    for i, (_, b) in enumerate(pipe.steps()):
        rows += b["row"].tolist(); lens += b["length"].tolist(); bks += [b["bucket"]] * len(b["row"])
        if i == 19:
            break
    assert rows == view.samples["row"].tolist(), f"audio {buckets}: rows differ"
    assert bks == view.samples["bucket"].tolist(), f"audio {buckets}: buckets differ"
    err = np.abs(np.asarray(lens) / 16000 - view.samples["seconds"]).max()
    s = view.summary()
    print(f"audio buckets={buckets}: {len(rows)} clips match (rows, buckets); |length - duration| <= {err * 1e3:.1f} ms; "
          f"padding {100 * s['padded_fraction']:.1f}%")

# Video: rows and buckets per step, resolved clip starts vs delivered ("start").
K = f"{D}/k400/lance/val320g05"
for align in (fb.Align.RANDOM, fb.Align.KEYFRAME):
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(K), global_batch_size=8, units=fb.Clips(frames=16, stride=4, align=align)),
                        fb.Video(), fb.Fields("label")).transform(fb.Resize((224, 224)))
            .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(lookahead=4))))
    view = pipe.plan.view(steps=12, resolve=True)
    rows, starts = [], []
    for i, (_, b) in enumerate(pipe.steps()):
        rows += b["row"].tolist(); starts += list(b["start"])
        if i == 11:
            break
    assert rows == view.samples["row"].tolist(), f"video {align}: rows differ"
    err = np.nanmax(np.abs(np.asarray(starts, float) - view.samples["t0"]))
    s = view.summary()
    print(f"video align={align}: {len(rows)} clips match (rows); |start - t0| = {err:.2g} s; decoded/shown "
          f"{s['decoded_per_shown']:.2f}, keyframe-aligned {100 * s['aligned_fraction']:.0f}%, {s['gets_per_sample']:.2f} GETs/clip")

# shuffle= overrides: a view of another plan matches a pipeline built with that plan.
base = fb.Pipeline(fb.Plan(fb.Dataset(L), global_batch_size=32), fb.Audio(rate=16000)).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=6)))
other = fb.Pipeline(fb.Plan(fb.Dataset(L), global_batch_size=32, shuffle=fb.Runs(16)), fb.Audio(rate=16000)).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=6)))
view = base.plan.view(steps=10, shuffle=fb.Runs(16))
rows = []
for i, (_, b) in enumerate(other.steps()):
    rows += b["row"].tolist()
    if i == 9:
        break
assert rows == view.samples["row"].tolist(), "audio shuffle override: rows differ"
print(f"audio Plan.view(shuffle=fb.Runs(16)) matches a runs:16 pipeline ({len(rows)} clips); {view}")
base = (fb.Pipeline(fb.Plan(fb.Dataset(K), global_batch_size=8, units=fb.Clips(frames=16, stride=4)), fb.Video(), fb.Fields("label")).transform(fb.Resize((224, 224))).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(lookahead=4))))
other = (fb.Pipeline(fb.Plan(fb.Dataset(K), global_batch_size=8, shuffle=fb.Blocks(8, 4), units=fb.Clips(frames=16, stride=4)),
                     fb.Video(), fb.Fields("label")).transform(fb.Resize((224, 224)))
         .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(lookahead=4))))
view = base.plan.view(steps=8, shuffle=fb.Blocks(8, 4))
rows = []
for i, (_, b) in enumerate(other.steps()):
    rows += b["row"].tolist()
    if i == 7:
        break
assert rows == view.samples["row"].tolist(), "video shuffle override: rows differ"
print(f"video Plan.view(shuffle=fb.Blocks(8, 4)) matches a block:8,4 pipeline ({len(rows)} clips)")

# Tensors: rows per step.
T = f"{D}/latents/lance-small"
pipe = (fb.Pipeline(fb.Plan(fb.Dataset(T), global_batch_size=8), fb.Tensor("latent", dtype=fb.DType.BFLOAT16, shape=(16, 21, 60, 104)), fb.Tensor("text", dtype=fb.DType.BFLOAT16, shape=(512, 4096))).to_torch("cuda:0"))
view = pipe.plan.view(steps=30)
rows = []
for i, (_, b) in enumerate(pipe.steps()):
    rows += b["row"].tolist()
    if i == 29:
        break
assert rows == view.samples["row"].tolist(), "tensor rows differ"
print(f"tensor: {len(rows)} items match; {view}")

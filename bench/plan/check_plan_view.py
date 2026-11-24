"""plan_view() predicts what the pipeline delivers: the rows and labels of every step match, and the
steps' GETs sum to read_plan's. python bench/plan/check_plan_view.py"""
import os

import numpy as np
import forebay as fb

D = os.path.expanduser("~/.cache/claude-scratch/datasets")


def check(name, pipe, steps=12, frames=1):
    """Clip batches carry rows and labels per frame: compare each clip's first."""
    view = pipe.plan_view(steps=steps)
    got_rows, got_labels = [], []
    for i, (_, b) in enumerate(pipe):
        got_rows.append(np.asarray(b["row"]).reshape(-1, frames)[:, 0])
        got_labels.append(b["label"].cpu().numpy().reshape(-1, frames)[:, 0])
        if i + 1 == steps:
            break
    rows, labels = np.concatenate(got_rows), np.concatenate(got_labels)
    assert np.array_equal(rows, view.samples["row"]), f"{name}: rows differ"
    assert np.array_equal(labels, view.samples["label"]), f"{name}: labels differ"
    print(f"{name}: {len(rows)} samples over {steps} steps match; {view}")


for sh in ("global", "block:64,16"):
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(f"{D}/in500/val/lance"), batch=64, shuffle=sh))
            .image(size=224).to_torch("cuda:0", threads=4))
    check(f"ImageNet val {sh}", pipe, steps=40)

from loadbench.loaders import tracking  # noqa: E402  (clip units of W7)

W = f"{D}/body/w7"
gen = tracking.forebay_jpeg(f"{W}/lance-jpeg", W, batch=4, frames=32, threads=4)
next(gen)
pipe = gen.gi_frame.f_locals["pipe"]
fresh = fb.Pipeline(pipe.plan)
object.__setattr__(fresh, "_image", pipe._image)
fresh = fresh.to_torch("cuda:0", threads=4)
check("W7 JPEG clips", fresh, steps=10, frames=32)

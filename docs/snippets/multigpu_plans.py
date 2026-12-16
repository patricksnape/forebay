import numpy as np
from numpy.typing import NDArray

import forebay

ds = forebay.Dataset("data/shapes/ds")


def pipe(size: int = 1, rank: int = 0, batch: int = 16) -> forebay.Pipeline:
    return (
        forebay.Pipeline(
            forebay.Plan(
                ds, global_batch_size=batch, seed=0, world_size=size, rank=rank
            )
        )
        .image()
        .transform(forebay.Resize(73), forebay.CenterCrop(64))
    )


def rows(view: "forebay.plan_view.PlanView", step: int) -> NDArray:
    """The rows that step `step` of the plan view reads."""
    return view.samples["row"][view.samples["step"] == step]


# 1. Each rank's plan is a contiguous slice of every global batch, and together
# the slices make up the batch.
whole = pipe().plan_view(steps=4)
for size in (2, 4):
    views = [pipe(size, r).plan_view(steps=4) for r in range(size)]
    union_ok = all(
        np.array_equal(
            np.concatenate([rows(v, s) for v in views]), rows(whole, s)
        )
        for s in range(4)
    )
    assert union_ok
    print(
        f"world size {size}: rank 0 reads",
        rows(views[0], 1).tolist(),
        "of step 1; union == global batch:",
        union_ok,
    )

# 2. The global batch must divide by the world size.
try:
    forebay.Plan(
        ds, global_batch_size=10, world_size=4, rank=0
    ).local_batch_size
except ValueError as e:
    print("ValueError:", e)

# 3. One process with several GPUs: a list of devices gives one lane per device,
# each with its own slice. Here both entries are cuda:0, the one GPU this
# machine has.
two = pipe().to_torch(["cuda:0", "cuda:0"])
_, per_device = next(iter(two))
print(
    "lanes:",
    [tuple(b["image"].shape) for b in per_device],
    "rows:",
    [b["row"][:3].tolist() for b in per_device],
)

# 4. Resume on another world size. The checkpoint's step is all that is needed.
one = pipe().to_torch("cuda:0")
it = one.steps()
for _ in range(3):
    next(it)
state = one.state_dict()
it.close()
resumed = pipe(4, 1).to_torch("cuda:0")
# From 1 GPU to 4 the layout differs, so rank 1 continues at step 3.
resumed.load_state_dict(state)
step, batch = next(iter(resumed))
print(
    "resumed at step",
    step,
    "rank 1 of 4 reads",
    batch["row"].tolist(),
    "= slice [4:8] of the global step 3:",
    rows(whole, 3)[4:8].tolist(),
)

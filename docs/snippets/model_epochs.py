import numpy as np

import forebay

# 256 items at 100 per step make an epoch of 2.56 steps.
plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=100, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_torch("cuda:0")
)
print(
    "steps(0) =",
    plan.steps(0),
    "; epoch bounds:",
    [plan.epoch_bounds(e) for e in range(3)],
)

# Last.WRAP, the default, never drops items. Step 2, the last of epoch 0,
# already holds the first items of epoch 1.
s = plan.view(steps=6).samples
for step in range(4):
    print(
        "step",
        step,
        "items per epoch:",
        np.bincount(s["epoch"][s["step"] == step], minlength=2).tolist(),
    )

for e in range(2):  # pipe.epoch(e) runs exactly the steps of epoch e
    steps = [
        (step, sorted(set(batch["epoch"].tolist())))
        for step, batch in pipe.epoch(e)
    ]
    print("epoch", e, "(step, epochs in it):", steps)

# With Last.DROP and Last.PARTIAL, every step holds items of one epoch only.
for last in (forebay.Last.DROP, forebay.Last.PARTIAL):
    plan = forebay.Plan(
        forebay.Dataset("data/ds"), global_batch_size=100, seed=0, last=last
    )
    p = (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_torch("cuda:0")
    )
    print(
        last,
        "epoch bounds:",
        [plan.epoch_bounds(e) for e in range(2)],
        "batch sizes of epoch 0:",
        [len(b["row"]) for _, b in p.epoch(0)],
    )

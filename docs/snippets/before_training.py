import torch

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_torch("cuda")
)

# 1. Can the data meet the plan?
print(pipe.check(print_report=False, raise_on=None).text())

# 2. What will the run read? Labels per step, from the plan alone.
view = pipe.plan_view(steps=8)
print(
    view.sql(
        "SELECT label, COUNT(*) AS n FROM samples GROUP BY label ORDER BY label"
    )
)

# 3. What will it hold? Host, pinned and GPU memory, against what is free.
rep = pipe.resources()
print(
    f"host {rep.host_total() / 1e6:.0f} MB, gpu {rep.total(forebay.resources.Place.GPU) / 1e6:.0f} MB"
)

# 4. What will a given example look like, wherever it appears: row 5 in epoch
# 89.
(p,) = pipe.positions_of(5, epochs=[89])[:1]
item = pipe.item_at(p)
print(
    "position",
    p,
    "step",
    p // plan.global_batch_size,
    "row",
    int(item["row"]),
    tuple(item["image"].shape),
)

# 5. The batch a log names: step 1234, exactly as training will receive it.
b = pipe.batch_at(1234)
same_pixels = torch.equal(b["image"], pipe.batch_at(1234)["image"])
assert same_pixels
print(
    "step 1234 rows",
    b["row"][:4].tolist(),
    "same pixels again:",
    same_pixels,
)

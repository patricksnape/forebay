import torch

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_torch("cuda:0")
)

# Where row 5 is delivered in the last epoch of a 90-epoch run: its absolute
# position, from the plan alone.
(p,) = pipe.positions_of(5, epochs=[89])
print("position:", p, "step:", p // plan.global_batch_size)

# The sample there, as training will receive it: the same crop and flip, before
# the run reaches it.
item = pipe.item_at(p)
print(
    "row:",
    int(item["row"]),
    "image:",
    tuple(item["image"].shape),
    item["image"].dtype,
)
same_pixels = torch.equal(item["image"], pipe.item_at(p)["image"])
assert same_pixels
print("the same pixels when asked again:", same_pixels)
# Its whole batch: pipe.batch_at(p // plan.global_batch_size).

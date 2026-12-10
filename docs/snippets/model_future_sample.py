import torch

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), batch=64, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_torch("cuda:0")
)

# Where row 5 is delivered in the last epoch of a 90-epoch run, found from the plan alone.
(late,) = pipe.appearances(5, epochs=[89])
print(late)

# Its batch there, as training will receive it: the same crop and flip, before the run reaches it.
b = pipe.batch(late.step)
img = b["image"][late.slot]
print("row:", int(b["row"][late.slot]), "image:", tuple(img.shape), img.dtype)
again = pipe.batch(late.step)["image"][late.slot]
print("the same pixels when asked again:", torch.equal(img, again))

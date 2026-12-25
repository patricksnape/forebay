import torch

import forebay

mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
plan = forebay.Plan(forebay.Dataset("data/sized"), global_batch_size=8, seed=0)

# Four crops of one image: a large one and three small ones. Each has a random
# group of its own, so each draws its own box, flip and colours.
small = [f"small{i}" for i in range(3)]
pipe = (
    forebay.Pipeline(
        plan,
        forebay.Image(name="large"),
        *[forebay.Image(name=n, random_group=n) for n in small],
    )
    .transform(
        forebay.RandomResizedCrop(224, scale=(0.32, 1.0)),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4, 0.2, 0.1),
        forebay.Normalize(mean, std),
        columns=["large"],
    )
    .transform(
        forebay.RandomResizedCrop(96, scale=(0.05, 0.32)),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4, 0.2, 0.1),
        forebay.Normalize(mean, std),
        columns=small,
    )
    # The patches of the large crop that the model has to predict.
    .block_masks(forebay.BlockMasks((14, 14), p=1.0, columns=("large",)))
    .to_torch("cuda:0")
)
_, batch = next(pipe.steps())
print("large", tuple(batch["large"].shape))
print("small", tuple(torch.cat([batch[n] for n in small]).shape))
mask = batch["large_mask"]
print("mask ", tuple(mask.shape), mask.dtype)
assert (mask.sum(1).cpu() == batch["large_mask_count"]).all()
print(
    "boxes differ:", bool((batch["small0_crop"] != batch["small1_crop"]).any())
)

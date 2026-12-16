# WeightedRandomSampler with class weights, against Plan(weights=). Both print
# the class counts of one epoch.
from typing import Any

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

import forebay

ds = forebay.Dataset("data/imb")  # cat 240, dog 100, fox 50, owl 10
labels = forebay.attributes(ds)["label"]
counts = np.bincount(labels)

# In torch each sample has a weight of 1 / its class count, and the draws are
# with replacement.
w = torch.as_tensor(1.0 / counts[labels])
drawn = list(
    WeightedRandomSampler(
        w,
        num_samples=len(w),
        replacement=True,
        generator=torch.Generator().manual_seed(0),
    )
)
print(
    "WeightedRandomSampler  ", np.bincount(labels[drawn], minlength=4).tolist()
)


# In forebay the plan holds each row's expected uses, and the draws are a
# function of the seed.
def epoch_counts(**plan: Any) -> list[int]:
    """The class counts of epoch 0 under the plan options `plan`."""
    pipe = (
        forebay.Pipeline(forebay.Plan(ds, global_batch_size=40, seed=0, **plan))
        .image()
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    )
    s = pipe.plan_view(steps=pipe.steps_per_epoch()).samples
    return np.bincount(labels[s["row"][s["epoch"] == 0]], minlength=4).tolist()


print("Balance('kind')         ", epoch_counts(weights=forebay.Balance("kind")))
print(
    "Balance('kind', 0.5)    ",
    epoch_counts(weights=forebay.Balance("kind", alpha=0.5)),
)
print(
    "RepeatFactor('kind',0.2)",
    epoch_counts(weights=forebay.RepeatFactor("kind", 0.2)),
)

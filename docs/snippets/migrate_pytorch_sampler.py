# The DataLoader's sampler, shuffle, set_epoch, DistributedSampler and
# drop_last, as forebay plans. Nothing is read, because plan_view only plans.
from typing import Any

from numpy.typing import NDArray

import forebay

ds = forebay.Dataset("data/ds")  # 256 rows


def planned(steps: int, batch: int = 64, **plan: Any) -> dict[str, NDArray]:
    """The planned samples of the first `steps` steps, as numpy columns."""
    pipe = (
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=batch, seed=0, **plan)
        )
        .image()
        .transform(forebay.RandomResizedCrop(32), forebay.HFlip())
    )
    return pipe.plan_view(steps=steps).samples


# shuffle=True with sampler.set_epoch(e): each epoch gets a fresh permutation, a
# pure function of the seed and the epoch.
s = planned(8)
e0, e1 = (s["row"][s["epoch"] == e].tolist() for e in (0, 1))
same_rows = sorted(e0) == sorted(e1)
assert same_rows
reordered = e0 != e1
assert reordered
print("epoch 0 and 1: same rows", same_rows, "| different order", reordered)

# shuffle=False, as for evaluation: every epoch is in storage order.
s = planned(8, shuffle=forebay.Shuffle.NONE)
none_repeats = (
    s["row"][s["epoch"] == 0].tolist() == s["row"][s["epoch"] == 1].tolist()
)
assert none_repeats
print(
    "Shuffle.NONE: epoch 0 == epoch 1 ==",
    s["row"][:3].tolist(),
    "...",
    none_repeats,
)

# DistributedSampler: every rank builds the same plan with its own
# world_size=size, rank=r, and gets a slice of each global batch.
one = planned(1)["row"].tolist()
two = [planned(1, world_size=2, rank=r)["row"].tolist() for r in range(2)]
sliced = two[0] + two[1] == one
assert sliced
print(
    "global batch 64 on 2 ranks: slices of",
    len(two[0]),
    "== the 1-rank batch:",
    sliced,
)

# drop_last: with 100 rows per step, the default plan's third step holds the
# last 56 rows of epoch 0 and the first 44 of epoch 1. Last.DROP is
# drop_last=True. Last.PARTIAL is drop_last=False, which gives a smaller last
# batch.
expected = {
    forebay.Last.WRAP: ([100, 100, 100, 100], [0, 1]),
    forebay.Last.DROP: ([100, 100, 100, 100], [1]),
    forebay.Last.PARTIAL: ([100, 100, 56, 100], [0]),
}
for last, (want_sizes, want_epochs) in expected.items():
    s = planned(4, batch=100, shuffle=forebay.Shuffle.NONE, last=last)
    sizes = [int((s["step"] == t).sum()) for t in range(4)]
    epochs = sorted(set(s["epoch"][s["step"] == 2].tolist()))
    assert (sizes, epochs) == (want_sizes, want_epochs)
    print(f"{last}: step sizes", sizes, "| epochs of step 2", epochs)

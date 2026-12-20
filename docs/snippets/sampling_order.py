# Two explicit orders over the imbalanced toy set: a curriculum, and a recorded
# order replayed by row key.
import numpy as np
from numpy.typing import NDArray

import forebay

ds = forebay.Dataset("data/imb")


def curriculum(
    epoch: int, rng: np.random.Generator, attrs: forebay.annotations.Attributes
) -> NDArray:
    """Epoch 0 holds only cats and dogs. Later epochs hold everything, with
    foxes and owls twice."""
    names = attrs.names["kind"]
    kind = np.asarray(names)[attrs["kind"]]
    if epoch == 0:
        return rng.permutation(np.flatnonzero(np.isin(kind, ["cat", "dog"])))
    rare = np.flatnonzero(np.isin(kind, ["fox", "owl"]))
    return rng.permutation(np.concatenate([np.arange(attrs.rows), rare]))


plan = forebay.Plan(
    ds,
    global_batch_size=40,
    seed=0,
    order=forebay.Order(curriculum),
    last=forebay.Last.PARTIAL,
)
print("steps per epoch:", [plan.steps(e) for e in range(2)])
a, b = plan.epoch_bounds(1)
v = plan.view(steps=b, columns=["kind"])
names = v.names["kind"]
for e in range(2):
    k = v.samples["kind"][v.samples["epoch"] == e]
    print(
        f"epoch {e}:",
        {names[c]: int((k == c).sum()) for c in range(len(names))},
    )

# A recorded order of paths, such as another tool's sampler gives, replayed as
# the same sequence every epoch.
keys = forebay.row_keys(ds)
recorded = [keys[i] for i in (12, 7, 399, 7)]
plan = forebay.Plan(
    ds, global_batch_size=4, order=forebay.Order.from_keys(recorded)
)
print("rows of step 0:", plan.view(steps=1).samples["row"].tolist())

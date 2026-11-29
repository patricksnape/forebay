# An explicit order: a curriculum over the imbalanced toy set, and a recorded order replayed by row key.
import numpy as np

import forebay

ds = forebay.Dataset("data/imb")


def curriculum(epoch, rng, attrs):
    # Epoch 0: cats and dogs only; from epoch 1: everything, foxes and owls twice.
    names = attrs.names["kind"]
    kind = np.asarray(names)[attrs["kind"]]
    if epoch == 0:
        return rng.permutation(np.flatnonzero(np.isin(kind, ["cat", "dog"])))
    rare = np.flatnonzero(np.isin(kind, ["fox", "owl"]))
    return rng.permutation(np.concatenate([np.arange(attrs.rows), rare]))


pipe = forebay.Pipeline(forebay.Plan(ds, batch=40, seed=0, order=forebay.Order(curriculum), last=forebay.Last.PARTIAL)).image(size=32)
print("steps per epoch:", [pipe.steps_per_epoch(e) for e in range(2)])
a, b = pipe.epoch_bounds(1)
v = pipe.plan_view(steps=b, columns=["kind"])
names = v.names["kind"]
for e in range(2):
    k = v.samples["kind"][v.samples["epoch"] == e]
    print(f"epoch {e}:", {names[c]: int((k == c).sum()) for c in range(len(names))})

# A recorded order (paths, e.g. from another tool's sampler), replayed: the same sequence every epoch.
keys = forebay.row_keys(ds)
recorded = [keys[i] for i in (12, 7, 399, 7)]
p = forebay.Pipeline(forebay.Plan(ds, batch=4, order=forebay.Order.from_keys(recorded))).image(size=32)
print("rows of step 0:", p.plan_view(steps=1).samples["row"].tolist())

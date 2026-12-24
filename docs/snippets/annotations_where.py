# --8<-- [start:setup]
import csv
import glob
import os
from itertools import islice

import numpy as np

import forebay

# Index without labels: they come from the annotations below.
forebay.index.files("data/ann_ds", "data/images/**/*.jpg")
ds = forebay.Dataset("data/ann_ds")

# A typical metadata table: one row per image, keyed by the same path the
# indexer recorded.
rng = np.random.default_rng(0)
tags = ["person", "car", "dog", "tree"]
with open("data/ann_meta.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "split", "quality", "objects"])
    for p in sorted(glob.glob(os.path.abspath("data/images/*/*.jpg"))):
        w.writerow(
            [
                p,
                "val" if rng.random() < 0.2 else "train",
                round(rng.random(), 2),
                ",".join(rng.choice(tags, rng.integers(1, 3), replace=False)),
            ]
        )
# --8<-- [end:setup]

# --8<-- [start:annotate]
ann = forebay.annotations.annotate(ds, "meta")
ann.from_paths(r"/(?P<animal>\w+)/\d+\.jpg")
ann.from_table(
    "data/ann_meta.csv",
    on="path",
    columns={
        "split": forebay.annotations.Category(),
        "quality": forebay.annotations.Numeric(),
        "objects": forebay.annotations.Tags(),
    },
)
ann.derive("tier", lambda a: np.where(a["quality"] > 0.5, "high", "low"))
ann.commit()
# --8<-- [end:annotate]

# --8<-- [start:load]
print(forebay.annotations.list_annotations(ds))
a = forebay.attributes(ds)
print("animal:", a.names["animal"], "| objects:", a.names["objects"])
print(
    "row 0:",
    a.label("animal", int(a["animal"][0])),
    a.label("split", int(a["split"][0])),
    float(a["quality"][0]),
    [a.label("objects", int(t)) for t in a["objects"][0]],
)
# --8<-- [end:load]

# --8<-- [start:sample]
# Keep the training images, with a stricter quality cut for owls.
where = "split == 'train' and (animal != 'owl' or quality > 0.8)"


def uses(
    weights: forebay.Balance | forebay.Mixture | None = None,
) -> dict[str, int]:
    """Count each animal in 40 batches without decoding the images."""
    plan = forebay.Plan(
        ds, global_batch_size=64, seed=0, where=where, weights=weights
    )
    pipe = forebay.Pipeline(plan, forebay.Fields("animal")).to_numpy()
    names = a.names["animal"]
    counts = np.zeros(len(names), dtype=int)
    for step, batch in islice(pipe.steps(), 40):
        counts += np.bincount(batch["animal"], minlength=len(names))
    return dict(zip(names, counts.tolist()))


print("where only:     ", uses())
print("+ Balance:      ", uses(forebay.Balance("animal")))
print(
    "Mixture 50% owl:", uses(forebay.Mixture("animal", proportion={"owl": 0.5}))
)
# --8<-- [end:sample]

# --8<-- [start:tags]
for condition in (
    None,
    "'car' in objects",
    "'car' in objects and quality > 0.5",
):
    plan = forebay.Plan(ds, global_batch_size=8, where=condition)
    print(f"{str(condition):38} {plan.samples(0):3d} samples")
# --8<-- [end:tags]

# --8<-- [start:sql]
matches = ds.sql("SELECT _row FROM labels WHERE animal = ?", "owl")
rows = [record["_row"] for record in matches]
plan = forebay.Plan(ds, global_batch_size=8, rows=rows)
print(plan.samples(0), "owls")
# --8<-- [end:sql]

# --8<-- [start:annotate]
import csv
import glob
import os
import warnings
from typing import Any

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

# starts a new version of the annotation set "meta"
ann = forebay.annotations.annotate(ds, "meta")
# a column parsed from each row's key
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
print(ann.commit().split(".penstock/")[1])

print(forebay.annotations.list_annotations(ds))
# per-row numpy arrays, with each column's kind and names
a = forebay.attributes(ds)
print({k: a.kinds[k].value for k in sorted(a.keys())})
print("animal:", a.names["animal"], "| objects:", a.names["objects"])
print(
    "row 0:",
    a.label("animal", int(a["animal"][0])),
    a.label("split", int(a["split"][0])),
    float(a["quality"][0]),
    [a.label("objects", int(t)) for t in a["objects"][0]],
)
# --8<-- [end:annotate]


# --8<-- [start:sample] `where` chooses the rows to sample and `weights` how
# often. Both read the annotations.
def uses(**plan_kw: Any) -> dict[str, int] | None:
    """Count the animals in the first 40 batches of a plan built with
    `plan_kw`."""
    # oversampling the rare owls warns that every repeat is another read
    warnings.simplefilter("ignore")
    plan = forebay.Plan(ds, global_batch_size=64, seed=0, **plan_kw)
    pipe = (
        forebay.Pipeline(plan)
        .image()
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
        .fields("animal")
        .to_numpy(0)
    )
    counts = np.zeros(4, int)
    for step, batch in pipe:
        counts += np.bincount(batch["animal"], minlength=4)
        if step == 39:
            return dict(zip(a.names["animal"], counts.tolist()))


# Make the classes unequal first: owls only when their quality is high.
where = "split == 'train' and (animal != 'owl' or quality > 0.8)"
print("where only:     ", uses(where=where))
print("+ Balance:      ", uses(where=where, weights=forebay.Balance("animal")))
print(
    "Mixture 50% owl:",
    uses(
        where=where, weights=forebay.Mixture("animal", proportion={"owl": 0.5})
    ),
)
# --8<-- [end:sample]

# --8<-- [start:tags]
# On a tags column, `'car' in objects` keeps the rows that carry the tag.
# Each line prints the items per epoch (steps x batch of 8).
for w in (None, "'car' in objects", "'car' in objects and quality > 0.5"):
    pipe = (
        forebay.Pipeline(forebay.Plan(ds, global_batch_size=8, seed=0, where=w))
        .image()
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    )
    print(f"{str(w):38} {pipe.steps_per_epoch() * 8:4d} items per epoch")
# --8<-- [end:tags]

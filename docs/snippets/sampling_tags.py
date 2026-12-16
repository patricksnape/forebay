from typing import Any

import forebay

# The column `objects` holds several tags per image: its class, sometimes
# `ball`, and for some dogs `bone`.
ds = forebay.Dataset("data/imb")
TAGS = ("cat", "dog", "fox", "owl", "ball", "bone")


def tag_uses(label: str, **plan: Any) -> None:
    """Print how often each tag is used in epoch 0 under the plan options
    `plan`."""
    pipe = (
        forebay.Pipeline(forebay.Plan(ds, global_batch_size=40, seed=0, **plan))
        .image()
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    )
    v = pipe.plan_view(steps=pipe.steps_per_epoch(), columns=["objects"])
    # tags come as comma-joined codes, and names[code] is the tag
    names = v.names["objects"]
    objs = [
        [names[int(c)] for c in o.split(",")]
        for o, e in zip(v.samples["objects"], v.samples["epoch"])
        if e == 0
    ]
    print(
        f"{label:37}{len(objs):4d} uses  "
        + "  ".join(f"{t} {sum(t in o for o in objs):3d}" for t in TAGS)
    )


tag_uses("as stored")
tag_uses("Balance('objects')", weights=forebay.Balance("objects"))
tag_uses(
    "Balance('objects', multi=Multi.SUM)",
    weights=forebay.Balance("objects", multi=forebay.Multi.SUM),
)
tag_uses(
    "RepeatFactor('objects', 0.2)",
    weights=forebay.RepeatFactor("objects", thresh=0.2),
)
tag_uses("where=\"'ball' in objects\"", where="'ball' in objects")

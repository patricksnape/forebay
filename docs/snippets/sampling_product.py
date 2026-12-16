from typing import Any

import forebay

ds = forebay.Dataset("data/imb")


def table(**plan: Any) -> None:
    """Print the uses of each kind and origin in epoch 0 under the plan options
    `plan`."""
    pipe = (
        forebay.Pipeline(forebay.Plan(ds, global_batch_size=40, seed=0, **plan))
        .image()
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    )
    v = pipe.plan_view(steps=pipe.steps_per_epoch(), columns=["kind", "origin"])
    s = v.samples
    e = s["epoch"] == 0
    kinds, origins = v.names["kind"], v.names["origin"]
    print(f"{e.sum()} uses in the epoch")
    for o, name in enumerate(origins):
        print(
            f"  {name:9}"
            + "  ".join(
                f"{k} {int(((s['kind'] == i) & (s['origin'] == o) & e).sum()):3d}"
                for i, k in enumerate(kinds)
            )
        )


print("as stored")
table()
print("Balance('kind') * Mixture('origin', proportion={'internal': 0.5})")
table(
    weights=forebay.Balance("kind")
    * forebay.Mixture("origin", proportion={"internal": 0.5})
)
print(
    "Balance('kind') * Mixture('origin', repeat={'internal': 3}), no epoch_size"
)
table(
    weights=forebay.Balance("kind")
    * forebay.Mixture("origin", repeat={"internal": 3})
)
print("the same with epoch_size=400")
table(
    weights=forebay.Balance("kind")
    * forebay.Mixture("origin", repeat={"internal": 3}),
    epoch_size=400,
)

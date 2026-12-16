from typing import Any

import numpy as np

import forebay

ds = forebay.Dataset("data/imb")  # 400 images: cat 240, dog 100, fox 50, owl 10


def uses(**plan: Any) -> None:
    """Print how often each class is used in one epoch, from the plan alone:
    nothing is read."""
    pipe = (
        forebay.Pipeline(forebay.Plan(ds, global_batch_size=40, seed=0, **plan))
        .image()
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    )
    steps = pipe.steps_per_epoch()
    v = pipe.plan_view(steps=steps, columns=["kind"])
    # The last step of an epoch may hold the next epoch's first items.
    epoch0 = v.samples["epoch"] == 0
    n = np.bincount(v.samples["kind"][epoch0], minlength=4)
    print(
        f"{n.sum():3d} uses, {steps:2d} steps  "
        + "  ".join(f"{k} {c:3d}" for k, c in zip(v.names["kind"], n))
    )


print("as stored")
uses()
print("Balance('kind')                   every class equally often")
uses(weights=forebay.Balance("kind"))
print("Balance('kind', alpha=0.5)        halfway between equal and as stored")
uses(weights=forebay.Balance("kind", alpha=0.5))
print(
    "RepeatFactor('kind', 0.2)         rare classes repeated, nothing dropped"
)
uses(weights=forebay.RepeatFactor("kind", thresh=0.2))
print("Mixture(proportion={'owl': 0.25}) owl is a quarter of the epoch")
uses(weights=forebay.Mixture("kind", proportion={"owl": 0.25}))
print("Mixture(repeat={'owl': 5})        each owl five times")
uses(weights=forebay.Mixture("kind", repeat={"owl": 5}))
print("where=\"kind != 'cat'\"             cats removed")
uses(where="kind != 'cat'")
print("Balance, epoch_size=800")
uses(weights=forebay.Balance("kind"), epoch_size=800)

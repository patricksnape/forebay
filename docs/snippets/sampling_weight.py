from typing import Any

import numpy as np

import forebay

ds = forebay.Dataset("data/imb")
# a numeric column, one value per row
quality = forebay.attributes(ds)["quality"]


def mean_quality(label: str, **options: Any) -> None:
    """Print the uses, distinct rows and mean quality of epoch 0 under the plan
    options `options`."""
    plan = forebay.Plan(ds, global_batch_size=40, seed=0, **options)
    s = plan.view(steps=plan.steps()).samples
    rows = s["row"][s["epoch"] == 0]
    print(
        f"{label:28}{len(rows):4d} uses, {len(np.unique(rows)):3d} different rows, mean quality {quality[rows].mean():.2f}"
    )


mean_quality("as stored")
mean_quality("Weight('quality')", weights=forebay.Weight("quality"))
mean_quality("where='quality > 0.5'", where="quality > 0.5")

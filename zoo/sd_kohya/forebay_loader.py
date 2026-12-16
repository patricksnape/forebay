"""kohya sd-scripts' Stable Diffusion fine-tuning input, loaded with forebay.

- Each subset's num_repeats becomes an integer sampling weight, so each image
  gets that many uses per epoch.
- The image lane uses kohya's resolutions as aspect buckets. It resizes each
  image to cover its bucket, trims it at the centre and flips it with
  probability 0.5.
- `.text` applies kohya's caption ops in kohya's order: caption dropout, tag
  shuffle and tag dropout. The tag ops leave the first tag in place (kohya's
  keep_tokens).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

import forebay

import reference as K

RESOS = K.make_bucket_resolutions((512, 512), 256, 1024, 64)
REPEATS = {"focus": 3, "base": 1}


def kohya_buckets(attrs: Mapping[str, NDArray[Any]]) -> NDArray[np.int_]:
    """Assign each image to a bucket as kohya does, by the nearest |w/h - bucket
    w/h|.

    forebay's own assignment uses the log aspect instead, and agrees on about
    99% of images.
    """
    W, H = attrs["width"].astype(int), attrs["height"].astype(int)
    return np.asarray(
        [RESOS.index(K.select_bucket(RESOS, w, h)[0]) for w, h in zip(W, H)]
    )


def pipeline(
    uri: str, batch: int = 8, seed: int = 0, native_buckets: bool = False
) -> forebay.Pipeline:
    ds = forebay.Dataset(uri)
    # A one-off pipeline reads the rows' attributes: their subsets and image
    # sizes.
    a = (
        forebay.Pipeline(forebay.Plan(ds, global_batch_size=1))
        .image()
        .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
        .attributes()
    )
    names = a.names["subset"]
    reps = np.asarray([REPEATS[names[c]] for c in a.values["subset"]], float)
    plan = forebay.Plan(
        ds,
        global_batch_size=batch,
        seed=seed,
        weights=tuple(reps),
        epoch_size=float(reps.sum()),
    )
    return (
        forebay.Pipeline(plan)
        .image(
            buckets=[(h, w) for w, h in RESOS],
            bucket_of=None
            if native_buckets
            else kohya_buckets(a.values).tolist(),
        )
        .transform(forebay.Resize(None, fit=forebay.Fit.COVER), forebay.HFlip())
        .text(
            "caption",
            forebay.text.CaptionDropout(0.05),
            forebay.text.TagShuffle(keep=1),
            forebay.text.TagDropout(0.1, keep=1),
        )
    )

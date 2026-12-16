"""CINIC-10 image classification from its Lance release, loaded with forebay.

The dataset is read in place: its manifest gives each row's PNG as a byte range
in the Lance file, so nothing is copied. The image lane decodes the 32 x 32
images, and `.transform` flips and normalises them on the GPU. The image lane
delivers the string label as codes numbering the sorted class names, which are
the recipe's `CLASSES`.

The batch holds:

- `batch["image"]`: float32 [B, 3, 32, 32], normalised with CINIC-10's channel
  statistics.
- `batch["label"]`: int64 [B], the index of the class in `CLASSES`.
"""

import forebay

from reference import MEAN, STD


def pipeline(
    uri: str, batch: int = 64, seed: int = 0, augment: bool = True
) -> forebay.Pipeline:
    """The recipe's training input; `augment=False` gives its test input (no
    flip)."""
    flip = (forebay.HFlip(0.5),) if augment else ()
    return (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(uri), global_batch_size=batch, seed=seed
            )
        )
        .image()
        .transform(
            forebay.Resize((32, 32)), *flip, forebay.Normalize(MEAN, STD)
        )
    )

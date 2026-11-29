"""CINIC-10 image classification from its Lance release, loaded with forebay.

The dataset is read in place: its manifest gives each row's PNG as a byte range in the Lance file, so
nothing is copied. The image lane decodes the 32 x 32 images, `.augment` flips and normalises them on
the GPU, and a map stage turns forebay's category codes into the recipe's class indices.

The batch holds:

- `batch["image"]`: float32 [B, 3, 32, 32], normalised with CINIC-10's channel statistics.
- `batch["label"]`: int64 [B], the index of the class in `CLASSES`.
"""

import torch

import forebay

from reference import CLASSES, MEAN, STD


class ClassIndex:
    """Map stage: forebay codes a string column by first appearance; the recipe indexes `CLASSES`."""

    def __init__(self, names: list[str]) -> None:
        self.lut = torch.tensor([CLASSES.index(n) for n in names])

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        out = dict(b)
        if self.lut.device != b["label"].device:
            self.lut = self.lut.to(b["label"].device)
        out["label"] = self.lut[b["label"]]
        return out


def pipeline(uri: str, batch: int = 64, seed: int = 0, augment: bool = True) -> forebay.Pipeline:
    """The recipe's training input; `augment=False` gives its test input (no flip)."""
    p = (
        forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed))
        .image(size=32, crop=forebay.Crop.NONE)
        .fields("label")
    )
    names = p.attributes().names["label"]
    flip = (forebay.HFlip(0.5),) if augment else ()
    return p.augment(*flip, forebay.Normalize(MEAN, STD)).map(ClassIndex(names))

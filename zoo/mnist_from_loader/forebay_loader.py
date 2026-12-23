"""MNIST from forebay: torchvision's dataset converted once with
`forebay.ingest.from_loader` (its images stored as they are, uint8 [1, 28, 28]),
then read by the tensor engine and normalised as PyTorch's example does."""

import numpy as np

import forebay
from forebay import writer

MEAN, STD = (0.1307,), (0.3081,)


class Arrays:
    """torchvision's (PIL image, label) pairs with the image as an array."""

    def __init__(self, source: object) -> None:
        self.source = source

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
        image, label = self.source[i]
        return np.asarray(image)[None], label


def convert(source: object, out: str) -> forebay.index.Indexed:
    """Write `source` (torchvision's MNIST without a transform) to `out`."""
    schema = {
        "image": writer.Tensor(forebay.DType.UINT8, (1, 28, 28)),
        "label": "int64",
    }
    return forebay.ingest.from_loader(
        out, Arrays(source), schema, names=["image", "label"], overwrite=True
    )


def pipeline(data: str, batch: int = 64, seed: int = 0) -> forebay.Pipeline:
    """The example's training batches: float32 [B, 1, 28, 28], normalised, and
    the labels."""
    plan = forebay.Plan(
        forebay.Dataset(data), global_batch_size=batch, seed=seed
    )
    return forebay.Pipeline(
        plan,
        forebay.Tensor("image", role=forebay.Role.IMAGE),
        forebay.Fields("label"),
    ).transform(forebay.Normalize(MEAN, STD))

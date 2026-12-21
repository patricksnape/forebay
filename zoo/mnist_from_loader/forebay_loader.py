"""MNIST from forebay: torchvision's dataset converted once with
`forebay.index.from_loader` (its images stored as PNG, losslessly), then read by
the image engine and normalised as PyTorch's example does."""

import forebay
from forebay import writer

MEAN, STD = (0.1307,), (0.3081,)


def convert(source: object, out: str) -> forebay.index.Indexed:
    """Write `source` (torchvision's MNIST without a transform: (PIL image,
    label) pairs) to `out`."""
    schema = {"image": writer.Image(), "label": "int64"}
    return forebay.index.from_loader(
        out, source, schema, names=["image", "label"], overwrite=True
    )


def pipeline(data: str, batch: int = 64, seed: int = 0) -> forebay.Pipeline:
    """The example's training batches: float32 [B, 1, 28, 28], normalised, and
    the labels."""
    plan = forebay.Plan(
        forebay.Dataset(data), global_batch_size=batch, seed=seed
    )
    return forebay.Pipeline(
        plan,
        forebay.Image(pixels=forebay.Pixels(channels=1)),
        forebay.Fields("label"),
    ).transform(forebay.Normalize(MEAN, STD))

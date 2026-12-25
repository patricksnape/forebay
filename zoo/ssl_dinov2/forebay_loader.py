"""DINOv2's two global crops, eight local crops and block masks, with forebay.

Each crop is an image source of its own on the one image column, with its own
random group. The image is read and decoded once per sample.
"""

from typing import Any

import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LOCAL = tuple(f"local{i}" for i in range(8))


def look(
    size: int, scale: tuple[float, float], blur: float, solarize: float = 0.0
) -> tuple[Any, ...]:
    """One crop's transforms: DINOv2's crop, flip and colour changes."""
    return (
        forebay.RandomResizedCrop(
            size, scale=scale, interpolation=forebay.Interpolation.BICUBIC
        ),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4, 0.2, 0.1, p=0.8),
        forebay.RandomGrayscale(0.2),
        forebay.GaussianBlur(9, sigma=(0.1, 2.0), p=blur),
        forebay.RandomSolarize(128, p=solarize),
        forebay.Normalize(MEAN, STD),
    )


def pipeline(uri: str, batch: int = 64, seed: int = 0) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri), global_batch_size=batch, seed=seed
    )
    return (
        forebay.Pipeline(
            plan,
            forebay.Image(name="global1"),
            forebay.Image(name="global2", random_group="global2"),
            *[forebay.Image(name=n, random_group=n) for n in LOCAL],
        )
        # The blur probabilities are the ones DINOv2 applies (see "Caveats").
        .transform(*look(224, (0.32, 1.0), blur=0.0), columns=["global1"])
        .transform(
            *look(224, (0.32, 1.0), blur=0.9, solarize=0.2),
            columns=["global2"],
        )
        .transform(*look(96, (0.05, 0.32), blur=0.5), columns=LOCAL)
        # 14 x 14 patches of 16 pixels.
        .block_masks(
            forebay.BlockMasks(
                (14, 14),
                ratio=(0.1, 0.5),
                p=0.5,
                columns=("global1", "global2"),
            )
        )
    )

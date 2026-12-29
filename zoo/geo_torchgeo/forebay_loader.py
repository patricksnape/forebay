"""Forebay pipeline for geo_torchgeo: 4-band uint16 TIFF + aligned land-cover mask.

Uses native `Patches`, `HFlip`, and `Normalize(..., scale=1.0)` (raw Sentinel-2 DN stats) with no
Python `.map` stage.
"""

import forebay

import reference as R


def pipeline(
    index_dir: str, batch_size: int = 16, seed: int = 0
) -> forebay.Pipeline:
    ds = forebay.Dataset(index_dir)
    plan = forebay.Plan(
        ds,
        global_batch_size=batch_size,
        seed=seed,
        units=forebay.Patches((R.CROP, R.CROP), per_row=1),
    )
    return forebay.Pipeline(
        plan,
        forebay.Image(
            "image",
            pixels=forebay.Pixels(channels=None, dtype=forebay.DType.UINT16),
        ),
        forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
    ).transform(
        forebay.HFlip(0.5),
        forebay.Normalize(R.MEAN, R.STD, scale=1.0),
    )

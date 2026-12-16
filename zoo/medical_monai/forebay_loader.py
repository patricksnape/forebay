"""MONAI's RandCropByPosNegLabeld patches from the spleen tutorial, loaded with
forebay.

Each volume gives 4 patches of 96^3 voxels, centred on foreground and background
equally often, with MONAI's ScaleIntensityRange(-57, 164, 0, 1) applied on the
GPU. The volumes store HU and were ingested with image_threshold=-57, which is
MONAI's image_threshold of 0 after the tutorial's scaling, so the background
centres follow MONAI's.
"""

import forebay


def pipeline(uri: str, batch: int = 4, seed: int = 0) -> forebay.Pipeline:
    return forebay.Pipeline(
        forebay.Plan(forebay.Dataset(uri), global_batch_size=batch, seed=seed)
    ).patches(
        size=(96, 96, 96),
        samples=4,
        pos=1.0,
        neg=1.0,
        intensity=(-57.0, 164.0, 0.0, 1.0),
    )

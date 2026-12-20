"""MONAI's RandCropByPosNegLabeld patches from the spleen tutorial, loaded with
forebay.

Each volume gives 4 patches of 96^3 voxels, centred on foreground and background
equally often, with MONAI's ScaleIntensityRange(-57, 164, 0, 1) applied on the
GPU. The volumes store HU and were ingested with image_threshold=-57, which is
MONAI's image_threshold of 0 after the tutorial's scaling, so the background
centres follow MONAI's.
"""

import forebay

#: 4 patches of 96^3 per volume, half centred on foreground (MONAI's pos=1, neg=1).
BOXES = forebay.Boxes(
    size=(96, 96, 96),
    per_row=4,
    centre=forebay.Foreground("label", fraction=0.5),
)
#: The CT volume scaled as ScaleIntensityRange(-57, 164, 0, 1), and its label
#: cut by the same boxes.
SOURCES = (
    forebay.Tensor(
        "image", role=forebay.Role.IMAGE, intensity=(-57.0, 164.0, 0.0, 1.0)
    ),
    forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"),
)


def pipeline(uri: str, batch: int = 4, seed: int = 0) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri), global_batch_size=batch, seed=seed, units=BOXES
    )
    return forebay.Pipeline(plan, *SOURCES)

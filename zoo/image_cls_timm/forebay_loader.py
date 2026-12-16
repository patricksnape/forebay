"""The timm ImageNet training input, loaded with forebay.

The image lane does timm's random resized crop and flip while decoding.
`.transform` runs RandAugment on the lane's uint8 crops, then Normalize and
RandomErasing in the fused kernels. `.mixup` mixes the batch and makes the soft
targets.
"""

import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# timm's rand-m9-mstd0.5 policy.
RA = forebay.RandAugment(m=9, mstd=0.5)
# Erasing fills with per-pixel noise, timm's re_mode="pixel".
ERASE = forebay.RandomErasing(
    0.25,
    scale=(0.02, 1 / 3),
    ratio=(0.3, 1 / 0.3),
    mode=forebay.EraseMode.PIXEL,
)


def pipeline(
    uri: str,
    batch: int = 256,
    num_classes: int = 1000,
    seed: int = 0,
    augment: bool = True,
    mixup: bool = True,
) -> forebay.Pipeline:
    p = (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(uri), global_batch_size=batch, seed=seed
            )
        )
        .image()
        .transform(
            forebay.RandomResizedCrop(224, scale=(0.08, 1.0)), forebay.HFlip()
        )
    )
    if not augment:
        return p
    p = p.transform(RA, forebay.Normalize(MEAN, STD), ERASE)
    if mixup:
        p = p.mixup(
            forebay.Mixup(
                mixup_alpha=0.8,
                cutmix_alpha=1.0,
                label_smoothing=0.1,
                num_classes=num_classes,
            )
        )
    return p

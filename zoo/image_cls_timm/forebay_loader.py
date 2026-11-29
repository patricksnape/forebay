"""forebay: the same input pipeline. The image lane does RandomResizedCrop (scale (0.08, 1), ratio
(3/4, 4/3)) + flip on decode; .augment runs RandAugment (m9, mstd 0.5) on the lane's uint8 crops,
then Normalize and RandomErasing(0.25, mode pixel) in the fused kernels; .mixup mixes the batch
and makes the soft targets."""
import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
RA = forebay.RandAugment(m=9, mstd=0.5)
ERASE = forebay.RandomErasing(0.25, scale=(0.02, 1 / 3), ratio=(0.3, 1 / 0.3), mode=forebay.EraseMode.PIXEL)


def pipeline(uri: str, batch: int = 256, num_classes: int = 1000, seed: int = 0, augment: bool = True,
             mixup: bool = True):
    p = forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed)).image(size=224, scale=(0.08, 1.0))
    if not augment:
        return p
    p = p.augment(RA, forebay.Normalize(MEAN, STD), ERASE)
    if mixup:
        p = p.mixup(forebay.Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=num_classes))
    return p

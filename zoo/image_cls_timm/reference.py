"""timm's ImageNet training input (timm.data.create_transform(224, is_training=True,
auto_augment='rand-m9-mstd0.5-inc1', re_prob=0.25, re_mode='pixel') + timm.data.Mixup(0.8, 1.0,
label_smoothing=0.1)), with timm's own classes, instrumented to record its random decisions:
which RandAugment ops ran with which magnitudes, which images were erased and how much, and the
Mixup lambdas. https://github.com/huggingface/pytorch-image-models/tree/43b549bfe9d680bc94284cfd0b611152d18e97d7/timm/data

Upstream (README.md links each line, and says where this differs):
https://github.com/huggingface/pytorch-image-models/tree/43b549bfe9d680bc94284cfd0b611152d18e97d7
"""
import random

import numpy as np
import timm.data.auto_augment as AA
from timm.data import Mixup, create_transform
from timm.data.random_erasing import RandomErasing


def _pillow_safe_posterize():
    """timm's PosterizeIncreasing reaches 0 bits at magnitude 10 (rand-m9-mstd0.5 clips N(9, 0.5)
    there ~2% of the time); Pillow >= 10 raises for 0 bits, killing the DataLoader. Older Pillow
    returned black: restore that (the canonical pipeline as it behaved when it was written)."""
    from PIL import Image

    orig = AA.posterize

    def posterize(img, bits_to_keep, **kw):
        if bits_to_keep < 1:
            return Image.new(img.mode, img.size)
        return orig(img, bits_to_keep, **kw)

    if getattr(AA.posterize, "__name__", "") != "posterize_safe":
        posterize.__name__ = "posterize_safe"
        AA.posterize = posterize
        for k in ("Posterize", "PosterizeIncreasing", "PosterizeOriginal"):
            AA.NAME_TO_OP[k] = posterize


def transform():
    _pillow_safe_posterize()
    return create_transform(224, is_training=True, auto_augment="rand-m9-mstd0.5-inc1", re_prob=0.25,
                            re_mode="pixel", interpolation="bicubic")


def loader(folder, batch, workers, prefetch, num_classes):
    """The training loader of timm's train.py at its defaults (create_loader): workers deliver uint8 batches, mixed
    by FastCollateMixup, and the PrefetchLoader normalises and erases them on the GPU; workers persist."""
    from timm.data import FastCollateMixup, create_loader
    from torchvision.datasets import ImageFolder

    _pillow_safe_posterize()
    mix = FastCollateMixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=num_classes)
    dl = create_loader(ImageFolder(folder), (3, 224, 224), batch, is_training=True, re_prob=0.25, re_mode="pixel",
                       auto_augment="rand-m9-mstd0.5-inc1", interpolation="bicubic", num_workers=workers,
                       collate_fn=mix, pin_memory=True)
    # (create_loader has no prefetch_factor: its DataLoader reads this when it starts its workers)
    dl.loader.prefetch_factor = prefetch
    return dl


def record_randaugment(images, seed=0):
    """Run timm's RandAugment (from the transform) on PIL images; returns [(op, applied, magnitude)]
    per call, in order."""
    tf = transform()
    ra = next(t for t in tf.transforms if isinstance(t, AA.RandAugment))
    log = []
    orig = AA.AugmentOp.__call__

    def rec(self, img):
        r = random.random()
        if self.prob < 1.0 and r > self.prob:
            log.append((self.name, False, None))
            return img
        mag = self.magnitude
        if self.magnitude_std > 0:
            mag = random.gauss(mag, self.magnitude_std)
        mag = max(0.0, min(mag, self.magnitude_max or 10.0))
        log.append((self.name, True, mag))
        args = self.level_fn(mag, self.hparams) if self.level_fn is not None else tuple()
        if self.name == "PosterizeIncreasing" and args[0] == 0:
            return img  # (Pillow >= 10 rejects 0 bits; the decision is what is recorded)
        return self.aug_fn(img, *args, **self.kwargs)

    random.seed(seed)
    np.random.seed(seed)
    AA.AugmentOp.__call__ = rec
    try:
        for im in images:
            ra(im)
    finally:
        AA.AugmentOp.__call__ = orig
    return log


def record_erasing(n, h=224, w=224, seed=0):
    """timm RandomErasing(0.25, mode pixel) on n zero images: per image the erased area share."""
    import torch

    random.seed(seed)
    re = RandomErasing(0.25, mode="pixel", device="cpu")
    out = []
    for _ in range(n):
        x = torch.zeros(3, h, w)
        re(x)
        out.append(float((x != 0).any(0).float().mean()))
    return np.asarray(out)


def record_mixup(steps, seed=0):
    """timm Mixup(0.8, 1.0) batch-mode draws: (lam, use_cutmix) per step."""
    np.random.seed(seed)
    m = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=1000)
    return [m._params_per_batch() for _ in range(steps)]

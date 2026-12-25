"""DINOv2's training loader, run as it is: the crops, masks and collate of facebookresearch/dinov2 with the defaults of
dinov2/configs/ssl_default_config.yaml, imported from a clone (Apache-2.0) at DINOV2_DIR.

    git clone https://github.com/facebookresearch/dinov2 DINOV2_DIR
    git -C DINOV2_DIR checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8

Upstream (README.md links each line, and says where this differs):
https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8
"""
import functools
import sys

GLOBAL, LOCAL, LOCALS, PATCH = 224, 96, 8, 16  # crop sizes, number of local crops, patch size
GLOBAL_SCALE, LOCAL_SCALE = (0.32, 1.0), (0.05, 0.32)
MASK_RATIO, MASK_P = (0.1, 0.5), 0.5
GRID = GLOBAL // PATCH


def use(clone):
    """Make the clone's `dinov2` package importable."""
    if clone not in sys.path:
        sys.path.insert(0, clone)


def augmentation():
    """The transform of one image: two global crops and eight local ones."""
    from dinov2.data import DataAugmentationDINO

    return DataAugmentationDINO(GLOBAL_SCALE, LOCAL_SCALE, LOCALS, global_crops_size=GLOBAL, local_crops_size=LOCAL)


def mask_generator():
    """As dinov2/train/train.py builds it."""
    from dinov2.data import MaskingGenerator

    return MaskingGenerator(input_size=(GRID, GRID), max_num_patches=0.5 * GLOBAL // PATCH * GLOBAL // PATCH)


def collate(dtype):
    from dinov2.data import collate_data_and_cast

    return functools.partial(collate_data_and_cast, mask_ratio_tuple=MASK_RATIO, mask_probability=MASK_P,
                             n_tokens=GRID * GRID, mask_generator=mask_generator(), dtype=dtype)


def loader(folder, batch, workers, prefetch, dtype):
    """Upstream's loader over an image folder; upstream's ImageNet class needs that dataset's full file lists."""
    import torch
    from dinov2.data import SamplerType, make_data_loader
    from torchvision.datasets import ImageFolder

    ds = ImageFolder(folder, augmentation(), target_transform=lambda _: ())
    dl = make_data_loader(dataset=ds, batch_size=batch, num_workers=workers, shuffle=True, seed=0,
                          sampler_type=SamplerType.SHARDED_INFINITE, drop_last=True, collate_fn=collate(dtype))
    if prefetch == dl.prefetch_factor:
        return dl
    return torch.utils.data.DataLoader(ds, sampler=dl.sampler, batch_size=batch, num_workers=workers, pin_memory=True,
                                       drop_last=True, collate_fn=dl.collate_fn, prefetch_factor=prefetch)

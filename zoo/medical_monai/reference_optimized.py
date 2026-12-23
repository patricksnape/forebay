"""The spleen patches as MONAI's own fast training recipe loads them (its fast_training_tutorial.ipynb and fast model
training guide): the foreground / background voxel lists cached with the volumes, which sit on the GPU without
metadata, and a ThreadDataLoader without workers, so that the crops are made on the GPU."""


def transforms(size=(96, 96, 96), crops=4):
    from monai.transforms import (Compose, EnsureChannelFirstd, EnsureTyped, FgBgToIndicesd, LoadImaged,
                                  RandCropByPosNegLabeld, ScaleIntensityRanged, SpatialPadd)

    keys = ["image", "label"]
    return Compose([LoadImaged(keys=keys), EnsureChannelFirstd(keys=keys),
                    ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164, b_min=0.0, b_max=1.0, clip=True),
                    FgBgToIndicesd(keys="label", fg_postfix="_fg", bg_postfix="_bg", image_key="image"),
                    EnsureTyped(keys=keys, device="cuda:0", track_meta=False),
                    RandCropByPosNegLabeld(keys=keys, label_key="label", spatial_size=size, pos=1, neg=1,
                                           num_samples=crops, allow_smaller=True, fg_indices_key="label_fg",
                                           bg_indices_key="label_bg"),
                    SpatialPadd(keys=keys, spatial_size=size)])


def loader(files, volumes_per_batch):
    from monai.data import CacheDataset, ThreadDataLoader, set_track_meta

    set_track_meta(True)  # (LoadImaged and the caching need it, the random transforms do not)
    ds = CacheDataset(files, transforms(), cache_rate=1.0, num_workers=4, progress=False, copy_cache=False)
    set_track_meta(False)
    try:
        while True:
            for b in ThreadDataLoader(ds, batch_size=volumes_per_batch, shuffle=True, num_workers=0):
                yield b["image"], b["label"]
    finally:
        set_track_meta(True)

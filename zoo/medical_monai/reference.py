"""MONAI RandCropByPosNegLabeld centre sampling, with MONAI's own functions: map_binary_to_indices
(fg = label > 0; bg = label == 0 and image > image_threshold) and
generate_pos_neg_label_crop_centers (class by pos / (pos + neg), a uniform voxel of it, centre
corrected so the crop fits). The MSD spleen tutorial: ScaleIntensityRanged(-57, 164, 0, 1, clip),
RandCropByPosNegLabeld(spatial_size 96^3, pos 1, neg 1, num_samples 4, image_threshold 0).
https://github.com/Project-MONAI/MONAI/blob/a85d75e11cdd9c6d6d13500dc7f3960dd07dd7d3/monai/transforms/utils.py

Upstream (README.md links each line, and says where this differs):
https://github.com/Project-MONAI/tutorials/tree/6479351b47857b95d120a6ab6f204f27b095ccf5
"""
import nibabel as nib
import numpy as np
from monai.transforms.utils import generate_pos_neg_label_crop_centers, map_binary_to_indices


def load(case):
    img = np.asarray(nib.load(case[0]).dataobj, np.float32)
    lab = np.asarray(nib.load(case[1]).dataobj)
    return img, lab


def scale(img, a=-57.0, b=164.0):
    return np.clip((img - a) / (b - a), 0.0, 1.0)


def centres(img, lab, size=(96, 96, 96), n=4, pos=1.0, neg=1.0, threshold=0.0, seed=0, draws=100):
    """`draws` x `n` crop centres (voxel coordinates) for one case, the tutorial's way."""
    s = scale(img)[None]
    fg, bg = map_binary_to_indices(lab[None], s, threshold)
    rs = np.random.RandomState(seed)
    out = []
    for _ in range(draws):
        out.extend(generate_pos_neg_label_crop_centers(size, n, pos / (pos + neg), lab.shape, fg, bg, rs,
                                                       allow_smaller=True))
    return np.asarray(out, np.int64)


def transforms(size=(96, 96, 96), crops=4):
    """The tutorial's training transforms without its resampling (Spacingd, Orientationd) and foreground crop, which
    forebay's volumes were not ingested with either."""
    from monai.transforms import (Compose, EnsureChannelFirstd, LoadImaged, RandCropByPosNegLabeld,
                                  ScaleIntensityRanged, SpatialPadd)

    keys = ["image", "label"]
    return Compose([LoadImaged(keys=keys), EnsureChannelFirstd(keys=keys),
                    ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164, b_min=0.0, b_max=1.0, clip=True),
                    RandCropByPosNegLabeld(keys=keys, label_key="label", spatial_size=size, pos=1, neg=1,
                                           num_samples=crops, image_key="image", image_threshold=0, allow_smaller=True),
                    # (a case 95 slices deep: cropped smaller, then zero-padded as forebay's pad_value 0 does, so
                    # batches collate)
                    SpatialPadd(keys=keys, spatial_size=size)])

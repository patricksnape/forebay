"""MONAI RandCropByPosNegLabeld centre sampling, with MONAI's own functions: map_binary_to_indices
(fg = label > 0; bg = label == 0 and image > image_threshold) and
generate_pos_neg_label_crop_centers (class by pos / (pos + neg), a uniform voxel of it, centre
corrected so the crop fits). The MSD spleen tutorial: ScaleIntensityRanged(-57, 164, 0, 1, clip),
RandCropByPosNegLabeld(spatial_size 96^3, pos 1, neg 1, num_samples 4, image_threshold 0).
https://github.com/Project-MONAI/MONAI/blob/dev/monai/transforms/utils.py"""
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

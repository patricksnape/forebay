"""Optimized PyTorch loader for geo_torchgeo: reads uint16 directly, crops/flips/normalizes on GPU."""

import glob
import os

import numpy as np
import tifffile
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import reference as R


class FastGeoDataset(Dataset):
    def __init__(self, raw_dir: str):
        self.images = sorted(glob.glob(os.path.join(raw_dir, "images", "*.tif")))
        self.masks = sorted(glob.glob(os.path.join(raw_dir, "masks", "*.png")))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = tifffile.imread(self.images[idx])  # [H, W, 4] uint16
        msk = np.asarray(Image.open(self.masks[idx]), dtype=np.uint8)
        h, w = img.shape[:2]
        y0 = int(np.random.randint(0, h - R.CROP + 1))
        x0 = int(np.random.randint(0, w - R.CROP + 1))
        img = np.ascontiguousarray(img[y0 : y0 + R.CROP, x0 : x0 + R.CROP].transpose(2, 0, 1))
        msk = np.ascontiguousarray(msk[y0 : y0 + R.CROP, x0 : x0 + R.CROP])
        return torch.from_numpy(img), torch.from_numpy(msk)


def loader(raw_dir: str, batch_size: int = 16, workers: int = 4, prefetch: int = 2):
    dl = DataLoader(
        FastGeoDataset(raw_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )
    mean = torch.tensor(R.MEAN, device="cuda", dtype=torch.float32).view(1, 4, 1, 1)
    std = torch.tensor(R.STD, device="cuda", dtype=torch.float32).view(1, 4, 1, 1)
    while True:
        for img, msk in dl:
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True)
            flip = torch.rand(img.shape[0], device="cuda") < 0.5
            if flip.any():
                img[flip] = img[flip].flip(-1)
                msk[flip] = msk[flip].flip(-1)
            yield (img - mean) / std, msk

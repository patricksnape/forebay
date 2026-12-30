"""Reference TorchGeo-style loader: 4-band uint16 GeoTIFF + uint8 land-cover mask, random crop + HFlip + normalize.

Models microsoft/torchgeo at commit eca22d8c75f60429e90cde1d35a985a404a5b17d."""

import glob
import os

import numpy as np
import tifffile
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MEAN = (1300.0, 1500.0, 1200.0, 2600.0)
STD = (800.0, 700.0, 700.0, 1400.0)
CROP = 256


class GeoChipDataset(Dataset):
    def __init__(self, raw_dir: str, seed: int = 0):
        self.images = sorted(glob.glob(os.path.join(raw_dir, "images", "*.tif")))
        self.masks = sorted(glob.glob(os.path.join(raw_dir, "masks", "*.png")))
        assert len(self.images) == len(self.masks) and self.images
        self.mean = np.asarray(MEAN, dtype=np.float32)[:, None, None]
        self.std = np.asarray(STD, dtype=np.float32)[:, None, None]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = tifffile.imread(self.images[idx])  # [H, W, 4] uint16
        msk = np.asarray(Image.open(self.masks[idx]), dtype=np.uint8)  # [H, W]
        h, w = img.shape[:2]
        y0 = int(np.random.randint(0, h - CROP + 1))
        x0 = int(np.random.randint(0, w - CROP + 1))
        img = img[y0 : y0 + CROP, x0 : x0 + CROP]
        msk = msk[y0 : y0 + CROP, x0 : x0 + CROP]
        if np.random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            msk = np.ascontiguousarray(msk[:, ::-1])
        img_f = (img.transpose(2, 0, 1).astype(np.float32) - self.mean) / self.std
        return {"image": torch.from_numpy(img_f), "mask": torch.from_numpy(msk.copy())}


def loader(raw_dir: str, batch_size: int = 16, workers: int = 4, prefetch: int = 2) -> DataLoader:
    return DataLoader(
        GeoChipDataset(raw_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )

"""Reference Aurora/WeatherBench-style Zarr loader: reads temporal windows [W, C, H, W] from Zarr v3.

Models google-research/weatherbench2 at commit 87a0abd2c86cf54471757d9b23e1a53a282f2861."""

import os

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader, Dataset

WIN = 3  # 2 history frames + 1 target frame (Aurora-style)


class WeatherZarrDataset(Dataset):
    def __init__(self, store_path: str):
        self.store_path = store_path
        self._arr = None
        arr = zarr.open_array(store_path, mode="r")
        self.t, self.c, self.h, self.w = arr.shape
        self.starts = list(range(0, self.t - WIN + 1))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int):
        if self._arr is None:
            self._arr = zarr.open_array(self.store_path, mode="r")
        t0 = self.starts[idx]
        x = np.asarray(self._arr[t0 : t0 + WIN], dtype=np.float32)  # [WIN, C, H, W]
        return torch.from_numpy(x)


def loader(store_path: str, batch_size: int = 8, workers: int = 4, prefetch: int = 2) -> DataLoader:
    return DataLoader(
        WeatherZarrDataset(store_path),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )

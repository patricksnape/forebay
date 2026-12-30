"""Reference Pointcept-style PLY point-cloud loader: ragged XYZ + intensity, concatenated with offsets.

Models Pointcept/Pointcept at commit 77f87abe69bf098ebccf3e9b08400963954af6ac."""

import glob
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def read_ply(path: str):
    with open(path, "rb") as f:
        while True:
            line = f.readline().decode("ascii")
            if line.startswith("element vertex "):
                n = int(line.split()[2])
            if line.strip() == "end_header":
                break
        data = np.fromfile(f, dtype="<f4", count=n * 4).reshape(n, 4)
    return data[:, :3].copy(), data[:, 3].copy()


def collate_pointcept(items):
    pts = np.concatenate([x[0] for x in items], axis=0)
    inten = np.concatenate([x[1] for x in items], axis=0)
    offs = np.cumsum([0] + [x[0].shape[0] for x in items], dtype=np.int64)
    return torch.from_numpy(pts), torch.from_numpy(inten), torch.from_numpy(offs)


class PlyDataset(Dataset):
    def __init__(self, raw_dir: str):
        self.paths = sorted(glob.glob(os.path.join(raw_dir, "*.ply")))
        assert self.paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        return read_ply(self.paths[idx])


def loader(raw_dir: str, batch_size: int = 16, workers: int = 4, prefetch: int = 2) -> DataLoader:
    return DataLoader(
        PlyDataset(raw_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        collate_fn=collate_pointcept,
        drop_last=True,
    )

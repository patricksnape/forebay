"""Optimized PyTorch loader for pc_pointcept: pre-allocated numpy buffer collate."""

import glob
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class FastPlyDataset(Dataset):
    def __init__(self, raw_dir: str):
        self.paths = sorted(glob.glob(os.path.join(raw_dir, "*.ply")))
        self.hdr_lens = []
        self.counts = []
        for p in self.paths:
            with open(p, "rb") as f:
                n = 0
                while True:
                    line = f.readline()
                    if line.startswith(b"element vertex "):
                        n = int(line.split()[2])
                    if line.strip() == b"end_header":
                        self.hdr_lens.append(f.tell())
                        self.counts.append(n)
                        break

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        raw = np.fromfile(self.paths[idx], dtype="<f4", offset=self.hdr_lens[idx]).reshape(-1, 4)
        return raw


def collate_fast(items):
    cat = np.concatenate(items, axis=0)
    offs = np.cumsum([0] + [x.shape[0] for x in items], dtype=np.int64)
    return torch.from_numpy(cat[:, :3].copy()), torch.from_numpy(cat[:, 3].copy()), torch.from_numpy(offs)


def loader(raw_dir: str, batch_size: int = 16, workers: int = 4, prefetch: int = 2):
    dl = DataLoader(
        FastPlyDataset(raw_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        collate_fn=collate_fast,
        drop_last=True,
    )
    while True:
        for pts, inten, offs in dl:
            yield pts.cuda(non_blocking=True), inten.cuda(non_blocking=True), offs.cuda(non_blocking=True)

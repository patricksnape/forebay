"""Reference SAM2-style video + masklet loader (PyAV decode + numpy mask slice + prompt point sampling).

Models facebookresearch/sam2 at commit 2b90b9f5ceec907a1c18123530e92e794ad901a4."""

import glob
import os

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

T_CLIP = 8
SIZE = 256


class Sam2ClipDataset(Dataset):
    def __init__(self, data_dir: str):
        self.vids = sorted(glob.glob(os.path.join(data_dir, "videos", "*.mp4")))
        self.msks = sorted(glob.glob(os.path.join(data_dir, "masks", "*.npy")))
        assert len(self.vids) == len(self.msks) and self.vids

    def __len__(self) -> int:
        return len(self.vids)

    def __getitem__(self, idx: int):
        c = av.open(self.vids[idx])
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        c.close()
        t0 = int(np.random.randint(0, len(frames) - T_CLIP + 1))
        vid = np.stack(frames[t0 : t0 + T_CLIP], axis=0).transpose(0, 3, 1, 2)  # [T, 3, H, W] uint8
        msk = np.load(self.msks[idx])[t0 : t0 + T_CLIP]  # [T, H, W] uint8
        if np.random.random() < 0.5:
            vid = np.ascontiguousarray(vid[:, :, :, ::-1])
            msk = np.ascontiguousarray(msk[:, :, ::-1])
        # Sample one foreground prompt point per frame (SAM2 click prompt)
        pts = np.zeros((T_CLIP, 1, 2), dtype=np.float32)
        for t in range(T_CLIP):
            ys, xs = np.nonzero(msk[t])
            if len(xs) > 0:
                k = int(np.random.randint(0, len(xs)))
                pts[t, 0] = (float(xs[k]), float(ys[k]))
        return torch.from_numpy(vid), torch.from_numpy(msk.copy()), torch.from_numpy(pts)


def loader(data_dir: str, batch_size: int = 4, workers: int = 4, prefetch: int = 2) -> DataLoader:
    return DataLoader(
        Sam2ClipDataset(data_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )

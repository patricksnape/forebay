"""Reference CoTracker3-style loader: video clip + [T, N, 2] point trajectories + [T, N] visibility.

Models facebookresearch/co-tracker at commit 82e02e8029753ad4ef13cf06be7f4fc5facdda4d."""

import glob
import os

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

T_CLIP = 12
SIZE = 256


class TrackClipDataset(Dataset):
    def __init__(self, data_dir: str):
        self.vids = sorted(glob.glob(os.path.join(data_dir, "videos", "*.mp4")))
        self.trks = sorted(glob.glob(os.path.join(data_dir, "tracks", "*.npz")))
        assert len(self.vids) == len(self.trks) and self.vids

    def __len__(self) -> int:
        return len(self.vids)

    def __getitem__(self, idx: int):
        c = av.open(self.vids[idx])
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        c.close()
        z = np.load(self.trks[idx])
        tracks, vis = z["tracks"], z["vis"]
        t0 = int(np.random.randint(0, len(frames) - T_CLIP + 1))
        vid = np.stack(frames[t0 : t0 + T_CLIP], axis=0).transpose(0, 3, 1, 2)
        tr = tracks[t0 : t0 + T_CLIP].copy()
        vs = vis[t0 : t0 + T_CLIP].copy()
        if np.random.random() < 0.5:
            vid = np.ascontiguousarray(vid[:, :, :, ::-1])
            tr[:, :, 0] = (SIZE - 1) - tr[:, :, 0]
        return torch.from_numpy(vid), torch.from_numpy(tr), torch.from_numpy(vs)


def loader(data_dir: str, batch_size: int = 4, workers: int = 4, prefetch: int = 2) -> DataLoader:
    return DataLoader(
        TrackClipDataset(data_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )

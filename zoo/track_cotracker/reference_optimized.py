"""Optimized PyTorch loader for track_cotracker: seek with PyAV + cached npz + GPU flip."""

import glob
import os

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import reference as R


class FastTrackDataset(Dataset):
    def __init__(self, data_dir: str):
        self.vids = sorted(glob.glob(os.path.join(data_dir, "videos", "*.mp4")))
        self.trks = sorted(glob.glob(os.path.join(data_dir, "tracks", "*.npz")))
        self._cache = [dict(np.load(p)) for p in self.trks]

    def __len__(self) -> int:
        return len(self.vids)

    def __getitem__(self, idx: int):
        z = self._cache[idx]
        t0 = int(np.random.randint(0, z["tracks"].shape[0] - R.T_CLIP + 1))
        c = av.open(self.vids[idx])
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        pts_target = int(t0 / float(s.average_rate) / float(s.time_base))
        c.seek(pts_target, stream=s)
        buf = []
        for f in c.decode(video=0):
            fi = round(float(f.pts * s.time_base) * float(s.average_rate))
            if fi < t0:
                continue
            buf.append(f.to_ndarray(format="rgb24"))
            if len(buf) == R.T_CLIP:
                break
        c.close()
        vid = np.stack(buf, axis=0).transpose(0, 3, 1, 2)
        return (
            torch.from_numpy(vid),
            torch.from_numpy(z["tracks"][t0 : t0 + R.T_CLIP].copy()),
            torch.from_numpy(z["vis"][t0 : t0 + R.T_CLIP].copy()),
        )


def loader(data_dir: str, batch_size: int = 4, workers: int = 4, prefetch: int = 2):
    dl = DataLoader(
        FastTrackDataset(data_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )
    while True:
        for vid, tr, vs in dl:
            vid = vid.cuda(non_blocking=True)
            tr = tr.cuda(non_blocking=True)
            vs = vs.cuda(non_blocking=True)
            flip = torch.rand(vid.shape[0], device="cuda") < 0.5
            if flip.any():
                vid[flip] = vid[flip].flip(-1)
                tr[flip, :, :, 0] = (R.SIZE - 1) - tr[flip, :, :, 0]
            yield vid, tr, vs

"""Optimized PyTorch loader for video_sam2: seeks to keyframe/window with PyAV + GPU flip."""

import glob
import os

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import reference as R


class FastSam2Dataset(Dataset):
    def __init__(self, data_dir: str):
        self.vids = sorted(glob.glob(os.path.join(data_dir, "videos", "*.mp4")))
        self.msks = sorted(glob.glob(os.path.join(data_dir, "masks", "*.npy")))

    def __len__(self) -> int:
        return len(self.vids)

    def __getitem__(self, idx: int):
        msk_all = np.load(self.msks[idx], mmap_mode="r")
        t0 = int(np.random.randint(0, msk_all.shape[0] - R.T_CLIP + 1))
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
        msk = np.array(msk_all[t0 : t0 + R.T_CLIP], copy=True)
        return torch.from_numpy(vid), torch.from_numpy(msk)


def loader(data_dir: str, batch_size: int = 4, workers: int = 4, prefetch: int = 2):
    dl = DataLoader(
        FastSam2Dataset(data_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )
    while True:
        for vid, msk in dl:
            vid = vid.cuda(non_blocking=True)
            msk = msk.cuda(non_blocking=True)
            flip = torch.rand(vid.shape[0], device="cuda") < 0.5
            if flip.any():
                vid[flip] = vid[flip].flip(-1)
                msk[flip] = msk[flip].flip(-1)
            # Fast GPU foreground prompt point per frame (center of mass)
            ys = torch.arange(msk.shape[-2], device="cuda", dtype=torch.float32).view(1, 1, -1, 1)
            xs = torch.arange(msk.shape[-1], device="cuda", dtype=torch.float32).view(1, 1, 1, -1)
            mf = msk.float()
            den = mf.sum(dim=(-2, -1)).clamp_min(1.0)
            px = (mf * xs).sum(dim=(-2, -1)) / den
            py = (mf * ys).sum(dim=(-2, -1)) / den
            pts = torch.stack([px, py], dim=-1).unsqueeze(2)
            yield vid, msk, pts

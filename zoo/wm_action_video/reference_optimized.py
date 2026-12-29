"""Optimized PyTorch loader for wm_action_video: PyAV seek per clip window + cached actions."""

import glob
import os

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import reference as R


class FastWorldModelDataset(Dataset):
    def __init__(self, data_dir: str):
        self.vids = sorted(glob.glob(os.path.join(data_dir, "videos", "*.mp4")))
        meta = np.load(os.path.join(data_dir, "actions.npz"))
        self.actions = meta["action"]
        self.states = meta["state"]
        self.ep_len = self.actions.shape[1]
        self.samples = [(ep, t) for ep in range(len(self.vids)) for t in range(self.ep_len)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        ep, t = self.samples[idx]
        f_idx = [int(np.clip(t + round(dt * R.FPS), 0, self.ep_len - 1)) for dt in R.FRAME_OFFSETS]
        f_min, f_max = min(f_idx), max(f_idx)
        c = av.open(self.vids[ep])
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        c.seek(int(f_min / float(s.average_rate) / float(s.time_base)), stream=s)
        grab = {}
        for f in c.decode(video=0):
            fi = round(float(f.pts * s.time_base) * float(s.average_rate))
            if fi in f_idx:
                grab[fi] = f.to_ndarray(format="rgb24")
            if fi >= f_max:
                break
        c.close()
        vid = np.stack([grab[k] for k in f_idx], axis=0).transpose(0, 3, 1, 2)
        a_idx = [int(np.clip(t + d, 0, self.ep_len - 1)) for d in R.ACTION_DELTAS]
        act = self.actions[ep, a_idx]
        st = self.states[ep, t]
        return torch.from_numpy(vid), torch.from_numpy(act), torch.from_numpy(st)


def loader(data_dir: str, batch_size: int = 16, workers: int = 4, prefetch: int = 2):
    dl = DataLoader(
        FastWorldModelDataset(data_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )
    while True:
        for vid, act, st in dl:
            yield vid.cuda(non_blocking=True), act.cuda(non_blocking=True), st.cuda(non_blocking=True)

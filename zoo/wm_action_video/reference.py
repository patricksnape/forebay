"""Reference NWM/Cosmos-style action-conditioned world-model loader: context frames + future goal frame + action chunk.

Models facebookresearch/nwm at commit 3f6cd8e70d6f2d1e2b9684acff510710135f0f41."""

import glob
import os

import av
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Context: t-3, t-2, t-1, t  |  Future goal: t + 8
FRAME_OFFSETS = [-0.3, -0.2, -0.1, 0.0, 0.8]
ACTION_DELTAS = [0, 1, 2, 3, 4, 5, 6, 7]
FPS = 10
SIZE = 256


class WorldModelDataset(Dataset):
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
        c = av.open(self.vids[ep])
        all_f = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        c.close()
        n = len(all_f)
        f_idx = [int(np.clip(t + round(dt * FPS), 0, n - 1)) for dt in FRAME_OFFSETS]
        vid = np.stack([all_f[k] for k in f_idx], axis=0).transpose(0, 3, 1, 2)
        a_idx = [int(np.clip(t + d, 0, self.ep_len - 1)) for d in ACTION_DELTAS]
        act = self.actions[ep, a_idx]
        st = self.states[ep, t]
        return torch.from_numpy(vid), torch.from_numpy(act), torch.from_numpy(st)


def loader(data_dir: str, batch_size: int = 16, workers: int = 4, prefetch: int = 2) -> DataLoader:
    return DataLoader(
        WorldModelDataset(data_dir),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )

"""Precomputed-tensor loaders: each yields {"latent": bf16 [B,16,21,60,104], "text": bf16 [B,512,4096]}."""
from __future__ import annotations

import glob
import itertools

from .images import _dl, _forever

SHAPES = {"latent": (16, 21, 60, 104), "text": (512, 4096)}


def _from_bytes(raw: dict):
    import torch

    return {k: torch.frombuffer(bytearray(raw[k]), dtype=torch.bfloat16).view(SHAPES[k]) for k in SHAPES}


def safetensors_files(root: str, batch: int = 8, workers: int = 6, n: int = 0):
    """One safetensors file per sample (musubi-tuner / finetrainers latent caches) + DataLoader."""
    from safetensors.torch import load_file
    from torch.utils.data import Dataset

    files = sorted(glob.glob(f"{root}/*.safetensors"))[: n or None]

    class DS(Dataset):
        def __len__(self):
            return len(files)

        def __getitem__(self, i):
            return load_file(files[i])

    dl = _dl(DS(), batch, workers)
    return _forever(lambda e: dl)


def mds(local: str, batch: int = 8, workers: int = 6):
    from streaming import StreamingDataset

    class DS(StreamingDataset):
        def __getitem__(self, i):
            return _from_bytes(super().__getitem__(i))

    dl = _dl(DS(local=local, shuffle=True, batch_size=batch), batch, workers, shuffle=False)
    return _forever(lambda e: dl)


def _stack(samples):
    import torch

    return {k: torch.stack([s[k] for s in samples]) for k in SHAPES}


def wds(pattern: str, batch: int = 8, workers: int = 6, buffer: int = 64):
    import webdataset as wd

    ds = (wd.WebDataset(pattern, resampled=True, nodesplitter=wd.split_by_node).shuffle(buffer)
          .map(lambda s: _from_bytes({k: s[k] for k in SHAPES}))
          .batched(batch, collation_fn=_stack, partial=False))
    return iter(wd.WebLoader(ds, batch_size=None, num_workers=workers, pin_memory=True,
                             persistent_workers=True, prefetch_factor=2))

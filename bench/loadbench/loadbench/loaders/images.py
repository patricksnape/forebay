"""Image classification loaders (ImageNet-style): every loader yields (uint8 [B,3,224,224], int64 [B]).

Augmentation is the same for all: RandomResizedCrop(224, scale=(0.08, 1)) + horizontal flip, from the
original JPEG bytes. `timm` is the exception: timm's own default training loader, as a SOTA baseline.
"""
from __future__ import annotations

import io
import itertools


def _forever(make_epoch):
    for e in itertools.count():
        yield from make_epoch(e)


def _tf():
    import torch
    from torchvision.transforms import v2

    return v2.Compose([v2.RandomResizedCrop(224, scale=(0.08, 1.0), antialias=True),
                       v2.RandomHorizontalFlip(), v2.PILToTensor(), v2.ToDtype(torch.uint8)])


def _dl(ds, batch, workers, shuffle=True, prefetch=2):
    from torch.utils.data import DataLoader

    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      persistent_workers=workers > 0, drop_last=True,
                      prefetch_factor=prefetch if workers > 0 else None)


def one_batch(batch: int = 256):
    """One random batch on the GPU, forever: a training step's rate without a loader."""
    import torch

    x = torch.randint(0, 256, (batch, 3, 224, 224), dtype=torch.uint8, device="cuda")
    y = torch.randint(0, 100, (batch,), device="cuda")
    while True:
        yield x, y


def torch_folder(root: str, batch: int = 256, workers: int = 6, repeat: int = 1):
    """torchvision ImageFolder (PIL decode) + DataLoader: the common baseline. An epoch is `repeat` passes over the
    images: a DataLoader's queue drains at the end of each epoch, which a small dataset pays more often."""
    from torchvision.datasets import ImageFolder

    ds = ImageFolder(root, transform=_tf())
    ds.samples = ds.samples * repeat
    dl = _dl(ds, batch, workers)
    return _forever(lambda e: dl)


def timm(root: str, batch: int = 256, workers: int = 6):
    """timm's default training loader (create_loader with its prefetcher), as timm train.py uses it."""
    from timm.data import create_dataset, create_loader

    ds = create_dataset("", root=root, split="", is_training=True)
    dl = create_loader(ds, input_size=(3, 224, 224), batch_size=batch, is_training=True, use_prefetcher=True,
                       num_workers=workers, pin_memory=True, persistent_workers=True)
    return _forever(lambda e: dl)


class _JpegBytes:
    """Decode + augment (jpeg bytes, label) records."""

    def __init__(self):
        self.tf = _tf()

    def __call__(self, jpeg: bytes, label: int):
        from PIL import Image

        return self.tf(Image.open(io.BytesIO(jpeg)).convert("RGB")), label


def mds(local: str, batch: int = 256, workers: int = 6, shuffle_algo: str = "py1e", remote: str | None = None,
        repeat: int = 1):
    """MosaicML Streaming (MDS shards of the original JPEG bytes) + DataLoader. With `remote`
    (s3://...), shards are downloaded into `local` (a cache dir) as they are needed. An epoch is `repeat` passes over the samples."""
    from streaming import StreamingDataset

    dec = _JpegBytes()

    class DS(StreamingDataset):
        def __getitem__(self, i):
            s = super().__getitem__(i)
            return dec(s["jpeg"], s["label"])

    ds = DS(local=local, remote=remote, shuffle=True, shuffle_algo=shuffle_algo, batch_size=batch)
    if repeat > 1:
        ds = DS(local=local, remote=remote, shuffle=True, shuffle_algo=shuffle_algo, batch_size=batch,
                epoch_size=repeat * ds.num_samples)
    dl = _dl(ds, batch, workers, shuffle=False)
    return _forever(lambda e: dl)


def wds(pattern: str, batch: int = 256, workers: int = 6, buffer: int = 1000):
    """WebDataset tar shards (shard shuffle + sample buffer) + WebLoader."""
    import webdataset as wd

    dec = _JpegBytes()
    ds = (wd.WebDataset(pattern, shardshuffle=100, nodesplitter=wd.split_by_node, resampled=True)
          .shuffle(buffer).to_tuple("jpg", "cls").map(lambda s: dec(s[0], int(s[1])))
          .batched(batch, partial=False))
    dl = wd.WebLoader(ds, batch_size=None, num_workers=workers, pin_memory=True, persistent_workers=True,
                      prefetch_factor=2)
    return iter(dl)

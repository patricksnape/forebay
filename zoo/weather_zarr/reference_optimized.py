"""Optimized PyTorch loader for weather_zarr: direct Zstd chunk reads + per-worker LRU chunk cache."""

import os
from collections import OrderedDict

import numpy as np
import torch
import zarr
import zstandard
from torch.utils.data import DataLoader, Dataset

import reference as R


class FastWeatherZarrDataset(Dataset):
    """Bypass Zarr v3's async codec wrapper with direct chunk file reads, Zstd decompression,
    and a bounded per-worker LRU cache of decompressed chunks (8.3 MB each for 4x8x181x360)."""

    def __init__(self, store_path: str, cache_chunks: int = 16):
        self.store_path = store_path
        self.cache_chunks = cache_chunks
        arr = zarr.open_array(store_path, mode="r")
        self.t, self.c, self.h, self.w = arr.shape
        self.chunk_t = arr.chunks[0]
        self.n = self.t - R.WIN + 1
        self._chunk_shape = (self.chunk_t, self.c, self.h, self.w)
        self._chunk_bytes = self.chunk_t * self.c * self.h * self.w * 4
        self._dctx = None
        self._cache: OrderedDict[int, np.ndarray] | None = None

    def __len__(self) -> int:
        return self.n

    def _get_chunk(self, ci: int) -> np.ndarray:
        if self._cache is None:
            self._cache = OrderedDict()
            self._dctx = zstandard.ZstdDecompressor()
        cached = self._cache.get(ci)
        if cached is not None:
            self._cache.move_to_end(ci)
            return cached
        path = os.path.join(self.store_path, "c", str(ci), "0", "0", "0")
        with open(path, "rb") as f:
            raw = self._dctx.decompress(f.read(), max_output_size=self._chunk_bytes)
        arr = np.frombuffer(raw, dtype=np.float32).reshape(self._chunk_shape)
        if self.cache_chunks > 0:
            self._cache[ci] = arr
            if len(self._cache) > self.cache_chunks:
                self._cache.popitem(last=False)
        return arr

    def __getitem__(self, idx: int):
        c0 = idx // self.chunk_t
        c1 = (idx + R.WIN - 1) // self.chunk_t
        if c0 == c1:
            off = idx - c0 * self.chunk_t
            return torch.from_numpy(self._get_chunk(c0)[off : off + R.WIN].copy())
        out = np.empty((R.WIN, self.c, self.h, self.w), dtype=np.float32)
        filled = 0
        for ci in range(c0, c1 + 1):
            chunk = self._get_chunk(ci)
            start = max(0, idx - ci * self.chunk_t)
            end = min(self.chunk_t, idx + R.WIN - ci * self.chunk_t)
            take = end - start
            out[filled : filled + take] = chunk[start:end]
            filled += take
        return torch.from_numpy(out)


def loader(store_path: str, batch_size: int = 8, workers: int = 4, prefetch: int = 2):
    dl = DataLoader(
        FastWeatherZarrDataset(store_path),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        prefetch_factor=prefetch if workers > 0 else None,
        drop_last=True,
    )
    while True:
        for x in dl:
            yield x.cuda(non_blocking=True)

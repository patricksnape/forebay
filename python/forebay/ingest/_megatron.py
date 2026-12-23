"""Megatron shards (`.bin`/`.idx`, index version 1, optional `.loss` mask) from token id arrays.

The documents' ids go to `<prefix>NNNNN.bin` in order, their lengths to the shard's `.idx`, and with
masks one byte per id to `.loss` beside it, as `forebay.ingest.tokenize` writes them; shards close
after `shard_bytes`.
"""

from __future__ import annotations

import os
import struct
from typing import BinaryIO

import numpy as np

from forebay._typing import NDArray

_MAGIC = b"MMIDIDX\x00\x00"
#: Megatron's dtype codes of the ids it stores.
_CODES = {np.dtype(np.uint16): 8, np.dtype(np.int32): 4}


class ShardWriter:
    """Append documents (1-D id arrays) to Megatron shards under `directory`.

    Args:
        directory: Where the shards go (created).
        dtype: The ids' dtype: uint16 or int32 (Megatron's).
        loss: Write a loss mask beside each shard.
        shard_bytes: Close a shard once its ids pass this many bytes.

    Raises:
        ValueError: `dtype` is not uint16 or int32.
    """

    def __init__(
        self, directory: str, dtype: np.dtype, loss: bool = False, shard_bytes: int = 1 << 30
    ) -> None:
        self.dtype = np.dtype(dtype)
        if self.dtype not in _CODES:
            raise ValueError(f"Megatron shards store uint16 or int32 ids, not {self.dtype}")
        self.directory, self.loss, self.shard_bytes = directory, loss, shard_bytes
        os.makedirs(directory, exist_ok=True)
        self.files: list[str] = []
        self._bin: BinaryIO | None = None
        self._loss: BinaryIO | None = None
        self._lens: list[int] = []
        self._bytes = 0

    def _open(self) -> None:
        stem = os.path.join(self.directory, f"{len(self.files):05d}")
        self.files.append(stem + ".bin")
        # Closed in _close.
        self._bin = open(stem + ".bin", "wb")  # noqa: SIM115
        self._loss = open(stem + ".loss", "wb") if self.loss else None  # noqa: SIM115
        self._lens, self._bytes = [], 0

    def _close(self) -> None:
        if self._bin is None:
            return
        self._bin.close()
        if self._loss is not None:
            self._loss.close()
        n = len(self._lens)
        lens = np.asarray(self._lens, np.int32)
        ptrs = np.concatenate([[0], np.cumsum(lens[:-1], dtype=np.int64)]) * self.dtype.itemsize
        with open(self.files[-1][: -len(".bin")] + ".idx", "wb") as f:
            f.write(
                _MAGIC
                + struct.pack("<Q", 1)
                + bytes([_CODES[self.dtype]])
                + struct.pack("<QQ", n, n + 1)
            )
            f.write(lens.tobytes())
            f.write(ptrs.astype(np.int64).tobytes())
            f.write(np.arange(n + 1, dtype=np.int64).tobytes())
        self._bin = self._loss = None

    def write(self, ids: NDArray, mask: NDArray | None = None) -> None:
        """Append one document.

        Args:
            ids: Its token ids (1-D).
            mask: Its loss mask, one value per id (0: the id does not count), with `loss`.

        Raises:
            ValueError: `ids` is not 1-D or empty, does not fit the dtype, or `mask` does not match
                it.
        """
        a = np.asarray(ids)
        if a.ndim != 1 or not len(a):
            raise ValueError(f"a document is a non-empty 1-D array of ids, not shape {a.shape}")
        if a.min() < np.iinfo(self.dtype).min or a.max() > np.iinfo(self.dtype).max:
            raise ValueError(f"ids from {a.min()} to {a.max()} do not fit {self.dtype}")
        if self.loss and (mask is None or np.shape(mask) != a.shape):
            got = None if mask is None else np.shape(mask)
            raise ValueError(f"a loss mask of shape {a.shape} per document (got {got})")
        if self._bin is None:
            self._open()
        assert self._bin is not None
        self._bin.write(a.astype(self.dtype).tobytes())
        if self._loss is not None:
            self._loss.write((np.asarray(mask) != 0).astype(np.uint8).tobytes())
        self._lens.append(len(a))
        self._bytes += a.size * self.dtype.itemsize
        if self._bytes >= self.shard_bytes:
            self._close()

    def close(self) -> list[str]:
        """Finish the open shard.

        Returns:
            The shards' `.bin` paths, in order."""
        self._close()
        return self.files

    def abort(self) -> None:
        """Close the open shard's files as they are, so that they can be deleted.

        Windows refuses to delete an open file. Nothing to do after `close`."""
        for f in (self._bin, self._loss):
            if f is not None:
                f.close()
        self._bin = self._loss = None

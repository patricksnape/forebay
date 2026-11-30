"""Lance datasets: write them with blob columns, read their columns and build their forebay manifests.

forebay's Lance ingesters and `forebay.prime` use this module; it is built into forebay's extension.

```python
import numpy as np
import forebay.lance

schema = {"image": forebay.lance.Blob(), "label": np.int64, "caption": str, "boxes": forebay.lance.List(np.float32)}
with forebay.lance.Writer("data/ds.lance", schema) as w:
    w.write({"image": [jpeg0, jpeg1], "label": [3, 7], "caption": ["a", "b"], "boxes": [[0, 0, 4, 4], []]})
forebay.lance.build_manifest("data/ds.lance", blobs=["image"], columns=["label"])
```

A column's type is a NumPy dtype (`np.int64`, `np.float32`, `bool`, ...), `str`, `forebay.lance.List(dtype)` (lists of numbers)
or `forebay.lance.Blob()` (binary payloads, stored in packed files that forebay reads by byte range). `None` values are
missing. Storage options (`aws_endpoint`, ...) are Lance's.
"""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from forebay import _table
from forebay._forebay import lance as _native


@dataclass(frozen=True)
class Blob:
    """A column of binary payloads (images, video, tensors), kept in packed files read by byte range."""


@dataclass(frozen=True)
class List:
    """A column of lists of numbers of `dtype` (e.g. keyframe times, boxes).

    Args:
        dtype: The element type."""

    dtype: Any


ColumnType = Any
"""A NumPy dtype, `str`, `List(dtype)` or `Blob()`."""


@dataclass(frozen=True)
class Info:
    """A Lance dataset's shape.

    Attributes:
        rows: Rows.
        version: The dataset version.
        fragments: Data fragments.
        fields: `(name, Arrow type, is a blob column)` per column.
    """

    rows: int
    version: int
    fragments: int
    fields: tuple[tuple[str, str, bool], ...]

    @property
    def names(self) -> list[str]:
        """Column names."""
        return [f[0] for f in self.fields]


def _spec(name: str, t: ColumnType) -> tuple[str, str, str | None, bool]:
    if isinstance(t, Blob):
        return (name, "blob", None, True)
    if isinstance(t, List):
        return (name, "list", np.dtype(t.dtype).name, True)
    if t is str:
        return (name, "str", None, True)
    return (name, "num", np.dtype(t).name, True)


def _valid(values: Sequence[Any]) -> bytes | None:
    if all(v is not None for v in values):
        return None
    return bytes(int(v is not None) for v in values)


def _tuple(name: str, t: ColumnType, values: Any) -> tuple[Any, ...]:
    if isinstance(t, Blob):
        parts = [b"" if v is None else bytes(v) for v in values]
        offs = np.zeros(len(parts) + 1, np.int64)
        np.cumsum([len(p) for p in parts], out=offs[1:])
        return ("blob", b"".join(parts), offs.tobytes(), True)
    if isinstance(t, List):
        vals = list(values)
        arrays = [np.asarray([] if v is None else v, t.dtype) for v in vals]
        flat = np.concatenate(arrays) if arrays else np.zeros(0, t.dtype)
        offs = np.zeros(len(arrays) + 1, np.int64)
        np.cumsum([len(a) for a in arrays], out=offs[1:])
        dt = np.dtype(t.dtype)
        return ("list", dt.name, np.ascontiguousarray(flat, dt.newbyteorder("<")).tobytes(), offs.tobytes(), True,
                _valid(vals))
    if t is str:
        return ("str", [None if v is None else str(v) for v in values], True)
    dt = np.dtype(t)
    if isinstance(values, np.ndarray) and values.dtype != object:
        a, valid = values.astype(dt), None
    else:
        vals = list(values)
        valid = _valid(vals)
        a = np.asarray([0 if v is None else v for v in vals], dt)
    if dt.kind == "b":
        return ("num", "bool", a.astype(np.uint8).tobytes(), True, valid)
    return ("num", dt.name, np.ascontiguousarray(a, dt.newbyteorder("<")).tobytes(), True, valid)


class Writer:
    """A streaming write of a Lance dataset (a context manager: `finish()` on leaving the block).

    Args:
        uri: Where to write (a local path or `s3://bucket/prefix`).
        schema: Column name to type, in order (see the module docs).
        mode: `"create"`, `"append"` or `"overwrite"`.
        storage_options: Lance storage options (`aws_endpoint`, `aws_region`, ...).
        max_rows_per_file: Rows per data fragment; `None`: Lance's default.
        metadata: Key-value metadata stored in the dataset's schema.
    """

    def __init__(self, uri: str, schema: Mapping[str, ColumnType], mode: str = "create",
                 storage_options: Mapping[str, str] | None = None, max_rows_per_file: int | None = None,
                 metadata: Mapping[str, str] | None = None) -> None:
        self.schema = dict(schema)
        self._w = _native.Writer(uri, [_spec(n, t) for n, t in self.schema.items()], mode,
                                 None if storage_options is None else dict(storage_options), max_rows_per_file,
                                 None if metadata is None else dict(metadata))
        self.rows = self.version = 0

    def write(self, batch: Mapping[str, Any]) -> None:
        """Write one batch: column name to its values (every schema column).

        Args:
            batch: The columns."""
        missing = [n for n in self.schema if n not in batch]
        if missing:
            raise ValueError(f"batch lacks columns {missing}")
        self._w.write([(n, _tuple(n, t, batch[n])) for n, t in self.schema.items()])

    def finish(self) -> tuple[int, int]:
        """Finish the write.

        Returns:
            `(rows, version)` of the dataset written."""
        self.rows, self.version = self._w.finish()
        return self.rows, self.version

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        if kind is None:
            self.finish()


def write(uri: str, schema: Mapping[str, ColumnType], batches: Iterable[Mapping[str, Any]], mode: str = "create",
          storage_options: Mapping[str, str] | None = None, max_rows_per_file: int | None = None,
          metadata: Mapping[str, str] | None = None) -> tuple[int, int]:
    """Write `batches` as a Lance dataset (see `Writer`).

    Args:
        uri: Where to write.
        schema: Column name to type.
        batches: Batches of columns.
        mode: `"create"`, `"append"` or `"overwrite"`.
        storage_options: Lance storage options.
        max_rows_per_file: Rows per data fragment.
        metadata: Key-value metadata stored in the dataset's schema.

    Returns:
        `(rows, version)`."""
    w = Writer(uri, schema, mode, storage_options, max_rows_per_file, metadata)
    for b in batches:
        w.write(b)
    return w.finish()


def info(uri: str, storage_options: Mapping[str, str] | None = None) -> Info:
    """Return the shape of the Lance dataset at `uri`.

    Args:
        uri: The dataset.
        storage_options: Lance storage options."""
    d = _native.info(uri, None if storage_options is None else dict(storage_options))
    return Info(int(d["rows"]), int(d["version"]), int(d["fragments"]), tuple(tuple(f) for f in d["fields"]))


def read(uri: str, columns: Sequence[str], storage_options: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Read non-blob columns of the Lance dataset at `uri`, in row order.

    Args:
        uri: The dataset.
        columns: The columns.
        storage_options: Lance storage options.

    Returns:
        Column name to a NumPy array (numbers; integers with missing values as float64 with NaN), a list of
        strings, a list of lists of strings (lists of strings), or an object array of NumPy arrays (lists of
        numbers)."""
    raw = _native.read(uri, list(columns), None if storage_options is None else dict(storage_options))
    return {k: _table.from_tuple(v) for k, v in raw.items()}


def build_manifest(uri: str, blobs: Sequence[str], columns: Sequence[str] = (), out: str | None = None,
                   version: int | None = None, storage_options: Mapping[str, str] | None = None,
                   endpoint: str | None = None) -> dict[str, Any]:
    """Build the forebay manifest of the Lance dataset at `uri`.

    Args:
        uri: The dataset.
        blobs: The blob columns whose byte ranges forebay reads.
        columns: Columns carried into the manifest (labels, sizes, durations: what plans and attributes use).
        out: Where to write it; `None`: `<uri>/_forebay`. A remote `out` (s3://) is built locally, then uploaded.
        version: The dataset version to pin; `None`: the latest.
        storage_options: Lance storage options.
        endpoint: The S3 endpoint for uploading a remote `out` (as `forebay.Dataset(endpoint=)`).

    Returns:
        The build's statistics (rows, objects, fragments, dataset_version, bytes, seconds)."""
    out = out or uri.rstrip("/") + "/_forebay"
    so = None if storage_options is None else dict(storage_options)
    if "://" not in out:
        return dict(_native.build_manifest(uri, out, list(blobs), list(columns), version, so))
    with tempfile.TemporaryDirectory(prefix="forebay-manifest-") as d:
        stats = dict(_native.build_manifest(uri, d, list(blobs), list(columns), version, so))
        for name in sorted(os.listdir(d)):
            with open(os.path.join(d, name), "rb") as f:
                _table.put(f"{out.rstrip('/')}/{name}", f.read(), endpoint)
    return stats


__all__ = ["Blob", "List", "Info", "Writer", "write", "info", "read", "build_manifest"]

"""Arrow tables and whole objects without pyarrow.

forebay's own Arrow IPC files (manifests, annotations) are read and written through the native
extension, on local disks, S3 (`endpoint=` for S3-compatible stores) and HTTP.

A table is a dict of columns: NumPy arrays for numbers and booleans, lists of `str | None` for
strings, and object arrays of NumPy arrays for lists of numbers (tags). An integer or bool column
with nulls is a NumPy masked array in its own dtype (masked: null, 0 beneath), so an int64 ID stays
exact; a float column's nulls are NaN. A list of numbers with null items (a ragged axis of a kind's
shape) is a masked array the same way, written and read."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from forebay import _forebay


class Table(dict[str, Any]):
    """Columns by name (a dict), with the row count."""

    @property
    def num_rows(self) -> int:
        """Rows (the length of the first column; 0 without columns)."""
        return len(next(iter(self.values()))) if self else 0


def get(uri: str, endpoint: str | None = None) -> bytes:
    """Return the whole object at `uri` (a local path, `s3://bucket/key` or `http(s)://host/path`).

    Raises:
        FileNotFoundError: There is no such object."""
    return _forebay.store_get(uri, endpoint)


def size(uri: str, endpoint: str | None = None) -> int:
    """Return the size of the object at `uri` in bytes."""
    return _forebay.store_size(uri, endpoint)


def stat(uri: str, endpoint: str | None = None) -> tuple[int, str]:
    """Return the size of the object at `uri` and its identity tag.

    The tag is the object's ETag on an object store (else its version, else its last-modified time),
    or a local file's modification time; replacing the object, even with one of the same size,
    changes it.

    Raises:
        FileNotFoundError: There is no such object."""
    return _forebay.store_stat(uri, endpoint)


def get_range(uri: str, offset: int, length: int, endpoint: str | None = None) -> bytes:
    """Return bytes `[offset, offset + length)`, a range within the object at `uri`."""
    return _forebay.store_get_range(uri, offset, length, endpoint)


def put(uri: str, data: bytes, endpoint: str | None = None, create: bool = False) -> None:
    """Write `data` as the object at `uri` (local directories are created; the file appears whole).

    Args:
        uri: Where to write.
        data: The bytes.
        endpoint: The S3 endpoint for an S3-compatible store.
        create: Write only if nothing is there yet (S3 conditional write; locally an atomic link),
            else raise `FileExistsError`: a commit point no two writers can both claim."""
    _forebay.store_put(uri, data, endpoint, create)


def delete(uri: str, endpoint: str | None = None) -> None:
    """Delete the object at `uri` (a missing object is not an error)."""
    _forebay.store_delete(uri, endpoint)


def listing(uri: str, endpoint: str | None = None) -> list[tuple[str, int]]:
    """Return the objects under `uri`, recursively: `(path relative to uri, size)`, sorted."""
    return _forebay.store_list(uri, endpoint)


def listing_modified(uri: str, endpoint: str | None = None) -> list[tuple[str, int, int]]:
    """Return the objects under `uri`, recursively and sorted.

    Each is `(path relative to uri, size, modified ns since the epoch)`."""
    return _forebay.store_list_modified(uri, endpoint)


def listing_stat(uri: str, endpoint: str | None = None) -> list[tuple[str, int, str]]:
    """Return the objects under `uri`, recursively and sorted.

    Each is `(path relative to uri, size, identity tag)` (see `stat`)."""
    return _forebay.store_list_stat(uri, endpoint)


def tolist(col: Any) -> list[Any]:
    """A column as a Python list (lists of numbers as lists)."""
    if isinstance(col, list):
        return col
    if col.dtype == object:
        return [x.tolist() if isinstance(x, np.ndarray) else x for x in col]
    out: list[Any] = col.tolist()
    return out


def from_tuple(c: tuple[Any, ...]) -> Any:
    """A column from its native tuple form (see forebay-columns).

    That is a NumPy array, or a list of strings or lists."""
    kind = c[0]
    # A bytearray from Rust: the array is writable without a copy.
    if kind == "num":
        a = np.frombuffer(c[2], dtype=np.uint8 if c[1] == "bool" else c[1])
        a = a.astype(bool) if c[1] == "bool" else a
        # Nulls: masked where the validity byte is 0.
        if len(c) > 4 and c[4] is not None:
            return np.ma.MaskedArray(a, mask=np.frombuffer(c[4], np.uint8) == 0)
        return a
    if kind in ("str", "strs"):
        return list(c[1])
    values = np.frombuffer(c[2], dtype=c[1])
    offsets = np.frombuffer(c[3], dtype=np.int64)
    nulls = np.frombuffer(c[6], np.uint8) == 0 if len(c) > 6 and c[6] is not None else None
    out = np.empty(len(offsets) - 1, dtype=object)
    for i in range(len(out)):
        part = values[offsets[i] : offsets[i + 1]].copy()
        out[i] = (
            part
            if nulls is None
            else np.ma.MaskedArray(part, mask=nulls[offsets[i] : offsets[i + 1]])
        )
    return out


def decode(data: bytes, columns: Sequence[str] | None = None) -> tuple[Table, dict[str, str]]:
    """Decode an Arrow IPC file: `(columns, schema metadata)`."""
    raw = _forebay.arrow_decode(data, None if columns is None else list(columns))
    meta = raw.pop(None)
    return Table({str(k): from_tuple(v) for k, v in raw.items()}), dict(meta)


def read(uri: str, endpoint: str | None = None, columns: Sequence[str] | None = None) -> Table:
    """Read the Arrow IPC file at `uri` as a table (all columns, or the named ones)."""
    return decode(get(uri, endpoint), columns)[0]


def _nested(name: str, shape: tuple[int, ...] | None = None) -> ValueError:
    held = "nested lists" if shape is None else f"arrays of shape {shape}"
    return ValueError(
        f"column {name}: a row holds one number, one string or one flat list of them, not {held}. "
        "Give the rows of one list one shape, or write arrays with forebay.writer, as a "
        "forebay.writer.Tensor(dtype, shape) column"
    )


def _encode_column(name: str, v: Any, nullable: bool) -> tuple[Any, ...]:
    # Nulls: the values, 0 beneath each null, and the validity.
    if isinstance(v, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(v)
        if not mask.any():
            return _encode_column(name, np.ma.getdata(v), nullable)
        if v.dtype.kind == "f":
            return _encode_column(name, v.filled(np.nan), nullable)
        if not nullable:
            raise ValueError(f"column {name}: holds nulls and is required")
        return (*_encode_column(name, v.filled(0), nullable), (~mask).astype(np.uint8).tobytes())
    if isinstance(v, np.ndarray) and v.dtype != object:
        if v.ndim != 1:
            raise _nested(name, v.shape[1:])
        if v.dtype.kind == "b":
            return ("num", "bool", np.ascontiguousarray(v, np.uint8).tobytes(), nullable)
        if v.dtype.kind in "iuf":
            a = np.ascontiguousarray(v)
            if a.dtype.byteorder == ">":
                a = a.astype(a.dtype.newbyteorder("<"))
            return ("num", a.dtype.name, a.tobytes(), nullable)
        if v.dtype.kind in "US":
            return ("str", [str(x) for x in v.tolist()], nullable)
        raise TypeError(f"column {name}: dtype {v.dtype} is not supported")
    seq = list(v)
    if not seq or all(x is None or isinstance(x, str) for x in seq):
        return ("str", seq, nullable)
    if all(
        x is None
        or (isinstance(x, (list, tuple)) and all(y is None or isinstance(y, str) for y in x))
        for x in seq
    ) and any(isinstance(x, (list, tuple)) and x for x in seq):
        return ("strs", [None if x is None else list(x) for x in seq], nullable)
    # Lists of numbers (tags).
    if all(isinstance(x, (np.ndarray, list, tuple)) for x in seq):
        try:
            parts = [x if isinstance(x, np.ma.MaskedArray) else np.asarray(x) for x in seq]
        except ValueError:
            # Lists of lists of different lengths.
            raise _nested(name) from None
        for p in parts:
            if p.ndim != 1:
                raise _nested(name, p.shape)
        # (the non-empty lists' dtype: an empty list, float64 to NumPy, widens no int64 list)
        held = [p.dtype for p in parts if p.size]
        dt = np.result_type(*held) if held else np.dtype(np.int32)
        typed = [p.astype(dt, copy=False) for p in parts]
        if not parts:
            values = np.empty(0, dt)
        elif any(isinstance(p, np.ma.MaskedArray) for p in parts):
            values = np.ma.concatenate(typed)
        else:
            values = np.concatenate(typed)
        if values.dtype.kind not in "iuf":
            values = values.astype(np.int32)
        offsets = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
        out = (
            "list",
            values.dtype.name,
            np.ascontiguousarray(np.ma.getdata(values)).tobytes(),
            offsets.tobytes(),
            nullable,
        )
        if not isinstance(values, np.ma.MaskedArray) or not np.ma.getmaskarray(values).any():
            return out
        return (*out, None, (~np.ma.getmaskarray(values)).astype(np.uint8).tobytes())
    return _encode_column(name, np.asarray(seq), nullable)


def encode(
    table: Mapping[str, Any],
    batch_rows: int = 65536,
    metadata: Mapping[str, str] | None = None,
    required: Sequence[str] = (),
) -> bytes:
    """Encode a table as a zstd-compressed Arrow IPC file; `required` columns are non-nullable."""
    cols = [(k, _encode_column(k, v, k not in required)) for k, v in table.items()]
    return _forebay.arrow_encode(cols, batch_rows, None if metadata is None else dict(metadata))


def write(
    uri: str,
    table: Mapping[str, Any],
    endpoint: str | None = None,
    batch_rows: int = 65536,
    metadata: Mapping[str, str] | None = None,
    required: Sequence[str] = (),
) -> None:
    """Write a table as an Arrow IPC file at `uri`."""
    put(uri, encode(table, batch_rows, metadata, required), endpoint)

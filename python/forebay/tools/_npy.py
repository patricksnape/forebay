"""NumPy `.npy` headers, read once when data is indexed, with forebay-codec's parser.

The parser is reached through the extension."""

from __future__ import annotations

import io
import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from forebay import _forebay
from forebay.options import Codec, DType
from forebay.tools import _manifest as M

if TYPE_CHECKING:
    from forebay.kinds import Kind

#: Bytes read first: the whole header of almost any `.npy` (NumPy pads headers to 64 or 128 bytes).
_HEAD = 4096

#: A file column's value: (uri, offset, length or None for the rest of the file), or None.
Ref = tuple[str, int, int | None] | None


@dataclass(frozen=True)
class Header:
    """A `.npy` file's header.

    Attributes:
        descr: The dtype as the header writes it (`<f4`, `|u1`, `>i8`).
        dtype: The element type when it is a number type stored little-endian (or in single bytes);
            else None.
        big_endian: Whether the elements are stored big-endian.
        shape: The array's shape.
        fortran_order: Whether the array is stored in Fortran order.
        data_offset: Where the data starts.
        data_len: The data's bytes (0 without a `dtype`).
    """

    descr: str
    dtype: DType | None
    big_endian: bool
    shape: tuple[int, ...]
    fortran_order: bool
    data_offset: int
    data_len: int


def read_header(uri: str, endpoint: str | None = None) -> Header:
    """The header of the `.npy` file at `uri`, checked to be followed by all of its data.

    Raises:
        ValueError: The file is not a `.npy` array, or is shorter than its header says; the error
            names it."""
    with M.open_ranged(uri, endpoint, block=_HEAD) as f:
        head = f.read(_HEAD)
        try:
            need = _forebay.npy_header_len(head)
            if need > len(head):
                head += f.read(need - len(head))
            descr, dtype, big, shape, fortran, offset, n = _forebay.npy_header(head)
        except ValueError as e:
            raise ValueError(f"{uri}: {e}") from None
        size = f.seek(0, io.SEEK_END)
    if offset + n > size:
        raise ValueError(
            f"{uri}: truncated: its header needs {offset + n} bytes, the file has {size}"
        )
    return Header(
        descr, None if dtype is None else DType(dtype), big, tuple(shape), fortran, offset, n
    )


def column_ranges(
    column: str, refs: Sequence[Ref], endpoint: str | None = None
) -> tuple[list[Ref], Kind]:
    """A column of `.npy` files as the byte ranges of their data, and the column's kind.

    Each header is read once.

    The kind is raw rows of the files' dtype, the first axis ragged:
    `Kind(Codec.RAW, dtype, (None, *row))`. A zero-dimensional array is one row.

    Raises:
        ValueError: A file is not a `.npy` array, is truncated, holds big-endian data or no number
            type, is in Fortran order, or has another dtype or row shape than the column's first
            file; the error names it."""
    from forebay.kinds import Kind

    def head(u: str) -> Header:
        try:
            return read_header(u, endpoint)
        except ValueError as e:
            raise ValueError(f"forebay.index: column {column!r}: {e}") from None

    uris = list(dict.fromkeys(r[0] for r in refs if r is not None))
    with ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 4) * 2)) as ex:
        heads = dict(zip(uris, ex.map(head, uris)))
    first: tuple[str, DType, tuple[int, ...]] | None = None
    for u in uris:
        h = heads[u]
        where = f"forebay.index: column {column!r}: {u}"
        if h.big_endian:
            raise ValueError(
                f"{where}: big-endian data ({h.descr}); save it little-endian "
                "(a.astype(a.dtype.newbyteorder('<')))"
            )
        if h.dtype is None:
            raise ValueError(f"{where}: dtype {h.descr} is not a number type")
        if h.fortran_order:
            raise ValueError(
                f"{where}: an array in Fortran order; save it in C order (numpy.ascontiguousarray)"
            )
        if first is None:
            first = (u, h.dtype, h.shape[1:])
        elif (h.dtype, h.shape[1:]) != first[1:]:
            raise ValueError(
                f"{where}: {h.dtype.value} rows of shape {h.shape[1:]}, but the column's first "
                f"file {first[0]} has {first[1].value} rows of shape {first[2]}"
            )
    if first is None:
        raise ValueError(f"forebay.index: column {column!r}: no .npy files")
    out: list[Ref] = [
        None if r is None else (r[0], heads[r[0]].data_offset, heads[r[0]].data_len) for r in refs
    ]
    return out, Kind(Codec.RAW, dtype=first[1], shape=(None, *first[2]))

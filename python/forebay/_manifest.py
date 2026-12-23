"""Shared helpers for the indexing tools: URIs, listing, ranged file objects and manifest writing.

A forebay manifest (rows.arrow, objects.arrow, fragments.arrow, meta.arrow, columns.arrow under
<dataset>/_forebay) names objects relative to the store root of the dataset URI
(forebay_manifest::store_root): local paths without the leading '/', s3:// keys within the bucket,
http(s):// URL paths. Every object of one dataset lives in the dataset's store (one transport per
dataset).
"""

from __future__ import annotations

import fnmatch
import io
import json
import os
import re
import stat
import tempfile
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import IO, TYPE_CHECKING, Any, NamedTuple, TypeAlias

import numpy as np

from forebay import _forebay, _table
from forebay._typing import JSON, NDArray

if TYPE_CHECKING:
    from forebay._indexed import Indexed
    from forebay.kinds import Kind


def _kind_json(k: object) -> object:
    """A column kind as the manifest's JSON stores it (a forebay.kinds.Kind, or already a dict)."""
    as_dict = getattr(k, "as_dict", None)
    return as_dict() if callable(as_dict) else k


def split(uri: str) -> tuple[str, str, str]:
    """Split `uri` into (scheme, store, key).

    ("file", "", "/abs/path") | ("s3", bucket, key) |
    ("http"/"https", host[:port], path without leading '/')."""
    if "://" not in uri or uri.startswith("file://"):
        p = uri[len("file://") :] if uri.startswith("file://") else uri
        return "file", "", os.path.abspath(p)
    scheme, rest = uri.split("://", 1)
    store, _, key = rest.partition("/")
    return scheme, store, key


def _slashes(key: str) -> str:
    """A local key with '/' separators (manifests name objects with '/', unlike Windows)."""
    return key.replace(os.sep, "/") if os.sep != "/" else key


def store_root(uri: str) -> str:
    """forebay_manifest::store_root."""
    s, _, key = split(uri)
    return (_slashes(key) if s == "file" else key).strip("/")


def list_files(pattern: str, endpoint: str | None = None) -> list[tuple[str, int]]:
    """(uri, size) of the files matching a glob (`**` recursive), local or s3://, sorted."""
    import glob

    scheme, store, key = split(pattern)
    if scheme == "file":
        return [
            (p, os.path.getsize(p))
            for p in sorted(glob.glob(key, recursive=True))
            if os.path.isfile(p)
        ]
    if scheme in ("http", "https"):
        raise ValueError("http(s) cannot be listed: pass a list of URLs (or a text file of them)")
    base = key.split("*")[0].split("?")[0].split("[")[0].rsplit("/", 1)[0]
    out = []
    for rel, size in _table.listing(f"{scheme}://{store}/{base}", endpoint):
        k = f"{base}/{rel}" if base else rel
        # `**/` also matches zero directories (as glob's recursive=True does locally).
        if fnmatch.fnmatch(k, key) or fnmatch.fnmatch(k, key.replace("**/", "")):
            out.append((f"{scheme}://{store}/{k}", size))
    return sorted(out)


def sizes(uris: Sequence[str], endpoint: str | None = None, threads: int = 32) -> list[int]:
    """Byte sizes of objects (local stat, s3 metadata, http HEAD).

    Raises:
        FileNotFoundError: One does not exist.
        IsADirectoryError: One is a local directory."""
    if not uris:
        return []
    scheme = split(uris[0])[0]
    if scheme == "file":

        def local(path: str) -> int:
            found = os.stat(path)
            if stat.S_ISDIR(found.st_mode):
                raise IsADirectoryError(f"{path} is a directory, where a file is expected")
            return found.st_size

        return [local(split(u)[2]) for u in uris]
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(lambda u: _table.size(u, endpoint), uris))


def sizes_of_present(uris: Sequence[str], endpoint: str | None = None) -> list[int | None]:
    """Byte sizes of objects, `None` for each that does not exist."""

    def one(u: str) -> int | None:
        try:
            return sizes([u], endpoint)[0]
        except FileNotFoundError:
            return None

    if not uris or split(uris[0])[0] == "file":
        return [one(u) for u in uris]
    with ThreadPoolExecutor(32) as ex:
        return list(ex.map(one, uris))


#: Ranged requests and bytes fetched by open_ranged readers in this process (tests / reports).
RANGED_STATS: dict[str, int] = {"requests": 0, "bytes": 0}


class _Ranged(io.RawIOBase):
    """A seekable read-only file over `read_at(offset, n) -> bytes` with a read-ahead block.

    So
    header scans (tar, zip, TFRecord) cost one ranged request per `block` bytes, not per header.
    A read that jumps well past the buffer (a scan skipping a member's data) fetches only
    `small` bytes ahead: headers between large members cost a small request each, not a block."""

    def __init__(
        self,
        read_at: Callable[[int, int], bytes],
        size: int,
        block: int = 1 << 20,
        small: int = 16 << 10,
    ) -> None:
        self.read_at, self.size, self.block, self.small = read_at, size, block, small
        self.pos, self.buf_at, self.buf = 0, 0, b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b: Any) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        if not (self.buf_at <= self.pos and self.pos + n <= self.buf_at + len(self.buf)):
            jumped = self.pos > self.buf_at + len(self.buf) + self.small
            ahead = self.small if jumped else self.block
            want = min(max(n, ahead), self.size - self.pos)
            self.buf, self.buf_at = self.read_at(self.pos, want), self.pos
            RANGED_STATS["requests"] += 1
            RANGED_STATS["bytes"] += len(self.buf)
        k = self.pos - self.buf_at
        data = self.buf[k : k + n]
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _locations(name: str, o: Any, off: Any, lens: NDArray, n_objects: int) -> dict[str, NDArray]:
    """Blob column `name`'s location columns in their compact stored form.

    `_object` is left out when every row's object is the row's own (files indexed in place, in row
    order), and `_offset` when every value starts its object; otherwise `_offset` is 32-bit when
    every offset fits. Readers rebuild the full columns (`widen_rows`; the Rust manifest reads the
    stored form directly)."""
    o, off = np.asarray(o, np.int64), np.asarray(off, np.int64)
    out: dict[str, NDArray] = {}
    if not (n_objects == len(o) and np.array_equal(o, np.arange(len(o)))):
        out[f"{name}_object"] = o.astype(np.uint32)
    if off.any():
        out[f"{name}_offset"] = off.astype(np.uint32 if int(off.max()) < 1 << 32 else np.uint64)
    out[f"{name}_len"] = lens.astype(np.uint32)
    return out


def _narrow(col: Any) -> Any:
    """An int64 column as int32 when every value fits (codes, sizes, counts): half the bytes."""
    if not (isinstance(col, np.ndarray) and col.dtype == np.int64):
        return col
    present = np.ma.compressed(col) if isinstance(col, np.ma.MaskedArray) else col
    if (
        len(present)
        and np.iinfo(np.int32).min <= int(present.min())
        and int(present.max()) <= np.iinfo(np.int32).max
    ):
        return col.astype(np.int32)
    return col


def widen_rows(
    rows: dict[str, Any], blob_columns: Sequence[str], dtypes: Mapping[str, str]
) -> dict[str, Any]:
    """`rows` (a manifest's rows.arrow columns) with the compact stored forms rebuilt, in place.

    Each blob column gets its full `_object` (uint32), `_offset` (uint64) and `_len` columns, and an
    int32 column becomes int64 unless it was written as int32 (`dtypes`: `read_meta`'s), so every
    column has the dtype it was written with."""
    n = len(next(iter(rows.values()))) if rows else 0
    for c in blob_columns:
        # Grouped: the locations are in the index.
        if f"{c}_len" not in rows:
            continue
        if f"{c}_object" not in rows:
            rows[f"{c}_object"] = np.arange(n, dtype=np.uint32)
        rows[f"{c}_offset"] = (
            np.asarray(rows[f"{c}_offset"], np.uint64)
            if f"{c}_offset" in rows
            else np.zeros(n, np.uint64)
        )
    for k, v in rows.items():
        if isinstance(v, np.ndarray) and v.dtype == np.int32 and dtypes.get(k) != "int32":
            rows[k] = v.astype(np.int64)
    return rows


def read_rows(manifest_path: str, endpoint: str | None = None) -> _table.Table:
    """A manifest's rows as one table.

    rows.arrow (locations, numeric / category columns) with text.arrow's columns added
    (high-cardinality strings). The way to read a manifest's table: the files' split is a storage
    detail."""
    d = current(manifest_path, endpoint)
    rows = _table.read(d + "/rows.arrow", endpoint)
    # Grouped: locations come from the index.
    rows.pop("_row", None)
    meta = read_meta(d, endpoint)
    blob_columns = meta["blob_columns"]
    shape_lists(widen_rows(rows, blob_columns, meta["dtypes"]), meta["kinds"])
    rows.update(grouped_locations(d, blob_columns, endpoint))
    t = read_text_table(d, endpoint)
    if t is not None:
        rows.update(t)
    return rows


def shape_lists(table: dict[str, Any], kinds: Mapping[str, JSON]) -> dict[str, Any]:
    """Give each list column of rows its rows' shape (its kind's): `(n, 4)` boxes, stored flat."""
    for c, k in kinds.items():
        shape = k.get("shape") or ()
        col = table.get(c)
        if len(shape) > 1 and isinstance(col, np.ndarray) and col.dtype == object:
            for i, x in enumerate(col):
                col[i] = x.reshape(-1, *shape[1:])
    return table


def _flat_lists(name: str, col: Any) -> tuple[Any, tuple[int, ...]]:
    """A list column of rows as flat lists, and one row's shape (`()`: it holds flat lists).

    Raises:
        ValueError: The lists' rows differ in shape."""
    if not (isinstance(col, list) and col and isinstance(col[0], np.ndarray)):
        return col, ()
    shapes = {x.shape[1:] for x in col if x.ndim > 1}
    if not shapes:
        return col, ()
    if len(shapes) > 1 or any(x.ndim == 1 and x.size for x in col):
        seen = sorted({x.shape[1:] for x in col if x.size})
        raise ValueError(
            f"column {name!r} holds lists whose rows differ in shape ({seen[:4]}): every row of a "
            "list column of boxes or points has one shape"
        )
    return [x.reshape(-1) for x in col], shapes.pop()


def blob_bytes(manifest_path: str, endpoint: str | None = None) -> int:
    """The total of the manifest's blob lengths: its `_len` columns alone, not the whole table.

    A grouped manifest keeps its lengths in its location index, which is read instead. A local
    manifest is summed in Rust, over its memory-mapped columns."""
    if "://" not in manifest_path or manifest_path.startswith("file://"):
        from forebay import _forebay

        return int(_forebay.manifest_blob_bytes(manifest_path.removeprefix("file://")))
    d = current(manifest_path, endpoint)
    cols = [f"{c}_len" for c in read_meta(d, endpoint)["blob_columns"]]
    if not cols:
        return 0
    t: Mapping[str, Any]
    try:
        t = _table.read(d + "/rows.arrow", endpoint, cols)
    except (KeyError, ValueError):
        # A column it does not hold.
        t = {}
    # Grouped: the lengths are in the index.
    if not all(c in t for c in cols):
        t = {
            c: v
            for c, v in grouped_locations(
                d, read_meta(d, endpoint)["blob_columns"], endpoint
            ).items()
            if c in cols
        }
    return int(sum(np.asarray(t[c], np.int64).sum() for c in cols if c in t))


def blob_uris(
    dataset_dir: str, column: str | None, rows: Sequence[int], endpoint: str | None = None
) -> list[str]:
    """The path or URI of the object that holds each row's value of blob column `column`.

    `column` None: the first blob column.

    Raises:
        KeyError: The manifest has no such blob column."""
    d = current(f"{dataset_dir.rstrip('/')}/_forebay", endpoint)
    columns = read_meta(d, endpoint)["blob_columns"]
    if column is None and columns:
        column = str(columns[0])
    if column is None or column not in columns:
        raise KeyError(column)
    at = np.asarray(rows, np.int64)
    objects = _table.read(d + "/objects.arrow", endpoint, ["path"])["path"]
    held: Any
    try:
        held = _table.read(d + "/rows.arrow", endpoint, [f"{column}_object"])[f"{column}_object"]
    except (KeyError, ValueError):
        # Grouped: in the index; else every row's object is its own.
        grouped = grouped_locations(d, [column], endpoint)
        held = grouped.get(f"{column}_object")
    of = at if held is None else np.asarray(held, np.int64)[at]
    return [_object_uri(dataset_dir, str(objects[int(o)])) for o in of]


def read_text_table(
    manifest_path: str, endpoint: str | None = None, columns: Sequence[str] | None = None
) -> _table.Table | None:
    """The manifest's text.arrow as a table (the named columns), or None if it has none."""
    try:
        return _table.read(current(manifest_path, endpoint) + "/" + TEXT_FILE, endpoint, columns)
    except FileNotFoundError:
        return None


def deflated_name(zip_object: str, offset: int, length: int) -> str:
    """Virtual object name of a deflate-compressed zip member.

    Its compressed bytes at
    [offset, offset + length) of the zip: readers inflate it (forebay_io::InflateTransport)."""
    return f"{zip_object}#deflate@{offset}+{length}"


def open_ranged(uri: str, endpoint: str | None = None, block: int = 1 << 20) -> IO[bytes]:
    """A seekable binary file over `uri` (local, s3, http), read in ranges of `block` bytes or more.

    A deflated zip member's virtual name (deflated_name) opens its inflated
    bytes."""
    if "#deflate@" in uri:
        import zlib

        base, rest = uri.rsplit("#deflate@", 1)
        off, n = (int(x) for x in rest.split("+"))
        with open_ranged(base, endpoint) as f:
            f.seek(off)
            data = f.read(n)
        return io.BytesIO(zlib.decompress(data, -15))
    scheme, store, key = split(uri)
    if scheme == "file":
        return open(key, "rb")
    size = _table.size(uri, endpoint)

    def read_at(off: int, n: int) -> bytes:
        return _table.get_range(uri, off, min(n, size - off), endpoint)

    return io.BufferedReader(_Ranged(read_at, size, block), buffer_size=8 << 10)


def check_same_store(dataset_uri: str, uris: Iterable[str]) -> None:
    ds, dstore, _ = split(dataset_uri)
    for u in uris:
        s, st, _ = split(u)
        if (s, st) != (ds, dstore) and not (s == "file" and ds == "file"):
            raise ValueError(
                f"{u} is not in the dataset's store ({dataset_uri}): one dataset reads one "
                f"store (bucket / host / filesystem)"
            )


def object_name(uri: str) -> str:
    """The store-relative object name of `uri`."""
    s, _, key = split(uri)
    return (_slashes(key) if s == "file" else key).lstrip("/")


#: High-cardinality string columns (captions, paths), zstd-compressed; rows.arrow stays
#: uncompressed so readers can memory-map it. Readers merge the two.
TEXT_FILE = "text.arrow"
TEXT_BATCH = 65536


def is_text_column(a: Any) -> bool:
    """Whether a column belongs in text.arrow.

    That is a string column of mostly distinct values (not a category), or lists of strings."""
    if isinstance(a, np.ndarray) and a.dtype.kind not in "OUS" or len(a) == 0:
        return False
    vals = list(a)
    if any(isinstance(x, list) for x in vals):
        return all(
            x is None or (isinstance(x, list) and all(isinstance(y, str) for y in x)) for x in vals
        )
    if not all(x is None or isinstance(x, str) for x in vals) or all(x is None for x in vals):
        return False
    return len(set(vals)) > 0.5 * len(vals)


def _scalar(v: Any) -> Any:
    """A manifest scalar column as a table column.

    From a list, NumPy array (masked: nulls) or Arrow array of numbers, booleans or strings:
    integers or booleans with missing values become a masked int64 or bool array (exact values,
    nulls masked), floats with missing values float64 with NaN, strings stay strings."""
    # An Arrow array from a caller that has pyarrow.
    if hasattr(v, "to_pylist"):
        v = v.to_pylist()
    if isinstance(v, np.ndarray) and v.dtype != object:
        return [str(x) for x in v.tolist()] if v.dtype.kind in "US" else v
    vals = list(v)
    present = [x for x in vals if x is not None]
    if not present or all(isinstance(x, str) for x in present):
        return vals
    if all(isinstance(x, (list, tuple, np.ndarray)) for x in present):
        # (lists of strings: several captions per row; lists that are all empty hold numbers)
        if any(len(x) for x in present) and all(isinstance(y, str) for x in present for y in x):
            return [None if x is None else [str(y) for y in x] for x in vals]
        # lists of numbers in the non-empty ones' dtype (an empty list would widen int64 to float64)
        try:
            held = [a.dtype for a in (np.asarray(x) for x in present) if a.size]
        except ValueError:
            # Lists of uneven lists: the table's encoder refuses them, naming the column.
            return vals
        dt = np.result_type(*held) if held else None
        return [np.asarray([] if x is None else x, dtype=dt) for x in vals]
    missing = [x is None for x in vals]
    for kind, dtype in (((bool, np.bool_), bool), ((int, np.integer), np.int64)):
        if all(
            isinstance(x, kind) and (dtype is bool or not isinstance(x, (bool, np.bool_)))
            for x in present
        ):
            a = np.asarray([0 if x is None else x for x in vals], dtype)
            return np.ma.MaskedArray(a, mask=missing) if any(missing) else a
    if all(isinstance(x, (int, float, np.integer, np.floating)) for x in present):
        return np.asarray([np.nan if x is None else float(x) for x in vals], np.float64)
    return [None if x is None else str(x) for x in vals]


#: The manifest's metadata (one row) and its columns (one row each), Arrow IPC like the rest of it.
META_FILE = "meta.arrow"
COLUMNS_FILE = "columns.arrow"
#: Kind corrections recorded by `forebay.kinds.set_kinds` (the manifest is untouched).
KINDS_FILE = "kinds.arrow"

#: A primed version's provenance: per row, the frame a resized image's followers map back to.
PROVENANCE_FILE = "provenance.arrow"

#: Version 3: blob locations are `<column>_object`, `_offset` and `_len` (`_base`, `_rel` grouped).
FORMAT_VERSION = 3

#: The location columns of a blob column, `<column>_<suffix>` (`locator_columns`).
LOCATORS = ("object", "offset", "len")


def locator_columns(blob_columns: Iterable[str]) -> list[str]:
    """The rows.arrow columns that may locate `blob_columns`: `<col>_object`, `_offset`, `_len`."""
    return [f"{c}_{x}" for c in blob_columns for x in LOCATORS]


def encode_kinds(kinds: Mapping[str, JSON | None]) -> dict[str, Any]:
    """Columns of a kinds table (name, codec, dtype, ndim, shape) from `{column: Kind.as_dict()}`.

    A shape is a list and its `ndim`; ndim -1 is no shape (a scalar tensor is ndim 0). A ragged
    first axis (None) is a null item."""
    names = list(kinds)
    ks = [kinds[c] or {} for c in names]

    def shape(s: list[int | None] | None) -> Any:
        s = s or []
        return np.ma.MaskedArray(
            [0 if d is None else d for d in s], mask=[d is None for d in s], dtype=np.int64
        )

    return {
        "name": names,
        "codec": [k.get("codec") for k in ks],
        "dtype": [k.get("dtype") for k in ks],
        "ndim": np.asarray(
            [-1 if k.get("shape") is None else len(k["shape"]) for k in ks], np.int32
        ),
        "shape": [shape(k.get("shape")) for k in ks],
    }


def decode_kinds(t: Mapping[str, Any]) -> dict[str, JSON]:
    """`{column: Kind.as_dict()}` from a kinds table (`encode_kinds`'s inverse).

    Rows without a codec are skipped."""
    out: dict[str, JSON] = {}
    shapes = _table.tolist(t["shape"])
    for i, c in enumerate(_table.tolist(t["name"])):
        codec = _table.tolist(t["codec"])[i]
        if codec is None:
            continue
        nd = int(t["ndim"][i])
        out[c] = {
            "codec": codec,
            "dtype": _table.tolist(t["dtype"])[i],
            "shape": None if nd < 0 else [None if x is None else int(x) for x in shapes[i]],
        }
    return out


def row_key_digest(columns: Mapping[str, Any]) -> str | None:
    """The digest of the rows' keys (`source`, else `id`), recorded when a manifest is written.

    A checkpoint's plan fingerprint names the dataset by it (`forebay._resume`), so resuming reads
    one value of the manifest instead of hashing every key. Equal to
    `forebay.annotations._fingerprint` of `forebay.row_keys`; None without a key column."""
    import hashlib

    for c in ("source", "id"):
        if c in columns:
            v = columns[c]
            keys = [str(k) for k in (v.tolist() if hasattr(v, "tolist") else v)]
            h = hashlib.sha256(("\0".join(keys) + "\0").encode() if keys else b"")
            return f"{len(keys)} rows, keys {h.hexdigest()[:32]}"
    return None


#: The columns declared categories, or `{column: its class names in code order, or None}`.
Categories: TypeAlias = "Sequence[str] | Mapping[str, Sequence[str] | None]"


def class_lists(categories: Categories) -> dict[str, list[str]]:
    """The class names in code order of the columns that `categories` gives them for."""
    if not isinstance(categories, Mapping):
        return {}
    return {c: list(v) for c, v in categories.items() if v is not None}


def _check_classes(column: str, order: Sequence[str], values: Iterable[Any]) -> None:
    """Raise unless `order` has each name once, and every value of `column`."""
    if len(set(order)) != len(order):
        twice = sorted({c for c in order if list(order).count(c) > 1})
        raise ValueError(f"classes of column {column!r}: {twice[:5]} are listed twice")
    unknown = {v for v in values if v is not None} - set(order)
    if unknown:
        raise ValueError(
            f"column {column!r} has the values {sorted(map(str, unknown))[:5]}, which are not in "
            f"its classes ({len(order)} names)"
        )


class FileStamps(NamedTuple):
    """A local dataset's files as they are when a manifest version is written."""

    #: A digest of each one's size and modification time, so a version written again over files
    #: rewritten in place is told apart from the one before (`forebay._resume.data_identity`).
    digest: str
    #: Each one's bytes, compared when it is opened (missing: not a file).
    sizes: np.ma.MaskedArray[Any, Any]
    #: `[path, modification time in ns]` of up to `STAMPED` of them, compared when a run starts.
    times: list[tuple[str, int]]


#: How many files have their modification time recorded.
STAMPED = 16


def file_stamps(dataset_uri: str, objects: Sequence[str]) -> FileStamps | None:
    """The `FileStamps` of a local dataset's objects.

    None for other stores: an object's size and time there would cost a request each."""
    import hashlib
    import stat

    if split(dataset_uri)[0] != "file" or not objects:
        return None
    h = hashlib.sha256()
    sizes = np.ma.masked_all(len(objects), np.uint64)
    times: list[tuple[str, int]] = []
    every = max(1, len(objects) // STAMPED)
    for i, o in enumerate(objects):
        try:
            st = os.stat(os.path.join(os.sep, o))
        except OSError:
            continue
        h.update(f"{o}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
        if stat.S_ISREG(st.st_mode):
            sizes[i] = st.st_size
            if i % every == 0 and len(times) < STAMPED:
                times.append((o, st.st_mtime_ns))
    return FileStamps(h.hexdigest()[:16], sizes, times)


def rewritten_files(meta: Mapping[str, Any]) -> list[str]:
    """The files that `meta` has times of and that were modified since the dataset was indexed."""
    out = []
    for path, was in meta.get("file_times") or []:
        try:
            if os.stat(os.path.join(os.sep, path)).st_mtime_ns != was:
                out.append(os.path.join(os.sep, path))
        except OSError:
            continue
    return out


def encode_meta(meta: Mapping[str, Any]) -> tuple[bytes, bytes]:
    """`(meta.arrow, columns.arrow)` of a manifest's metadata, the dict `read_meta` returns."""
    m = {
        "format_version": np.asarray([FORMAT_VERSION], np.uint32),
        "dataset_uri": [str(meta["dataset_uri"])],
        "dataset_version": np.asarray([int(meta.get("dataset_version", 0))], np.uint64),
        "rows": np.asarray([int(meta["rows"])], np.uint64),
        "builder": [str(meta.get("builder", ""))],
        **({"row_keys": [str(meta["row_keys"])]} if meta.get("row_keys") else {}),
        **({"files": [str(meta["files"])]} if meta.get("files") else {}),
        **{k: [json.dumps(meta[k])] for k in ("file_times", "classes") if meta.get(k)},
    }
    blobs, text = list(meta.get("blob_columns", [])), set(meta.get("text_columns", []))
    cats = set(meta.get("category_columns", []))
    names = blobs + [c for c in meta.get("scalar_columns", []) if c not in blobs]
    roles = [
        "blob" if c in blobs else "text" if c in text else "category" if c in cats else "scalar"
        for c in names
    ]
    kinds, dtypes = meta.get("kinds") or {}, meta.get("dtypes") or {}
    k = encode_kinds({c: kinds.get(c) for c in names})
    # (a scalar column's dtype is its number type as written; a blob's is its kind's)
    k["dtype"] = [d if c in blobs else dtypes.get(c) for c, d in zip(names, k["dtype"])]
    cols = {"name": names, "role": roles, **{c: v for c, v in k.items() if c != "name"}}
    return _table.encode(m), _table.encode(cols)


#: A manifest version: `_forebay/vNNNNNNNN.penstock` holds all its tables; the highest is newest.
PENSTOCK = re.compile(r"^v(\d{8})\.penstock$")
#: A writer claims version N (`vNNNNNNNN.claim`, created only if absent) before writing it, so a
#: number is never reused and readers can cache versions by name.
CLAIM = re.compile(r"^v(\d{8})\.claim$")


def _names(dest: str, endpoint: str | None) -> list[str]:
    """The names directly in the `_forebay` directory `dest` (none when it is missing)."""
    dest = dest.rstrip("/")
    scheme, _, path = split(dest)
    try:
        if scheme == "file":
            return os.listdir(path)
        return [p for p, _ in _table.listing(dest, endpoint) if "/" not in p]
    except (FileNotFoundError, NotADirectoryError, OSError):
        return []


def _numbered(names: Iterable[str], *patterns: re.Pattern[str]) -> list[int]:
    return sorted({int(m.group(1)) for n in names for p in patterns if (m := p.match(n))})


def _slashes_local(p: str) -> str:
    """A local path with `/` separators (Windows accepts them): versions split on `/` everywhere."""
    return p.replace("\\", "/") if os.sep == "\\" and "://" not in p else p


def versions(dest: str, endpoint: str | None = None) -> list[int]:
    """Return the published manifest versions in the `_forebay` directory `dest` (empty: none)."""
    return _numbered(_names(dest, endpoint), PENSTOCK)


def version_path(dest: str, version: int) -> str:
    """Version `version`'s penstock under the `_forebay` directory `dest`."""
    return f"{_slashes_local(dest).rstrip('/')}/v{version:08d}.penstock"


_PINNED: ContextVar[Mapping[str, str]] = ContextVar("forebay_pinned_manifests", default={})


def _pin_key(d: str) -> str:
    """One spelling of a `_forebay` directory: local paths absolute, '/'-separated, without `file://`."""
    if d.startswith("file://"):
        d = d[len("file://") :]
    if "://" not in d:
        d = os.path.abspath(d).replace("\\", "/")
    return d.rstrip("/")


@contextmanager
def pinned(dest: str, version_dir: str) -> Generator[None]:
    """Within the block, Python readers of the `_forebay` directory `dest` see `version_dir`.

    That is a version not yet published (`stage_manifest`): its side tables are written and it is
    checked before its root makes it current.

    Only Python readers follow the pin; the engine reads the published version."""
    token = _PINNED.set({**_PINNED.get(), _pin_key(dest): _slashes_local(version_dir).rstrip("/")})
    try:
        yield
    finally:
        _PINNED.reset(token)


def manifest_path(dest: str, endpoint: str | None = None) -> str:
    """Return the current manifest version: the newest penstock in the `_forebay` directory `dest`.

    Its tables read as `<that>/rows.arrow` and so on (see `forebay._table`), or the staged version
    `pinned` names.

    Raises:
        FileNotFoundError: `dest` holds no manifest."""
    dest = _slashes_local(dest).rstrip("/")
    pin = _PINNED.get().get(_pin_key(dest)) if _PINNED.get() else None
    if pin is not None:
        return pin
    v = versions(dest, endpoint)
    if not v:
        dataset = dest.removesuffix("/_forebay")
        raise FileNotFoundError(
            f"{dataset} has no forebay manifest (no {dest}): index its files first, with "
            "forebay.index.files (or forebay.index.lance, forebay.ingest.from_loader), or write "
            "the dataset with forebay.writer"
        )
    return version_path(dest, v[-1])


def current(d: str, endpoint: str | None = None) -> str:
    """Return `d` if it is a version (a penstock), else `manifest_path(d)`: its current version."""
    d = _slashes_local(d).rstrip("/")
    return d if d.endswith(".penstock") else manifest_path(d, endpoint)


def read_meta(dest: str, endpoint: str | None = None) -> JSON:
    """Return a manifest's metadata from `meta.arrow` and `columns.arrow` of its current version.

    `dest` is the `_forebay` directory, or a version.

    Returns:
        `{format_version, dataset_uri, dataset_version, rows, builder, blob_columns, scalar_columns,
        text_columns, category_columns, kinds, dtypes, row_keys, files}` (`category_columns`: string
        columns declared categories, `stage_manifest(categories=)`; `dtypes`: each number or bool
        scalar column's dtype as written, which rows.arrow may store narrower; `row_keys`: the rows'
        key digest, `row_key_digest`; `files`: the objects' sizes and modification times when it was
        written, `file_stamps`, for a local dataset).

    Raises:
        FileNotFoundError: No manifest there."""
    dest = current(dest, endpoint)
    m = _table.read(f"{dest}/{META_FILE}", endpoint)
    version = int(m["format_version"][0])
    if version != FORMAT_VERSION:
        raise ValueError(
            f"{dest}: manifest format version {version}: "
            f"this forebay reads version {FORMAT_VERSION} "
            "(index the dataset again, or prime it again)"
        )
    c = _table.read(f"{dest}/{COLUMNS_FILE}", endpoint)
    names, roles = _table.tolist(c["name"]), _table.tolist(c["role"])
    return {
        "format_version": version,
        "dataset_uri": _table.tolist(m["dataset_uri"])[0],
        "dataset_version": int(m["dataset_version"][0]),
        "rows": int(m["rows"][0]),
        "builder": _table.tolist(m["builder"])[0],
        "blob_columns": [n for n, r in zip(names, roles) if r == "blob"],
        "scalar_columns": [n for n, r in zip(names, roles) if r != "blob"],
        "text_columns": [n for n, r in zip(names, roles) if r == "text"],
        "category_columns": [n for n, r in zip(names, roles) if r == "category"],
        "kinds": decode_kinds(c),
        "dtypes": {
            n: d for n, r, d in zip(names, roles, _table.tolist(c["dtype"])) if r != "blob" and d
        },
        "row_keys": _table.tolist(m["row_keys"])[0] if "row_keys" in m else None,
        "files": _table.tolist(m["files"])[0] if "files" in m else None,
        "file_times": json.loads(_table.tolist(m["file_times"])[0]) if "file_times" in m else [],
        "classes": json.loads(_table.tolist(m["classes"])[0]) if "classes" in m else {},
    }


#: Grouped location index (`write_manifest(group_rows=)`): per group and blob column the chunk's
#: object and base offset; `index.arrow` lists the parts holding each row's offset and length.
GROUPS_FILE = "groups.arrow"
INDEX_FILE = "index.arrow"
#: Rows per index part (a multiple of the group size); a reader loads a part when it reaches it.
PART_ROWS = 1 << 20


def read_manifest(uri: str, endpoint: str | None = None) -> tuple[_table.Table, list[str], JSON]:
    """(rows table, objects, meta) of a dataset's manifest (local, s3, http)."""
    man = manifest_path(uri.rstrip("/") + "/_forebay", endpoint)
    rows = read_rows(man, endpoint)
    objects = list(_table.read(man + "/objects.arrow", endpoint)["path"])
    meta: JSON = read_meta(man, endpoint)
    return rows, objects, meta


def objects_at(objects: Iterable[str], built_from: str, now: str) -> list[str]:
    """`objects` of a dataset indexed at `built_from`, as names in the dataset's place `now`.

    `forebay_manifest::Manifest::objects_at` in Python."""
    old, new = store_root(built_from), store_root(now)
    if old == new:
        return list(objects)
    out: list[str] = []
    for o in objects:
        if o.startswith(old) and (not old or o[len(old) :] == "" or o[len(old) :].startswith("/")):
            rest = o[len(old) :] if old else "/" + o
            out.append((new + rest).lstrip("/"))
        else:
            out.append(o)
    return out


@dataclass
class GroupedIndex:
    """`grouped_index`'s tables: per group, and per part (first row, rows, shared rows or None)."""

    groups: dict[str, Any]
    parts: list[tuple[int, dict[str, Any], "dict[str, Any] | None"]]


def grouped_index(
    blobs: Mapping[str, tuple[Sequence[int], Sequence[int], Sequence[int]]], n: int, group_rows: int
) -> GroupedIndex:
    """Encode per-row locations as a per-group index and per-row parts.

    Per group and column: the object of the group's first row and the smallest offset of the group's
    rows in that object (the chunk's base). Per row: its offset from the base (u32) and its length
    (u32). A row whose value is in another object or more than 4 GiB past the base (a value shared
    with an earlier group) is listed in its part's shared table with its absolute location instead
    (its rel and len are 0)."""
    starts = np.arange(0, n, group_rows, dtype=np.int64)
    gid = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, n)))
    groups: dict[str, Any] = {"first_row": starts.astype(np.uint64)}
    rel_cols: dict[str, np.ndarray] = {}
    sh_row: list[np.ndarray] = []
    sh_col: list[np.ndarray] = []
    sh_o: list[np.ndarray] = []
    sh_off: list[np.ndarray] = []
    sh_len: list[np.ndarray] = []
    for ci, c in enumerate(blobs):
        o = np.asarray(blobs[c][0], np.int64)
        off = np.asarray(blobs[c][1], np.int64)
        ln = np.asarray(blobs[c][2], np.int64)
        g_obj = o[starts]
        same = o == g_obj[gid]
        cand = np.where(same, off, np.iinfo(np.int64).max)
        base = np.minimum.reduceat(cand, starts) if n else np.zeros(0, np.int64)
        rel = off - base[gid]
        ok = same & (rel >= 0) & (rel < (1 << 32))
        groups[f"{c}_object"] = g_obj.astype(np.uint32)
        groups[f"{c}_base"] = base.astype(np.uint64)
        rel_cols[f"{c}_rel"] = np.where(ok, rel, 0).astype(np.uint32)
        rel_cols[f"{c}_len"] = np.where(ok, ln, 0).astype(np.uint32)
        bad = np.flatnonzero(~ok)
        sh_row.append(bad)
        sh_col.append(np.full(len(bad), ci, np.int64))
        sh_o.append(o[bad])
        sh_off.append(off[bad])
        sh_len.append(ln[bad])
    s_row, s_col, s_o, s_off, s_len = (
        np.concatenate(x) for x in (sh_row, sh_col, sh_o, sh_off, sh_len)
    )
    per = max(group_rows, PART_ROWS // group_rows * group_rows)
    parts: list[tuple[int, dict[str, Any], dict[str, Any] | None]] = []
    for first in range(0, n, per):
        last = min(n, first + per)
        part = {k: v[first:last] for k, v in rel_cols.items()}
        m = (s_row >= first) & (s_row < last)
        shared = None
        if m.any():
            order = np.lexsort((s_col[m], s_row[m]))
            shared = {
                "row": s_row[m][order].astype(np.uint64),
                "column": s_col[m][order].astype(np.uint16),
                "object": s_o[m][order].astype(np.uint32),
                "offset": s_off[m][order].astype(np.uint64),
                "len": s_len[m][order].astype(np.uint32),
            }
        parts.append((first, part, shared))
    return GroupedIndex(groups, parts)


def grouped_locations(
    d: str, blob_columns: Sequence[str], endpoint: str | None = None
) -> dict[str, np.ndarray]:
    """Return per-row `{c}_object / _offset / _len` of the grouped manifest version in `d`.

    This is `grouped_index`'s inverse, for Python readers; `{}` when the manifest is not grouped."""
    try:
        g = _table.read(f"{d}/{GROUPS_FILE}", endpoint)
    except FileNotFoundError:
        return {}
    head = _table.read(f"{d}/{INDEX_FILE}", endpoint)
    firsts = np.asarray(g["first_row"], np.int64)
    parts = [
        (
            _table.read(f"{d}/index/part-{i:05d}.arrow", endpoint),
            _table.read(f"{d}/index/part-{i:05d}.shared.arrow", endpoint)
            if bool(head["shared"][i])
            else None,
        )
        for i in range(len(head["rows"]))
    ]
    n = int(np.sum(np.asarray(head["rows"], np.int64)))
    gid = np.searchsorted(firsts, np.arange(n), "right") - 1
    out: dict[str, np.ndarray] = {}
    for ci, c in enumerate(blob_columns):
        rel = np.concatenate([np.asarray(p[f"{c}_rel"], np.int64) for p, _ in parts])
        ln = np.concatenate([np.asarray(p[f"{c}_len"], np.int64) for p, _ in parts])
        obj = np.asarray(g[f"{c}_object"], np.int64)[gid]
        off = np.asarray(g[f"{c}_base"], np.int64)[gid] + rel
        for _, sh in parts:
            if sh is None:
                continue
            m = np.asarray(sh["column"], np.int64) == ci
            rr = np.asarray(sh["row"], np.int64)[m]
            obj[rr] = np.asarray(sh["object"], np.int64)[m]
            off[rr] = np.asarray(sh["offset"], np.int64)[m]
            ln[rr] = np.asarray(sh["len"], np.int64)[m]
        out[f"{c}_object"] = obj.astype(np.uint32)
        out[f"{c}_offset"] = off.astype(np.uint64)
        out[f"{c}_len"] = ln.astype(np.uint32)
    return out


def stage_manifest(
    dataset_uri: str,
    blobs: Mapping[str, tuple[Sequence[int], Sequence[int], Sequence[int]]],
    scalars: Mapping[str, Any],
    objects: Sequence[str],
    builder: str,
    out: str | None = None,
    endpoint: str | None = None,
    kinds: Mapping[str, "Kind | JSON"] | None = None,
    dataset_version: int = 0,
    group_rows: int | None = None,
    temp_dir: str | None = None,
    carry: "str | None | bool" = True,
    carry_endpoint: str | None = None,
    categories: Categories = (),
    texts: Sequence[str] = (),
    extra: Mapping[str, bytes] | None = None,
) -> "Staged":
    """Write a manifest version as a penstock, not yet published (`publish` makes it a version).

    blobs: {column: (object index list, offset list, length list)}; scalars: {column: list} (ints,
    floats, strings); objects: store-relative names. Published to `out`, else <dataset>/_forebay
    (s3: written to the bucket; http datasets need `out`, then serve it there). The penstock is
    staged on local disk: `_forebay/staging/<random>.penstock` for a local dataset, else in
    `temp_dir` (default: the system temp directory). Readers see the old version until `publish`.

    `carry`: the version whose kind corrections and annotation sets the new version keeps (see
    `forebay.annotations.carried`): `True` (the default) carries those of the output's current
    version, if any; a penstock URI (on `carry_endpoint`) carries another dataset's, as priming
    does; `None` carries nothing.

    `group_rows`: the rows are stored in groups of that many (primed and written datasets):
    locations are kept as a per-group index (`groups.arrow`) plus per-row offsets within each
    group's chunk in parts that readers load when they reach them (`index/`), instead of per-row
    object / offset / length columns in rows.arrow.

    `categories`: string columns declared categories (a path template's fields, `writer.Category`),
    recorded with the role `category`: attributes however many distinct values they have. A mapping
    also gives a column's class names in code order (None: their sorted order). `texts`:
    string columns declared text (`writer.Text`), stored in text.arrow however few distinct values
    they have. Other string columns are categories when at most half their values are distinct
    (`is_text_column`).

    `extra`: further tables of the version, by name (a primed version's `PROVENANCE_FILE`).

    Returns the staged version."""
    n = len(next(iter(blobs.values()))[0]) if blobs else len(next(iter(scalars.values())))
    rows: dict[str, Any] = {}
    required: list[str] = []
    clash = sorted(set(scalars) & set(locator_columns(blobs)))
    if clash:
        raise ValueError(
            f"the columns {clash} are named as the locations of a blob column "
            "(<column>_object, _offset, _len): rename them"
        )
    for name, (o, off, ln) in blobs.items():
        lens = np.asarray(ln, np.uint64)
        if len(lens) and int(lens.max()) >= 1 << 32:
            raise ValueError(f"{name}: a blob over 4 GiB")
        if group_rows:
            # Grouped: the index files.
            continue
        rows.update(_locations(name, o, off, lens, len(objects)))
        required += [k for k in (f"{name}_object", f"{name}_offset", f"{name}_len") if k in rows]
    for name, order in class_lists(categories).items():
        _check_classes(name, order, scalars.get(name, []))
    index = grouped_index(blobs, n, group_rows) if group_rows and blobs else None
    text: dict[str, Any] = {}
    # Each number column's dtype as written: rows.arrow may hold it narrower.
    dtypes: dict[str, str] = {}
    for name, v in scalars.items():
        col, row = _flat_lists(name, _scalar(v))
        if row:
            dt = np.result_type(*(x.dtype for x in col)).name
            of = {"codec": "raw", "dtype": dt, "shape": [None, *row]}
            kinds = {**(kinds or {}), name: of}
        if isinstance(col, np.ndarray) and col.dtype.kind in "biuf":
            dtypes[name] = col.dtype.name
        col = _narrow(col)
        (text if name in texts or (is_text_column(col) and name not in categories) else rows)[
            name
        ] = col
    scheme = split(dataset_uri)[0]
    if out is None and scheme in ("http", "https"):
        raise ValueError(
            "http(s) datasets are read-only: pass out= (then serve it as <dataset>/_forebay)"
        )
    base = _slashes_local(
        out
        or (
            os.path.join(split(dataset_uri)[2], "_forebay")
            if scheme == "file"
            else f"{dataset_uri.rstrip('/')}/_forebay"
        )
    ).rstrip("/")
    # Nothing else carries the row count: keep the text inline.
    if not rows and text:
        rows, text = text, {}
    members = _version_members(
        rows,
        required,
        text,
        objects,
        n,
        _read_root(dataset_uri, out),
        scheme,
        dataset_version,
        blobs,
        scalars,
        builder,
        kinds,
        dtypes,
        {c: class_lists(categories).get(c) for c in categories if c in scalars},
        index,
    )
    if carry is True:
        try:
            carry, carry_endpoint = manifest_path(base, endpoint), endpoint
        except FileNotFoundError:
            carry = None
    if isinstance(carry, str):
        from forebay.annotations import carried

        members.update(carried(carry, carry_endpoint, {**rows, **text}))
    members.update(extra or {})
    if split(base)[0] == "file":
        work = os.path.join(split(base)[2], "staging")
        os.makedirs(work, exist_ok=True)
    else:
        work = tempfile.mkdtemp(prefix="forebay-staged-", dir=temp_dir)
    path = _slashes_local(os.path.join(work, f"{os.urandom(8).hex()}.penstock"))
    with open(path, "wb") as f:
        f.write(_forebay.penstock_encode(list(members.items())))
    return Staged(base, path, n, builder, endpoint)


def _read_root(dataset_uri: str, out: str | None) -> str:
    """The root a manifest published to `out` is read under, its objects named from there.

    A manifest published beside the data (`out` None, or `<dataset>/_forebay`) is read under the
    dataset. One published elsewhere in the same store is read under its own root (`out` without its
    `_forebay`): its objects lie outside that root, so readers take their names as they are, rather
    than rebasing them as a moved dataset's. One published elsewhere to be served later at the
    dataset (an http dataset's `out`) keeps the dataset's."""
    if out is None:
        return dataset_uri
    o = _slashes_local(out).rstrip("/")
    root = o.rsplit("/", 1)[0] if o.rsplit("/", 1)[-1] == "_forebay" else o
    same_store = split(root)[:2] == split(dataset_uri)[:2]
    return root if same_store and store_root(root) != store_root(dataset_uri) else dataset_uri


@dataclass(frozen=True)
class Staged:
    """A manifest version staged as a local penstock, not yet published: readers do not see it.

    Attributes:
        base: The `_forebay` directory it will be published to.
        path: The staged penstock (a local file). `pinned(base, path)` lets Python readers check it
            first.
        rows: Its rows.
        builder: What wrote it.
        endpoint: The object-store endpoint."""

    base: str
    path: str
    rows: int
    builder: str
    endpoint: str | None = None

    @property
    def dir(self) -> str:
        """Where the staged version's tables are read (`<path>/rows.arrow` and so on)."""
        return self.path


def publish(staged: Staged) -> str:
    """Make a staged version current: claim the next version number, write `vNNNNNNNN.penstock`.

    The claim (`vNNNNNNNN.claim`, created only if absent) is the commit point between writers: of
    two racing for a number, the second takes the next. Readers see the version once its penstock
    exists, which happens at once: a rename on a local disk, a completed upload on an object store.

    Returns:
        The published penstock's URI."""
    base = _slashes_local(staged.base).rstrip("/")
    for _attempt in range(16):
        version = _next_number(base, staged.endpoint)
        if _claim(base, version, staged.endpoint):
            return _place(staged, version)
    raise RuntimeError(f"{base}: 16 commits raced this one; try again")


def _next_number(base: str, endpoint: str | None) -> int:
    return (_numbered(_names(base, endpoint), PENSTOCK, CLAIM) or [0])[-1] + 1


def _claim(base: str, version: int, endpoint: str | None) -> bool:
    """Claim version number `version` (create-only); `False` when another writer has it."""
    try:
        _table.put(f"{base}/v{version:08d}.claim", b"", endpoint, create=True)
        return True
    except FileExistsError:
        return False


def _place(staged: Staged, version: int) -> str:
    """Publish `staged` as the claimed version `version`."""
    base = _slashes_local(staged.base).rstrip("/")
    final = f"{base}/v{version:08d}.penstock"
    if split(base)[0] == "file":
        os.replace(staged.path, os.path.join(split(base)[2], f"v{version:08d}.penstock"))
        try:
            # The staging directory, once no other writer is using it.
            os.rmdir(os.path.dirname(staged.path))
        except OSError:
            pass
    else:
        with open(staged.path, "rb") as f:
            _table.put(final, f.read(), staged.endpoint)
        os.remove(staged.path)
        try:
            os.rmdir(os.path.dirname(staged.path))
        except OSError:
            pass
    return final


def version_members(version: str, endpoint: str | None = None) -> dict[str, bytes]:
    """A penstock version's members, `{name: bytes}` in file order (the marker left out)."""
    return {
        name: _table.get(f"{version}/{name}", endpoint)
        for name, _, _, _ in _forebay.penstock_index(version, endpoint)
        if name != "penstock"
    }


def _write_penstock(path: str, members: Mapping[str, bytes]) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(_forebay.penstock_encode(list(members.items())))
    os.replace(tmp, path)


def amend(
    dest: str, add: Mapping[str, bytes], endpoint: str | None = None, remove: Sequence[str] = ()
) -> str:
    """Add or replace tables of a manifest version.

    `remove` drops tables first: a name, or a prefix ending in `/` (an annotation set's earlier
    version).

    `dest` is a `_forebay` directory, or a version. A staged version (a local penstock not yet
    published, such as the one `pinned` names) is rewritten in place. A published version never
    changes: the newest version's tables and `add` are published as the next version. If another
    writer publishes first, the amendment is applied to that version instead, so no change is lost.

    Returns:
        The version that holds the tables."""
    version = current(dest, endpoint)
    base = version.rsplit("/", 1)[0]

    def merged(members: Mapping[str, bytes]) -> dict[str, bytes]:
        def dropped(name: str) -> bool:
            return any(name == r or (r.endswith("/") and name.startswith(r)) for r in remove)

        return {**{k: v for k, v in members.items() if not dropped(k)}, **add}

    # Staged: a local file of its own.
    if PENSTOCK.match(version.rsplit("/", 1)[1]) is None:
        _write_penstock(version, merged(version_members(version)))
        return version
    for _attempt in range(16):
        before = versions(base, endpoint)
        members = merged(version_members(version_path(base, before[-1]), endpoint))
        if split(base)[0] == "file":
            work = os.path.join(split(base)[2], "staging")
            os.makedirs(work, exist_ok=True)
        else:
            work = tempfile.mkdtemp(prefix="forebay-staged-")
        path = _slashes_local(os.path.join(work, f"{os.urandom(8).hex()}.penstock"))
        _write_penstock(path, members)
        meta = read_meta(path)
        staged = Staged(base, path, int(meta["rows"]), str(meta["builder"]), endpoint)
        number = _next_number(base, endpoint)
        if _claim(base, number, endpoint):
            if versions(base, endpoint) == before:
                return _place(staged, number)
            # (another version was published meanwhile: release the number and amend that one)
            _table.delete(f"{base}/v{number:08d}.claim", endpoint)
        os.remove(path)
    raise RuntimeError(f"{base}: 16 versions were published during this amendment; try again")


def _object_uri(dataset_uri: str, obj: str) -> str:
    """A store-relative object name (an `objects.arrow` entry) as a URI in the dataset's store."""
    scheme, store, _ = split(dataset_uri)
    if scheme == "file":
        return _slashes_local(os.path.join(os.sep, obj))
    return f"{scheme}://{store}/{obj}"


#: The least age, in seconds, at which files that no version names are of a write that was killed,
#: and not of one that is still running.
_ABANDONED_S = 86400.0


def prune(
    dataset_uri: str,
    keep: int = 1,
    min_age_s: float = 86400.0,
    dry_run: bool = False,
    endpoint: str | None = None,
    before: str | None = None,
) -> list[tuple[str, int]]:
    """Delete a dataset's old manifest versions and what only they used (`forebay.Dataset.prune`).

    `before`: delete every version before this one now, whatever `keep` and their age, and no later
    one. A replaced dataset's versions go this way.

    Returns:
        `(uri, bytes)` of each object deleted (or, with `dry_run`, that would be)."""
    import time

    if keep < 1:
        raise ValueError("prune keeps at least the newest version (keep >= 1)")
    root = _slashes_local(dataset_uri).rstrip("/")
    base = f"{root}/_forebay"
    listed = {p: (n, t) for p, n, t in _table.listing_modified(base, endpoint)}
    published = _numbered(listed, PENSTOCK)
    if not published:
        return []
    now = time.time_ns()
    kept = set(published[-keep:])
    if before is not None:
        m = PENSTOCK.match(before.rstrip("/").rsplit("/", 1)[1])
        assert m is not None
        kept = {v for v in published if v >= int(m.group(1))}
        if not kept:
            return []
    for i, v in enumerate(published[:-keep]):
        # (kept until its successor has been current for min_age: a job may still be reading it)
        successor = published[i + 1]
        if before is None and now - listed[f"v{successor:08d}.penstock"][1] < min_age_s * 1e9:
            kept.add(v)
    gone = [v for v in published if v not in kept]
    out: list[tuple[str, int]] = [
        (version_path(base, v), listed[f"v{v:08d}.penstock"][0]) for v in gone
    ]

    def used(versions: Iterable[int], table: str, column: str) -> set[str]:
        names: set[str] = set()
        for v in versions:
            version = version_path(base, v)
            try:
                found = [
                    str(x)
                    for x in _table.tolist(_table.read(f"{version}/{table}", endpoint)[column])
                ]
            except FileNotFoundError:
                continue
            if table == "objects.arrow":
                # (as named where the dataset is now, had it been moved)
                found = objects_at(found, str(read_meta(version, endpoint)["dataset_uri"]), root)
            names.update(found)
        return names

    # Unused media forebay wrote, under data/ and labels/ only: files indexed in place stay, in a
    # directory of the name data/ too.
    from forebay._output import WRITTEN

    live = {_object_uri(root, o) for o in used(kept, "objects.arrow", "path")}
    dead: dict[str, int] = {}
    if gone:
        for o in sorted({_object_uri(root, o) for o in used(gone, "objects.arrow", "path")} - live):
            if o.startswith(f"{root}/data/") and WRITTEN.match(o[len(root) + len("/data/") :]):
                dead[o] = _size_or_zero(o, endpoint)
        live_labels = used(kept, "labels.arrow", "path")
        for rel in sorted(used(gone, "labels.arrow", "path") - live_labels):
            if rel.startswith("labels/"):
                out.append((f"{root}/{rel}", _size_or_zero(f"{root}/{rel}", endpoint)))
    # The files of a write that was killed: no version names them, and the write's last file is old.
    # The files of one write share its name.
    writes: dict[str, list[tuple[str, int, int]]] = {}
    try:
        data = _table.listing_modified(f"{root}/data", endpoint)
    except FileNotFoundError:
        data = []
    for p, n, t in data:
        if (w := WRITTEN.match(p)) is not None and w["id"]:
            writes.setdefault(w["id"], []).append((f"{root}/data/{p}", n, t))
    named = {w["id"] for o in live if (w := WRITTEN.match(o[len(root) + len("/data/") :]))}
    for write, files in writes.items():
        # (a file beside a named one, such as an index no column reads, goes with the write)
        whole = any(o in dead for o, _, _ in files)
        old = now - max(t for _, _, t in files) >= max(min_age_s, _ABANDONED_S) * 1e9
        if write not in named and (whole or old):
            dead.update({o: n for o, n, _ in files})
    out += sorted(dead.items())
    # Claims below the oldest kept version (their numbers can no longer be taken).
    oldest = min(kept)
    out += [
        (f"{base}/{p}", n)
        for p, (n, _) in listed.items()
        if (m := CLAIM.match(p)) is not None and int(m.group(1)) < oldest
    ]
    # A finished prime's working state: its media files are the newest version's.
    prime = [(p, n) for p, (n, _) in listed.items() if p.startswith("prime/")]
    if "prime/spec.arrow" in listed:
        fp = str(_table.tolist(_table.read(f"{base}/prime/spec.arrow", endpoint)["fingerprint"])[0])
        newest = used([published[-1]], "objects.arrow", "path")
        if any(f"/data/{fp[:16]}-" in "/" + o for o in newest):
            out += [(f"{base}/{p}", n) for p, n in prime]
    # Staged versions a writer left behind (a local dataset's staging directory), as old as min_age.
    out += [
        (f"{base}/{p}", n)
        for p, (n, t) in listed.items()
        if p.startswith("staging/") and now - t >= min_age_s * 1e9
    ]
    if not dry_run:
        # Media before the versions that name them: an interrupted prune finds the rest again.
        for uri, _ in reversed(out):
            _table.delete(uri, endpoint)
        # Local directories left empty; an object store has none.
        if split(base)[0] == "file":
            for d in ("prime/done", "prime/stage", "prime", "staging"):
                try:
                    os.rmdir(os.path.join(split(base)[2], d))
                except OSError:
                    pass
            for d in {os.path.dirname(o) for o in dead}:
                try:
                    os.rmdir(d)
                except OSError:
                    pass
    return out


def _size_or_zero(uri: str, endpoint: str | None) -> int:
    try:
        return _table.size(uri, endpoint)
    except FileNotFoundError:
        return 0


def withdraw(version: str, endpoint: str | None = None) -> None:
    """Delete a published version's penstock, so the one before is current again.

    Readers that opened it in the meantime keep what they read; its number stays claimed."""
    _table.delete(version.rstrip("/"), endpoint)


def write_manifest(
    dataset_uri: str,
    blobs: Mapping[str, tuple[Sequence[int], Sequence[int], Sequence[int]]],
    scalars: Mapping[str, Any],
    objects: Sequence[str],
    builder: str,
    out: str | None = None,
    endpoint: str | None = None,
    kinds: Mapping[str, "Kind | JSON"] | None = None,
    dataset_version: int = 0,
    group_rows: int | None = None,
    categories: Categories = (),
    texts: Sequence[str] = (),
    extra: Mapping[str, bytes] | None = None,
) -> str:
    """Write a manifest and publish it (`stage_manifest`, then `publish`).

    Returns the published penstock's URI."""
    return publish(
        stage_manifest(
            dataset_uri,
            blobs,
            scalars,
            objects,
            builder,
            out,
            endpoint,
            kinds,
            dataset_version,
            group_rows,
            categories=categories,
            texts=texts,
            extra=extra,
        )
    )


def write_indexed(
    dataset_uri: str,
    blobs: Mapping[str, tuple[Sequence[int], Sequence[int], Sequence[int]]],
    scalars: Mapping[str, Any],
    objects: Sequence[str],
    builder: str,
    out: str | None = None,
    endpoint: str | None = None,
    kinds: Mapping[str, "Kind | JSON"] | None = None,
    dataset_version: int = 0,
    rows: int | None = None,
    categories: Categories = (),
) -> "Indexed":
    """`write_manifest`, returning an indexer's result: the dataset and the published version.

    Raises:
        ValueError: There are no rows."""
    from forebay._indexed import indexed

    if rows is None:
        first = next(iter(blobs.values()), None)
        rows = len(first[0]) if first is not None else len(next(iter(scalars.values()), []))
    if not rows:
        raise ValueError(f"{builder}: there are no samples in what was given")
    path = write_manifest(
        dataset_uri,
        blobs,
        scalars,
        objects,
        builder,
        out,
        endpoint,
        kinds,
        dataset_version,
        categories=categories,
    )
    return indexed(dataset_uri, path, rows, tuple(blobs) + tuple(scalars), out, endpoint)


def _version_members(
    rows: Mapping[str, Any],
    required: Sequence[str],
    text: Mapping[str, Any],
    objects: Sequence[str],
    n: int,
    dataset_uri: str,
    scheme: str,
    dataset_version: int,
    blobs: Mapping[str, Any],
    scalars: Mapping[str, Any],
    builder: str,
    kinds: Mapping[str, "Kind | JSON"] | None,
    dtypes: Mapping[str, str],
    categories: Categories,
    index: "GroupedIndex | None" = None,
) -> dict[str, bytes]:
    """One manifest version's tables, `{member name: Arrow IPC bytes}`, in the penstock's order."""
    members: dict[str, bytes] = {}

    def put(name: str, data: bytes) -> None:
        members[name] = data

    if index is not None:
        put(GROUPS_FILE, _table.encode(index.groups))
        heads: dict[str, list[Any]] = {"first_row": [], "rows": [], "shared": []}
        for i, (first, part, shared) in enumerate(index.parts):
            put(f"index/part-{i:05d}.arrow", _table.encode(part))
            if shared is not None:
                put(f"index/part-{i:05d}.shared.arrow", _table.encode(shared))
            heads["first_row"].append(first)
            heads["rows"].append(len(next(iter(part.values()))))
            heads["shared"].append(shared is not None)
        put(
            INDEX_FILE,
            _table.encode(
                {
                    "first_row": np.asarray(heads["first_row"], np.uint64),
                    "rows": np.asarray(heads["rows"], np.uint64),
                    "shared": np.asarray(heads["shared"], bool),
                }
            ),
        )
        # rows.arrow carries the row count: the row number.
        if not rows:
            rows = {"_row": np.arange(n, dtype=np.uint64)}
    put("rows.arrow", _table.encode(rows, required=required))
    if text:
        put(TEXT_FILE, _table.encode(text, batch_rows=TEXT_BATCH))
    stamps = file_stamps(dataset_uri, objects)
    sizes = {} if stamps is None else {"size": stamps.sizes}
    put("objects.arrow", _table.encode({"path": list(objects), **sizes}, required=["path"]))
    put(
        "fragments.arrow",
        _table.encode(
            {
                "fragment_id": np.zeros(1, np.uint64),
                "first_row": np.zeros(1, np.uint64),
                "rows": np.asarray([n], np.uint64),
            },
            required=["fragment_id", "first_row", "rows"],
        ),
    )
    meta: JSON = {
        "dataset_uri": dataset_uri if scheme != "file" else split(dataset_uri)[2],
        "dataset_version": int(dataset_version),
        "blob_columns": list(blobs),
        "scalar_columns": list(scalars),
        "rows": n,
        "text_columns": list(text),
        "category_columns": list(categories),
        "classes": class_lists(categories),
        "builder": builder,
        "row_keys": row_key_digest({**scalars, **rows}),
        "kinds": {c: _kind_json(k) for c, k in (kinds or {}).items()},
        "dtypes": dict(dtypes),
        "files": None if stamps is None else stamps.digest,
        "file_times": None if stamps is None else stamps.times,
    }
    mb, cb = encode_meta(meta)
    put(COLUMNS_FILE, cb)
    put(META_FILE, mb)
    return members

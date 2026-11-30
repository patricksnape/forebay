"""Shared helpers for the indexing tools: URIs, listing, ranged file objects and manifest writing.

A forebay manifest (rows.arrow, objects.arrow, fragments.arrow, meta.arrow, columns.arrow under <dataset>/_forebay)
names objects relative to the store root of the dataset URI (forebay_manifest::store_root): local
paths without the leading '/', s3:// keys within the bucket, http(s):// URL paths. Every
object of one dataset lives in the dataset's store (one transport per dataset).
"""
from __future__ import annotations

import fnmatch
import io
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import IO, TYPE_CHECKING, Any

import numpy as np

from forebay import _table
from forebay._typing import JSON

if TYPE_CHECKING:
    from forebay.kinds import Kind


def split(uri: str) -> tuple[str, str, str]:
    """Split `uri` into (scheme, store, key).

    ("file", "", "/abs/path") | ("s3", bucket, key) |
    ("http"/"https", host[:port], path without leading '/')."""
    if "://" not in uri or uri.startswith("file://"):
        p = uri[len("file://"):] if uri.startswith("file://") else uri
        return "file", "", os.path.abspath(p)
    scheme, rest = uri.split("://", 1)
    store, _, key = rest.partition("/")
    return scheme, store, key


def _slashes(key: str) -> str:
    """A local key with '/' separators (manifests name objects with '/'; Windows' own separator differs)."""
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
        return [(p, os.path.getsize(p)) for p in sorted(glob.glob(key, recursive=True)) if os.path.isfile(p)]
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
    """Byte sizes of objects (local stat, s3 metadata, http HEAD)."""
    if not uris:
        return []
    scheme = split(uris[0])[0]
    if scheme == "file":
        return [os.path.getsize(split(u)[2]) for u in uris]
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(lambda u: _table.size(u, endpoint), uris))


#: Ranged requests and bytes fetched by open_ranged readers in this process (tests / reports).
RANGED_STATS: dict[str, int] = {"requests": 0, "bytes": 0}


class _Ranged(io.RawIOBase):
    """A seekable read-only file over `read_at(offset, n) -> bytes` with a read-ahead block.

    So
    header scans (tar, zip, TFRecord) cost one ranged request per `block` bytes, not per header.
    A read that jumps well past the buffer (a scan skipping a member's data) fetches only
    `small` bytes ahead: headers between large members cost a small request each, not a block."""

    def __init__(self, read_at: Callable[[int, int], bytes], size: int, block: int = 1 << 20, small: int = 16 << 10) -> None:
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

    def readinto(self, b: Any) -> int:  # (b: any writable buffer; RawIOBase's own parameter is Any)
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
        data = self.buf[k:k + n]
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def read_rows(manifest_dir: str, endpoint: str | None = None) -> _table.Table:
    """A manifest's rows as one table.

    rows.arrow (locations, numeric / category columns) with text.arrow's columns added
    (high-cardinality strings). The way to read a manifest's table: the files' split is a storage detail."""
    rows = _table.read(manifest_dir.rstrip("/") + "/rows.arrow", endpoint)
    t = read_text_table(manifest_dir, endpoint)
    if t is not None:
        rows.update(t)
    return rows


def read_text_table(manifest_dir: str, endpoint: str | None = None,
                    columns: Sequence[str] | None = None) -> _table.Table | None:
    """The manifest's text.arrow as a table (the named columns), or None if the manifest has none."""
    try:
        return _table.read(manifest_dir.rstrip("/") + "/" + TEXT_FILE, endpoint, columns)
    except FileNotFoundError:
        return None


def deflated_name(zip_object: str, offset: int, length: int) -> str:
    """Virtual object name of a deflate-compressed zip member.

    Its compressed bytes at
    [offset, offset + length) of the zip: readers inflate it (forebay_io::InflateTransport)."""
    return f"{zip_object}#deflate@{offset}+{length}"


def open_ranged(uri: str, endpoint: str | None = None, block: int = 1 << 20) -> IO[bytes]:
    """A seekable binary file over `uri` (local, s3, http), read with ranged requests of at least `block` bytes.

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
            raise ValueError(f"{u} is not in the dataset's store ({dataset_uri}): one dataset reads one "
                             f"store (bucket / host / filesystem)")


def object_name(uri: str) -> str:
    """The store-relative object name of `uri`."""
    s, _, key = split(uri)
    return (_slashes(key) if s == "file" else key).lstrip("/")


#: High-cardinality string columns (captions, prompts, transcripts, paths) live here, zstd-compressed
#: (~3x smaller at rest and on the wire); rows.arrow keeps the location / numeric / category columns
#: uncompressed so readers can memory-map it zero-copy. Readers merge the two (old manifests have no
#: text.arrow: everything is in rows.arrow).
TEXT_FILE = "text.arrow"
TEXT_BATCH = 65536


def is_text_column(a: Any) -> bool:
    """A string column of mostly distinct values (not a category), or lists of strings: stored in text.arrow."""
    if isinstance(a, np.ndarray) and a.dtype.kind not in "OUS" or len(a) == 0:
        return False
    vals = list(a)
    if any(isinstance(x, list) for x in vals):
        return all(x is None or (isinstance(x, list) and all(isinstance(y, str) for y in x)) for x in vals)
    if not all(x is None or isinstance(x, str) for x in vals) or all(x is None for x in vals):
        return False
    return len(set(vals)) > 0.5 * len(vals)


def _scalar(v: Any) -> Any:
    """A manifest scalar column as a table column.

    From a list, NumPy array or Arrow array of numbers, booleans or strings: numbers with missing values
    become float64 with NaN, strings stay strings."""
    if hasattr(v, "to_pylist"):  # (an Arrow array from a caller that has pyarrow)
        v = v.to_pylist()
    if isinstance(v, np.ndarray) and v.dtype != object:
        return [str(x) for x in v.tolist()] if v.dtype.kind in "US" else v
    vals = list(v)
    present = [x for x in vals if x is not None]
    if not present or all(isinstance(x, str) for x in present):
        return vals
    if all(isinstance(x, (list, tuple, np.ndarray)) for x in present):
        if all(isinstance(y, str) for x in present for y in x):  # lists of strings (several captions per row)
            return [None if x is None else [str(y) for y in x] for x in vals]
        return [np.asarray([] if x is None else x) for x in vals]  # lists of numbers (boxes, keyframes)
    if all(isinstance(x, (bool, np.bool_)) for x in present) and len(present) == len(vals):
        return np.asarray(vals, bool)
    if all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in present) and len(present) == len(vals):
        return np.asarray(vals, np.int64)
    if all(isinstance(x, (int, float, np.integer, np.floating)) for x in present):
        return np.asarray([np.nan if x is None else float(x) for x in vals], np.float64)
    return [None if x is None else str(x) for x in vals]


#: The manifest's metadata (one row) and its columns (one row each), Arrow IPC like the rest of it.
META_FILE = "meta.arrow"
COLUMNS_FILE = "columns.arrow"
#: Kind corrections recorded by `forebay.set_kinds` (the manifest is untouched).
KINDS_FILE = "kinds.arrow"
#: Version 2: metadata in Arrow (meta.arrow + columns.arrow); version 1 kept it in a JSON file.
FORMAT_VERSION = 2


def encode_kinds(kinds: Mapping[str, JSON | None]) -> dict[str, Any]:
    """Columns of a kinds table (name, codec, kind_role, dtype, ndim, shape) from `{column: Kind.as_dict()}`.

    A shape is a list and its `ndim`; ndim -1 is no shape (a scalar tensor is ndim 0)."""
    names = list(kinds)
    ks = [kinds[c] or {} for c in names]
    return {"name": names, "codec": [k.get("codec") for k in ks], "kind_role": [k.get("role") for k in ks],
            "dtype": [k.get("dtype") for k in ks],
            "ndim": np.asarray([-1 if k.get("shape") is None else len(k["shape"]) for k in ks], np.int32),
            "shape": [np.asarray(k.get("shape") or [], np.int64) for k in ks]}


def decode_kinds(t: Mapping[str, Any]) -> dict[str, JSON]:
    """`{column: Kind.as_dict()}` from a kinds table (`encode_kinds`'s inverse); rows without a codec are skipped."""
    out: dict[str, JSON] = {}
    shapes = _table.tolist(t["shape"])
    for i, c in enumerate(_table.tolist(t["name"])):
        codec = _table.tolist(t["codec"])[i]
        if codec is None:
            continue
        nd = int(t["ndim"][i])
        out[c] = {"codec": codec, "role": _table.tolist(t["kind_role"])[i], "dtype": _table.tolist(t["dtype"])[i],
                  "shape": None if nd < 0 else [int(x) for x in shapes[i]]}
    return out


def encode_meta(meta: Mapping[str, Any]) -> tuple[bytes, bytes]:
    """`(meta.arrow, columns.arrow)` of a manifest's metadata, the dict `read_meta` returns."""
    m = {"format_version": np.asarray([FORMAT_VERSION], np.uint32), "dataset_uri": [str(meta["dataset_uri"])],
         "dataset_version": np.asarray([int(meta.get("dataset_version", 0))], np.uint64),
         "rows": np.asarray([int(meta["rows"])], np.uint64), "builder": [str(meta.get("builder", ""))]}
    blobs, text = list(meta.get("blob_columns", [])), set(meta.get("text_columns", []))
    names = blobs + [c for c in meta.get("scalar_columns", []) if c not in blobs]
    roles = ["blob" if c in blobs else "text" if c in text else "scalar" for c in names]
    kinds = meta.get("kinds") or {}
    k = encode_kinds({c: kinds.get(c) for c in names})
    cols = {"name": names, "role": roles, **{c: v for c, v in k.items() if c != "name"}}
    return _table.encode(m), _table.encode(cols)


def read_meta(dest: str, endpoint: str | None = None) -> JSON:
    """A manifest's metadata from `<dest>/meta.arrow` and `<dest>/columns.arrow` (dest: the `_forebay` directory).

    Returns:
        `{format_version, dataset_uri, dataset_version, rows, builder, blob_columns, scalar_columns, text_columns,
        kinds}`.

    Raises:
        FileNotFoundError: No manifest there.
        ValueError: The manifest predates format 2 (its metadata is a JSON file): rebuild it, or convert it with
            `python -m forebay.tools.upgrade_manifest`."""
    dest = dest.rstrip("/")
    try:
        m = _table.read(f"{dest}/{META_FILE}", endpoint)
    except FileNotFoundError:
        try:
            _table.size(f"{dest}/meta.json", endpoint)
        except (FileNotFoundError, OSError):
            raise FileNotFoundError(f"{dest}: no forebay manifest") from None
        raise ValueError(f"{dest}: a manifest from an older forebay (meta.json): rebuild it, or convert it with "
                         f"python -m forebay.tools.upgrade_manifest {dest}") from None
    c = _table.read(f"{dest}/{COLUMNS_FILE}", endpoint)
    names, roles = _table.tolist(c["name"]), _table.tolist(c["role"])
    return {"format_version": int(m["format_version"][0]), "dataset_uri": _table.tolist(m["dataset_uri"])[0],
            "dataset_version": int(m["dataset_version"][0]), "rows": int(m["rows"][0]),
            "builder": _table.tolist(m["builder"])[0],
            "blob_columns": [n for n, r in zip(names, roles) if r == "blob"],
            "scalar_columns": [n for n, r in zip(names, roles) if r != "blob"],
            "text_columns": [n for n, r in zip(names, roles) if r == "text"],
            "kinds": decode_kinds(c)}


def write_manifest(dataset_uri: str, blobs: Mapping[str, tuple[Sequence[int], Sequence[int], Sequence[int]]],
                   scalars: Mapping[str, Any], objects: Sequence[str], builder: str,
                   out: str | None = None, endpoint: str | None = None,
                   kinds: Mapping[str, "Kind | JSON"] | None = None, dataset_version: int = 0) -> str:
    """Write a manifest.

    blobs: {column: (object index list, offset list, length list)}; scalars:
    {column: list} (ints, floats, strings); objects: store-relative names. Written to `out`, else
    <dataset>/_forebay (s3: written to the bucket; http datasets need `out`, then serve it there).
    Returns where it was written."""
    n = len(next(iter(blobs.values()))[0]) if blobs else len(next(iter(scalars.values())))
    rows: dict[str, Any] = {}
    required: list[str] = []
    for name, (o, off, ln) in blobs.items():
        lens = np.asarray(ln, np.uint64)
        if len(lens) and int(lens.max()) >= 1 << 32:
            raise ValueError(f"{name}: a blob over 4 GiB")
        rows[f"{name}.object"] = np.asarray(o, np.uint32)
        rows[f"{name}.offset"] = np.asarray(off, np.uint64)
        rows[f"{name}.len"] = lens.astype(np.uint32)
        required += [f"{name}.object", f"{name}.offset", f"{name}.len"]
    text: dict[str, Any] = {}
    for name, v in scalars.items():
        col = _scalar(v)
        (text if is_text_column(col) else rows)[name] = col
    scheme = split(dataset_uri)[0]
    if out is None and scheme in ("http", "https"):
        raise ValueError("http(s) datasets are read-only: pass out= (then serve it as <dataset>/_forebay)")
    dest = (out or (os.path.join(split(dataset_uri)[2], "_forebay") if scheme == "file"
                    else f"{dataset_uri.rstrip('/')}/_forebay")).rstrip("/")
    if not rows and text:  # nothing else to carry the row count: keep the text inline
        rows, text = text, {}
    def put(name: str, data: bytes) -> None:
        _table.put(f"{dest}/{name}", data, endpoint)

    put("rows.arrow", _table.encode(rows, required=required))
    if text:
        put(TEXT_FILE, _table.encode(text, batch_rows=TEXT_BATCH))
    elif split(dest)[0] == "file" and os.path.exists(os.path.join(split(dest)[2], TEXT_FILE)):
        os.unlink(os.path.join(split(dest)[2], TEXT_FILE))
    put("objects.arrow", _table.encode({"path": list(objects)}, required=["path"]))
    put("fragments.arrow", _table.encode({"fragment_id": np.zeros(1, np.uint64), "first_row": np.zeros(1, np.uint64),
                                          "rows": np.asarray([n], np.uint64)},
                                         required=["fragment_id", "first_row", "rows"]))
    meta: JSON = {"dataset_uri": dataset_uri if scheme != "file" else split(dataset_uri)[2],
                  "dataset_version": int(dataset_version), "blob_columns": list(blobs), "scalar_columns": list(scalars), "rows": n,
                  "text_columns": list(text), "builder": builder,
                  "kinds": {c: (k.as_dict() if hasattr(k, "as_dict") else k) for c, k in (kinds or {}).items()}}
    mb, cb = encode_meta(meta)
    put(COLUMNS_FILE, cb)
    put(META_FILE, mb)  # (last: a manifest is complete once its meta.arrow exists)
    return dest

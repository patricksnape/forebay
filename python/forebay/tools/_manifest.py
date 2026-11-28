"""Shared helpers for the indexing tools: URIs, listing, ranged file objects and manifest writing.

A forebay manifest (rows.arrow, objects.arrow, fragments.arrow, meta.json under <dataset>/_forebay)
names objects relative to the store root of the dataset URI (forebay_manifest::store_root): local
paths without the leading '/', s3:// keys within the bucket, http(s):// URL paths. Every
object of one dataset lives in the dataset's store (one transport per dataset).
"""
from __future__ import annotations

import fnmatch
import io
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import IO, TYPE_CHECKING, Any

from forebay._typing import JSON

if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.fs as pafs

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


def store_root(uri: str) -> str:
    """forebay_manifest::store_root."""
    s, _, key = split(uri)
    return key.strip("/") if s != "file" else key.strip("/")


def _pa_fs(scheme: str, endpoint: str | None = None, region: str | None = None) -> pafs.FileSystem:
    import pyarrow.fs as pafs

    if scheme == "s3":
        kw: dict[str, Any] = {}
        if endpoint:
            kw["endpoint_override"] = endpoint
            kw["scheme"] = "http" if endpoint.startswith("http://") else "https"
        if region:
            kw["region"] = region
        return pafs.S3FileSystem(**kw)
    if scheme != "file":
        raise ValueError(f"unsupported scheme {scheme}:// (local paths, s3://, http(s)://)")
    return pafs.LocalFileSystem()


def list_files(pattern: str, endpoint: str | None = None) -> list[tuple[str, int]]:
    """(uri, size) of the files matching a glob (`**` recursive), local or s3://, sorted."""
    import glob

    scheme, store, key = split(pattern)
    if scheme == "file":
        return [(p, os.path.getsize(p)) for p in sorted(glob.glob(key, recursive=True)) if os.path.isfile(p)]
    if scheme in ("http", "https"):
        raise ValueError("http(s) cannot be listed: pass a list of URLs (or a text file of them)")
    import pyarrow.fs as pafs

    fs = _pa_fs(scheme, endpoint)
    base = key.split("*")[0].split("?")[0].split("[")[0].rsplit("/", 1)[0]
    out = []
    for i in fs.get_file_info(pafs.FileSelector(f"{store}/{base}", recursive=True, allow_not_found=True)):
        if i.type == pafs.FileType.File:
            k = i.path[len(store) + 1:]
            # `**/` also matches zero directories (as glob's recursive=True does locally).
            if fnmatch.fnmatch(k, key) or fnmatch.fnmatch(k, key.replace("**/", "")):
                out.append((f"{scheme}://{store}/{k}", i.size))
    return sorted(out)


def sizes(uris: Sequence[str], endpoint: str | None = None, threads: int = 32) -> list[int]:
    """Byte sizes of objects (local stat, s3 metadata, http HEAD)."""
    if not uris:
        return []
    scheme = split(uris[0])[0]
    if scheme == "file":
        return [os.path.getsize(split(u)[2]) for u in uris]
    if scheme in ("http", "https"):
        import urllib.request

        def head(u: str) -> int:
            with urllib.request.urlopen(urllib.request.Request(u, method="HEAD")) as r:
                return int(r.headers["Content-Length"])

        with ThreadPoolExecutor(threads) as ex:
            return list(ex.map(head, uris))
    fs = _pa_fs(scheme, endpoint)
    infos = fs.get_file_info([u.split("://", 1)[1] for u in uris])
    return [i.size for i in infos]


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


def read_rows(manifest_dir: str, endpoint: str | None = None) -> pa.Table:
    """A manifest's rows as one pyarrow Table.

    rows.arrow (locations, numeric / category columns)
    with text.arrow's columns appended (high-cardinality strings). The way to read a manifest's
    table: the files' split is a storage detail."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    with open_ranged(manifest_dir.rstrip("/") + "/rows.arrow", endpoint) as f:
        rows = ipc.open_file(pa.BufferReader(f.read())).read_all()
    t = read_text_table(manifest_dir, endpoint)
    if t is not None:
        for c in t.column_names:
            rows = rows.append_column(c, t.column(c))
    return rows


def read_text_table(manifest_dir: str, endpoint: str | None = None, columns: Sequence[str] | None = None) -> pa.Table | None:
    """The manifest's text.arrow (a pyarrow Table; None if the manifest has none), decompressed."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    uri = manifest_dir.rstrip("/") + "/" + TEXT_FILE
    scheme, _, key = split(uri)
    if scheme == "file":
        if not os.path.exists(key):
            return None
        t = ipc.open_file(pa.memory_map(key)).read_all()
    else:
        try:
            with open_ranged(uri, endpoint, block=8 << 20) as f:
                t = ipc.open_file(pa.BufferReader(f.read())).read_all()
        except (OSError, FileNotFoundError) as e:
            if "404" in str(e) or "not found" in str(e).lower() or isinstance(e, FileNotFoundError):
                return None
            raise
    return t.select(columns) if columns is not None else t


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
    if scheme in ("http", "https"):
        import urllib.request

        with urllib.request.urlopen(urllib.request.Request(uri, method="HEAD")) as r:
            size = int(r.headers["Content-Length"])

        def read_at(off: int, n: int) -> bytes:
            req = urllib.request.Request(uri, headers={"Range": f"bytes={off}-{off + n - 1}"})
            with urllib.request.urlopen(req) as r:
                data: bytes = r.read()
                return data

        return io.BufferedReader(_Ranged(read_at, size, block), buffer_size=8 << 10)
    f = _pa_fs(scheme, endpoint).open_input_file(f"{store}/{key}")

    def read_at_pa(off: int, n: int) -> bytes:
        b = f.read_at(n, off)
        out: bytes = b if isinstance(b, bytes) else b.to_pybytes()
        return out

    return io.BufferedReader(_Ranged(read_at_pa, f.size(), block),
                             buffer_size=8 << 10)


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
    return key.lstrip("/")


#: High-cardinality string columns (captions, prompts, transcripts, paths) live here, zstd-compressed
#: (~3x smaller at rest and on the wire); rows.arrow keeps the location / numeric / category columns
#: uncompressed so readers can memory-map it zero-copy. Readers merge the two (old manifests have no
#: text.arrow: everything is in rows.arrow).
TEXT_FILE = "text.arrow"
TEXT_BATCH = 65536


def is_text_column(a: pa.Array | pa.ChunkedArray) -> bool:
    """A string column of mostly distinct values (not a category): stored in text.arrow."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if not (pa.types.is_string(a.type) or pa.types.is_large_string(a.type)) or len(a) == 0:
        return False
    distinct: int = pc.count_distinct(a).as_py()
    return distinct > 0.5 * len(a)


def write_manifest(dataset_uri: str, blobs: Mapping[str, tuple[Sequence[int], Sequence[int], Sequence[int]]],
                   scalars: Mapping[str, Any], objects: Sequence[str], builder: str,
                   out: str | None = None, endpoint: str | None = None,
                   kinds: Mapping[str, "Kind | JSON"] | None = None) -> str:
    """Write a manifest.

    blobs: {column: (object index list, offset list, length list)}; scalars:
    {column: list} (ints, floats, strings); objects: store-relative names. Written to `out`, else
    <dataset>/_forebay (uploaded for s3; http datasets need `out`, then serve it there).
    Returns where it was written."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    n = len(next(iter(blobs.values()))[0]) if blobs else len(next(iter(scalars.values())))
    fields, arrays = [], []
    for name, (o, off, ln) in blobs.items():
        if max(ln, default=0) >= 1 << 32:
            raise ValueError(f"{name}: a blob over 4 GiB")
        for suffix, typ, v in ((".object", pa.uint32(), o), (".offset", pa.uint64(), off), (".len", pa.uint32(), ln)):
            fields.append(pa.field(name + suffix, typ, nullable=False))
            arrays.append(pa.array(v, typ))
    tfields, tarrays = [], []
    for name, v in scalars.items():
        a = v if isinstance(v, (pa.Array, pa.ChunkedArray)) else pa.array(v)
        if isinstance(a, pa.ChunkedArray):
            a = a.combine_chunks()
        if pa.types.is_null(a.type):
            a = pa.array(v, pa.string())
        if is_text_column(a):
            tfields.append(pa.field(name, a.type))
            tarrays.append(a)
            continue
        fields.append(pa.field(name, a.type))
        arrays.append(a)
    scheme = split(dataset_uri)[0]
    if out is None and scheme in ("http", "https"):
        raise ValueError("http(s) datasets are read-only: pass out= (then serve it as <dataset>/_forebay)")
    local = out or (os.path.join(split(dataset_uri)[2], "_forebay") if scheme == "file"
                    else tempfile.mkdtemp(prefix="forebay-manifest-"))
    os.makedirs(local, exist_ok=True)
    if not fields and tarrays:  # nothing else to carry the row count: keep the text inline
        fields, arrays, tfields, tarrays = tfields, tarrays, [], []
    tbl = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    zstd = ipc.IpcWriteOptions(compression="zstd")  # small to store and move; readers decompress
    with ipc.new_file(os.path.join(local, "rows.arrow"), tbl.schema, options=zstd) as w:
        for b in tbl.to_batches(max_chunksize=65536):
            w.write_batch(b)
    text_path = os.path.join(local, TEXT_FILE)
    if tarrays:
        tt = pa.Table.from_arrays(tarrays, schema=pa.schema(tfields))
        with ipc.new_file(text_path, tt.schema, options=zstd) as w:
            for b in tt.to_batches(max_chunksize=TEXT_BATCH):
                w.write_batch(b)
    elif os.path.exists(text_path):
        os.unlink(text_path)
    osch = pa.schema([pa.field("path", pa.string(), False)])
    with ipc.new_file(os.path.join(local, "objects.arrow"), osch, options=zstd) as w:
        w.write_table(pa.table({"path": pa.array(objects, pa.string())}, schema=osch))
    fs = pa.schema([pa.field(c, pa.uint64(), False) for c in ("fragment_id", "first_row", "rows")])
    with ipc.new_file(os.path.join(local, "fragments.arrow"), fs, options=zstd) as w:
        w.write_table(pa.table({"fragment_id": pa.array([0], pa.uint64()), "first_row": pa.array([0], pa.uint64()),
                                "rows": pa.array([n], pa.uint64())}, schema=fs))
    meta: JSON = {"format_version": 1, "dataset_uri": dataset_uri if scheme != "file" else split(dataset_uri)[2],
            "dataset_version": 0, "blob_columns": list(blobs), "scalar_columns": list(scalars), "rows": n,
            "text_columns": [f.name for f in tfields], "builder": builder}
    if kinds:
        meta["kinds"] = {c: (k.as_dict() if hasattr(k, "as_dict") else k) for c, k in kinds.items()}
    with open(os.path.join(local, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if out is None and scheme == "s3":
        fsys = _pa_fs(scheme, endpoint)
        _, store, key = split(dataset_uri)
        for fn in ("rows.arrow", "objects.arrow", "fragments.arrow", "meta.json") + ((TEXT_FILE,) if tarrays else ()):
            with open(os.path.join(local, fn), "rb") as src, \
                    fsys.open_output_stream(f"{store}/{key.rstrip('/')}/_forebay/{fn}") as dst:
                dst.write(src.read())
        return f"{dataset_uri.rstrip('/')}/_forebay"
    return local

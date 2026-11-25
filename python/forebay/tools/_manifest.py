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
from concurrent.futures import ThreadPoolExecutor


def split(uri: str) -> tuple[str, str, str]:
    """(scheme, store, key): ("file", "", "/abs/path") | ("s3", bucket, key) |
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


def _pa_fs(scheme: str, endpoint: str | None = None, region: str | None = None):
    import pyarrow.fs as pafs

    if scheme == "s3":
        kw = {}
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


def sizes(uris: list[str], endpoint: str | None = None, threads: int = 32) -> list[int]:
    """Byte sizes of objects (local stat, s3 metadata, http HEAD)."""
    if not uris:
        return []
    scheme = split(uris[0])[0]
    if scheme == "file":
        return [os.path.getsize(split(u)[2]) for u in uris]
    if scheme in ("http", "https"):
        import urllib.request

        def head(u):
            with urllib.request.urlopen(urllib.request.Request(u, method="HEAD")) as r:
                return int(r.headers["Content-Length"])

        with ThreadPoolExecutor(threads) as ex:
            return list(ex.map(head, uris))
    fs = _pa_fs(scheme, endpoint)
    infos = fs.get_file_info([u.split("://", 1)[1] for u in uris])
    return [i.size for i in infos]


#: Ranged requests and bytes fetched by open_ranged readers in this process (tests / reports).
RANGED_STATS = {"requests": 0, "bytes": 0}


class _Ranged(io.RawIOBase):
    """A seekable read-only file over `read_at(offset, n) -> bytes` with a read-ahead block, so
    header scans (tar, zip, TFRecord) cost one ranged request per `block` bytes, not per header.
    A read that jumps well past the buffer (a scan skipping a member's data) fetches only
    `small` bytes ahead: headers between large members cost a small request each, not a block."""

    def __init__(self, read_at, size: int, block: int = 1 << 20, small: int = 16 << 10):
        self.read_at, self.size, self.block, self.small = read_at, size, block, small
        self.pos, self.buf_at, self.buf = 0, 0, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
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


def deflated_name(zip_object: str, offset: int, length: int) -> str:
    """Virtual object name of a deflate-compressed zip member (its compressed bytes at
    [offset, offset + length) of the zip): readers inflate it (forebay_io::InflateTransport)."""
    return f"{zip_object}#deflate@{offset}+{length}"


def open_ranged(uri: str, endpoint: str | None = None, block: int = 1 << 20):
    """A seekable binary file over `uri` (local, s3, http) reading with ranged requests of at
    least `block` bytes. A deflated zip member's virtual name (deflated_name) opens its inflated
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

        def read_at(off, n):
            req = urllib.request.Request(uri, headers={"Range": f"bytes={off}-{off + n - 1}"})
            with urllib.request.urlopen(req) as r:
                return r.read()

        return io.BufferedReader(_Ranged(read_at, size, block), buffer_size=8 << 10)
    f = _pa_fs(scheme, endpoint).open_input_file(f"{store}/{key}")
    def read_at(off, n):
        b = f.read_at(n, off)
        return b if isinstance(b, bytes) else b.to_pybytes()

    return io.BufferedReader(_Ranged(read_at, f.size(), block),
                             buffer_size=8 << 10)


def check_same_store(dataset_uri: str, uris) -> None:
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


def write_manifest(dataset_uri: str, blobs: dict, scalars: dict, objects: list[str], builder: str,
                   out: str | None = None, endpoint: str | None = None, kinds: dict | None = None) -> str:
    """Write a manifest. blobs: {column: (object index list, offset list, length list)}; scalars:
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
    for name, v in scalars.items():
        a = pa.array(v)
        if pa.types.is_null(a.type):
            a = pa.array(v, pa.string())
        fields.append(pa.field(name, a.type))
        arrays.append(a)
    scheme = split(dataset_uri)[0]
    if out is None and scheme in ("http", "https"):
        raise ValueError("http(s) datasets are read-only: pass out= (then serve it as <dataset>/_forebay)")
    local = out or (os.path.join(split(dataset_uri)[2], "_forebay") if scheme == "file"
                    else tempfile.mkdtemp(prefix="forebay-manifest-"))
    os.makedirs(local, exist_ok=True)
    tbl = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    with ipc.new_file(os.path.join(local, "rows.arrow"), tbl.schema) as w:
        for b in tbl.to_batches(max_chunksize=65536):
            w.write_batch(b)
    osch = pa.schema([pa.field("path", pa.string(), False)])
    with ipc.new_file(os.path.join(local, "objects.arrow"), osch) as w:
        w.write_table(pa.table({"path": pa.array(objects, pa.string())}, schema=osch))
    fs = pa.schema([pa.field(c, pa.uint64(), False) for c in ("fragment_id", "first_row", "rows")])
    with ipc.new_file(os.path.join(local, "fragments.arrow"), fs) as w:
        w.write_table(pa.table({"fragment_id": pa.array([0], pa.uint64()), "first_row": pa.array([0], pa.uint64()),
                                "rows": pa.array([n], pa.uint64())}, schema=fs))
    meta = {"format_version": 1, "dataset_uri": dataset_uri if scheme != "file" else split(dataset_uri)[2],
            "dataset_version": 0, "blob_columns": list(blobs), "scalar_columns": list(scalars), "rows": n,
            "builder": builder}
    if kinds:
        meta["kinds"] = {c: (k.as_dict() if hasattr(k, "as_dict") else k) for c, k in kinds.items()}
    with open(os.path.join(local, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if out is None and scheme == "s3":
        fsys = _pa_fs(scheme, endpoint)
        _, store, key = split(dataset_uri)
        for fn in ("rows.arrow", "objects.arrow", "fragments.arrow", "meta.json"):
            with open(os.path.join(local, fn), "rb") as src, \
                    fsys.open_output_stream(f"{store}/{key.rstrip('/')}/_forebay/{fn}") as dst:
                dst.write(src.read())
        return f"{dataset_uri.rstrip('/')}/_forebay"
    return local

"""Index a Lance dataset in place: a forebay manifest over its media, read by byte range.

```python
forebay.lance.index("s3://bucket/train.lance", endpoint=E)       # writes s3://bucket/train.lance/_forebay
pipe = forebay.Pipeline(forebay.Plan(forebay.Dataset("s3://bucket/train.lance", endpoint=E), batch=256))
```

Blob columns (`lance.blob.v2`) are located from their descriptors: inline values in the data files, packed and
dedicated blob files beside them, external URIs. Plain binary columns of legacy (0.x, "v1") data files are
located from the files' position arrays, which pylance does not expose, so forebay reads them itself; plain
binary columns of newer files are encoded in pages and cannot be read by byte range (re-write them as blob
columns, or `forebay.prime` the dataset). Every other column of numbers, booleans or strings, and lists of
numbers or strings, goes into the manifest, where plans, attributes and `Pipeline.text` read them.

Needs pylance: `pip install 'forebay[lance]'`.
"""
from __future__ import annotations

import os
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from forebay._paths import location
from forebay.tools import _manifest as M

#: Lance blob v2 descriptor kinds (lance-core `BlobKind`).
_INLINE, _PACKED, _DEDICATED, _EXTERNAL = 0, 1, 2, 3


@dataclass(frozen=True)
class Indexed:
    """What `index` wrote.

    Attributes:
        rows: Rows indexed.
        blobs: The media columns, located by byte range.
        columns: The other columns, copied into the manifest.
        objects: Files the rows' media live in.
        version: The Lance dataset version indexed.
        manifest: Where the manifest was written.
    """

    rows: int
    blobs: list[str]
    columns: list[str]
    objects: int
    version: int
    manifest: str


def storage_options(uri: str, endpoint: str | None = None) -> dict[str, str] | None:
    """Return the storage options pylance needs for `uri`.

    They are an S3 `endpoint`, and the process's AWS credentials as forebay's other S3 reads use them."""
    if not uri.startswith("s3://"):
        return None
    opts: dict[str, str] = {}
    if endpoint:
        opts["aws_endpoint"] = endpoint
        opts["allow_http"] = "true" if endpoint.startswith("http://") else "false"
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_REGION", "AWS_DEFAULT_REGION"):
        if os.environ.get(k):
            opts[k.lower()] = os.environ[k]
    return opts or None


def _pylance() -> Any:
    try:
        import lance
    except ImportError as e:  # pragma: no cover (an optional dependency)
        raise ImportError("forebay.lance needs pylance: pip install 'forebay[lance]'") from e
    return lance


def index(uri: str, blobs: Sequence[str] | None = None, columns: Sequence[str] | None = None, out: str | None = None,
          version: int | None = None, endpoint: str | None = None, batch_rows: int = 65536) -> Indexed:
    """Write a forebay manifest for a Lance dataset, which stays where it is.

    Args:
        uri: The Lance dataset (local path or `s3://`).
        blobs: The media columns (default: every blob column and plain binary column).
        columns: The other columns to copy into the manifest (default: every column of numbers, booleans or
            strings, or lists of numbers or strings).
        out: Where to write the manifest (default: `<uri>/_forebay`).
        version: The Lance version to index (default: the latest).
        endpoint: The S3 endpoint for an S3-compatible store.
        batch_rows: Rows per scan batch.

    Returns:
        An `Indexed` result. Read `result.manifest` for the manifest location and `result.rows` for the row count.

    Raises:
        ValueError: A media column is neither a blob column nor a plain binary column of a legacy data file.
    """
    import pyarrow as pa

    lance = _pylance()
    uri = location(uri)
    if "://" not in uri:
        uri = os.path.abspath(uri)
    so = storage_options(uri, endpoint)
    ds = lance.dataset(uri, version=version, storage_options=so)
    schema = ds.schema
    ids = {f.name(): f.id() for f in ds.lance_schema.fields()}

    def is_blob(f: pa.Field) -> bool:
        return "blob" in str(f.type) or bool((f.metadata or {}).get(b"lance-encoding:blob"))

    def is_binary(f: pa.Field) -> bool:
        return bool(pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type))

    def is_scalar(t: pa.DataType) -> bool:
        if pa.types.is_list(t) or pa.types.is_large_list(t):
            v = t.value_type
            return bool(pa.types.is_integer(v) or pa.types.is_floating(v) or pa.types.is_string(v)
                        or pa.types.is_large_string(v))
        return bool(pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t)
                    or pa.types.is_string(t) or pa.types.is_large_string(t))

    media = list(blobs) if blobs is not None else [f.name for f in schema if is_blob(f) or is_binary(f)]
    scal = (list(columns) if columns is not None
            else [f.name for f in schema if f.name not in media and is_scalar(f.type)])
    data_dir = f"{uri.rstrip('/')}/data"
    frags = {fr.fragment_id: fr.metadata for fr in ds.get_fragments()}
    # Per media column and fragment: its data file, and for legacy binary columns every row's byte range.
    file_of: dict[str, dict[int, Any]] = {}
    legacy: dict[str, dict[int, list[tuple[int, int]]]] = {}
    for c in media:
        f = schema.field(c)
        file_of[c] = {}
        for fid, md in frags.items():
            df = next((d for d in md.files if ids[c] in list(d.fields)), None)
            if df is None:
                raise ValueError(f"{uri}: fragment {fid} has no data file for {c}")
            file_of[c][fid] = df
        if is_blob(f):
            continue
        if not is_binary(f):
            raise ValueError(f"{c} is not a blob or binary column ({f.type})")
        legacy[c] = {}
        for fid, df in file_of[c].items():
            if df.file_major_version != 0 or df.base_id is not None:
                raise ValueError(
                    f"{c} is a plain binary column in a Lance {df.file_major_version}.{df.file_minor_version} data "
                    "file, whose values are encoded in pages and cannot be read as byte ranges; write it as a blob "
                    "column, or forebay.prime the dataset")
            legacy[c][fid] = legacy_binary_ranges(f"{data_dir}/{df.path}", ids[c], list(df.fields), endpoint)
    objects: list[str] = []
    obj_id: dict[str, int] = {}

    def oid(path: str) -> int:
        if path not in obj_id:
            obj_id[path] = len(objects)
            objects.append(path)
        return obj_id[path]

    loc: dict[str, list[list[int]]] = {c: [[], [], []] for c in media}
    vals: dict[str, list[Any]] = {c: [] for c in scal}
    scan_cols = scal + [c for c in media if c not in legacy]
    sc = ds.scanner(columns=scan_cols, with_row_address=True, scan_in_order=True, batch_size=batch_rows)
    for b in sc.to_batches():
        addr = b.column("_rowaddr").to_numpy()
        frag, off = (addr >> 32).astype(np.int64), (addr & 0xFFFFFFFF).astype(np.int64)
        for c in media:
            o, s, n = loc[c]
            if c in legacy:
                for fi, ri in zip(frag.tolist(), off.tolist()):
                    start, ln = legacy[c][fi][ri]
                    o.append(oid(f"{data_dir}/{file_of[c][fi].path}"))
                    s.append(start)
                    n.append(ln)
                continue
            d = b.column(c)
            kind = d.field("kind").to_numpy()
            pos = d.field("position").to_numpy().astype(np.int64)
            size = d.field("size").to_numpy().astype(np.int64)
            bid = d.field("blob_id").to_numpy()
            buri = d.field("blob_uri").to_pylist()
            for i, fi in enumerate(frag.tolist()):
                path = file_of[c][fi].path
                k = int(kind[i])
                if k == _INLINE:
                    o.append(oid(f"{data_dir}/{path}"))
                    s.append(int(pos[i]))
                elif k in (_PACKED, _DEDICATED):
                    o.append(oid(blob_path(data_dir, path.removesuffix(".lance"), int(bid[i]))))
                    s.append(int(pos[i]) if k == _PACKED else 0)
                elif k == _EXTERNAL and buri[i]:
                    o.append(oid(buri[i]))
                    s.append(int(pos[i]))
                else:
                    raise ValueError(f"{c}: blob kind {k} at row address {int(addr[i])} cannot be located")
                n.append(int(size[i]))
        for c in scal:
            col = b.column(c)
            t = col.type
            if (pa.types.is_list(t) or pa.types.is_large_list(t)) and (
                    pa.types.is_string(t.value_type) or pa.types.is_large_string(t.value_type)):
                vals[c].extend(col.to_pylist())  # (lists of strings: several captions per row)
            elif pa.types.is_list(t) or pa.types.is_large_list(t):
                vals[c].extend(np.asarray([] if v is None else v) for v in col.to_pylist())
            elif pa.types.is_string(t) or pa.types.is_large_string(t):
                vals[c].extend(col.to_pylist())
            else:
                vals[c].append(col.to_numpy(zero_copy_only=False))
    scalars: dict[str, Any] = {}
    for c in scal:
        v = vals[c]
        scalars[c] = np.concatenate(v) if v and isinstance(v[0], np.ndarray) and v[0].ndim == 1 and not (
            pa.types.is_list(schema.field(c).type) or pa.types.is_large_list(schema.field(c).type)) else v
    rows = len(loc[media[0]][0]) if media else ds.count_rows()
    names = [M.object_name(p) for p in objects]
    dest = M.write_manifest(uri, {c: (v[0], v[1], v[2]) for c, v in loc.items()}, scalars, names,
                            f"forebay.lance (pylance {lance.__version__})", out, endpoint, None, int(ds.version))
    return Indexed(rows=rows, blobs=media, columns=scal, objects=len(objects), version=int(ds.version),
                   manifest=dest)


def blob_path(data_dir: str, data_file_key: str, blob_id: int) -> str:
    """Where Lance keeps a packed or dedicated blob file (lance-core `blob_path`)."""
    rev = int(f"{blob_id & 0xFFFFFFFF:032b}"[::-1], 2)
    return f"{data_dir}/{data_file_key}/{rev:032b}.blob"


# ---------------------------------------------------------------------------------------------
# legacy (0.x) data files

def _varint(b: bytes, i: int) -> tuple[int, int]:
    x = shift = 0
    while True:
        c = b[i]
        i += 1
        x |= (c & 0x7F) << shift
        if c < 0x80:
            return x, i
        shift += 7


def _metadata(msg: bytes) -> tuple[list[int], int]:
    """Return `(batch_offsets, page_table_position)` of a legacy file's `Metadata` protobuf.

    Its fields are 1: the manifest position, 2: batch_offsets, 3: page_table_position."""
    offsets: list[int] = []
    page_table = -1
    i = 0
    while i < len(msg):
        key, i = _varint(msg, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _varint(msg, i)
            if field == 2:
                offsets.append(v)
            elif field == 3:
                page_table = v
        elif wire == 2:
            n, i = _varint(msg, i)
            if field == 2:  # packed batch_offsets
                end = i + n
                while i < end:
                    v, i = _varint(msg, i)
                    offsets.append(v)
            else:
                i += n
        elif wire == 1:
            i += 8
        elif wire == 5:
            i += 4
        else:
            raise ValueError(f"legacy Lance metadata: wire type {wire}")
    return offsets, page_table


def legacy_binary_ranges(path: str, field_id: int, fields: Sequence[int], endpoint: str | None = None
                         ) -> list[tuple[int, int]]:
    """Every row's `(start, length)` in a legacy (0.x) Lance data file for the plain binary field `field_id`.

    The legacy format writes each batch of a binary column as its values, back to back, followed by `rows + 1`
    little-endian i64 absolute positions; the page table (`(position, length)` i64 pairs per field and batch) points
    at those positions. Only the footer, the metadata, the page table and the position arrays are read.

    Raises:
        ValueError: The file is not a legacy Lance file, or a range is invalid."""
    with M.open_ranged(path, endpoint) as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(size - 16)
        meta_pos, major, minor, magic = struct.unpack("<qHH4s", f.read(16))
        if magic != b"LANC" or major != 0:
            raise ValueError(f"{path}: not a legacy Lance data file (version {major}.{minor})")
        f.seek(meta_pos)
        raw = f.read(size - 16 - meta_pos)
        (n,) = struct.unpack("<I", raw[:4])
        offsets, page_table = _metadata(raw[4:4 + n])
        if page_table < 0:
            raise ValueError(f"{path}: no page table in the legacy metadata")
        batches = len(offsets) - 1 if offsets and offsets[0] == 0 else len(offsets)
        lo = min(fields)
        f.seek(page_table + ((field_id - lo) * batches) * 16)
        pages = np.frombuffer(f.read(batches * 16), "<i8").reshape(batches, 2)
        out: list[tuple[int, int]] = []
        for b, (ppos, rows) in enumerate(pages.tolist()):
            f.seek(int(ppos))
            p = np.frombuffer(f.read((int(rows) + 1) * 8), "<i8")
            ln = np.diff(p)
            if (p[:-1] < 0).any() or (ln < 0).any() or (ln >= 1 << 32).any():
                raise ValueError(f"{path}: batch {b} of field {field_id} has an invalid value range")
            out.extend(zip(p[:-1].tolist(), ln.tolist()))
    return out


__all__ = ["Indexed", "blob_path", "index", "legacy_binary_ranges", "storage_options"]

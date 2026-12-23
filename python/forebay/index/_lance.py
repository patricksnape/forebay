r"""Read a Lance dataset in place, without copying it.

```python
indexed = forebay.index.lance("data/ds", "s3://bucket/train.lance")
plan = forebay.Plan(indexed.dataset, global_batch_size=256)
```

The manifest records where each value is stored. Blob
columns (`lance.blob.v2`) can be read in place, and so can plain binary columns of files in the
legacy format (version 0.x). Plain binary columns of newer files cannot, because Lance encodes them
in pages: store them as blob columns, or copy the dataset with [`forebay.prime`][forebay.prime].
Columns of numbers, booleans and strings, and lists of them, become attributes.

Needs pylance: `pip install 'forebay[lance]'`.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Sequence
from typing import Any

import numpy as np

from forebay._paths import location, path_str
from forebay import _manifest as M
from forebay._inputs import check_names
from forebay._indexed import Indexed, written_to
from forebay._output import Reindex

#: Lance blob v2 descriptor kinds (lance-core `BlobKind`).
_INLINE, _PACKED, _DEDICATED, _EXTERNAL = 0, 1, 2, 3


def storage_options(lance_dir: str, endpoint: str | None = None) -> dict[str, str] | None:
    """Return the storage options pylance needs for the Lance dataset at `lance_dir`.

    They are an S3 `endpoint`, and the process's AWS credentials as forebay's other S3 reads use
    them."""
    if not lance_dir.startswith("s3://"):
        return None
    opts: dict[str, str] = {}
    if endpoint:
        opts["aws_endpoint"] = endpoint
        opts["allow_http"] = "true" if endpoint.startswith("http://") else "false"
    for k in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
    ):
        if os.environ.get(k):
            opts[k.lower()] = os.environ[k]
    return opts or None


def _pylance() -> Any:
    try:
        import lance
    except ImportError as e:  # pragma: no cover (an optional dependency)
        raise ImportError("forebay.index.lance needs pylance: pip install 'forebay[lance]'") from e
    return lance


def index_lance(
    manifest_dir: str | os.PathLike[str],
    lance_dir: str | os.PathLike[str],
    *,
    blobs: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
    version: int | None = None,
    endpoint: str | None = None,
    batch_rows: int = 65536,
    overwrite: bool = False,
) -> Indexed:
    """Index a Lance dataset in place.

    ```python
    indexed = forebay.index.lance("data/ds", "s3://bucket/train.lance", blobs=["image"])
    plan = forebay.Plan(indexed.dataset, global_batch_size=256)
    ```

    Blob columns (`lance.blob.v2`) can be read in place, and so can plain binary columns of files in
    the legacy format (version 0.x). Newer files store plain binary columns in encoded pages: write
    them as blob columns, or copy the dataset with [`forebay.prime`][forebay.prime]. Needs pylance:
    `pip install 'forebay[lance]'`. A null in a media column is an empty value.

    Args:
        manifest_dir: Where to write the manifest: a directory, or an `s3://` prefix. `lance_dir`
            itself puts it beside the data, so that `forebay.Dataset(lance_dir)` opens it.
        lance_dir: The Lance dataset's directory (a local path or `s3://` prefix).
        blobs: The media columns (default: every blob column and plain binary column).
        columns: The other columns to copy into the manifest (default: every column of numbers,
            booleans or strings, or lists of numbers or strings).
        version: The Lance version to index (default: the latest).
        endpoint: The S3 endpoint for an S3-compatible store.
        batch_rows: Rows per scan batch.
        overwrite: Replace a dataset that `forebay.ingest`, `forebay.writer` or `forebay.prime`
            wrote at `manifest_dir`, and delete those of its files that the new manifest does not
            name. An indexed dataset gets a new version without it.

    Returns:
        An `Indexed`: the Lance dataset as `.dataset`, ready for `forebay.Plan`, and the manifest
        version written as `.manifest_path`.

    Raises:
        FileExistsError: `manifest_dir` holds a dataset with files of its own, and `overwrite` is
            false.
        ValueError: A media column is neither a blob column nor a plain binary column of a legacy
            data file, or it is a blob column of an older kind than `lance.blob.v2`.
    """
    lance_dir = path_str(lance_dir)
    import pyarrow as pa

    lance = _pylance()
    uri = location(lance_dir)
    out = written_to(manifest_dir, lance_dir)[1]
    place = Reindex("forebay.index.lance", manifest_dir, overwrite, endpoint)
    if "://" not in uri:
        uri = os.path.abspath(uri)
    so = storage_options(uri, endpoint)
    ds = lance.dataset(uri, version=version, storage_options=so)
    schema = ds.schema
    ids = {f.name(): f.id() for f in ds.lance_schema.fields()}

    for name, given in (("blobs", blobs), ("columns", columns)):
        check_names(f"forebay.index.lance({name}=)", given or (), schema.names, lance_dir)

    def is_blob(f: pa.Field) -> bool:
        return "blob" in str(f.type) or bool((f.metadata or {}).get(b"lance-encoding:blob"))

    def is_binary(f: pa.Field) -> bool:
        return bool(pa.types.is_binary(f.type) or pa.types.is_large_binary(f.type))

    def is_scalar(t: pa.DataType) -> bool:
        if pa.types.is_list(t) or pa.types.is_large_list(t):
            v = t.value_type
            return bool(
                pa.types.is_integer(v)
                or pa.types.is_floating(v)
                or pa.types.is_string(v)
                or pa.types.is_large_string(v)
            )
        return bool(
            pa.types.is_integer(t)
            or pa.types.is_floating(t)
            or pa.types.is_boolean(t)
            or pa.types.is_string(t)
            or pa.types.is_large_string(t)
        )

    media = (
        list(blobs) if blobs is not None else [f.name for f in schema if is_blob(f) or is_binary(f)]
    )
    scal = (
        list(columns)
        if columns is not None
        else [f.name for f in schema if f.name not in media and is_scalar(f.type)]
    )
    data_dir = f"{uri.rstrip('/')}/data"
    frags = {fr.fragment_id: fr.metadata for fr in ds.get_fragments()}
    # Per media column and fragment: its data file and, for legacy binary columns, each row's range.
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
        # (a legacy file stores a blob column as a plain one)
        if is_blob(f) and any(df.file_major_version != 0 for df in file_of[c].values()):
            continue
        if not is_binary(f):
            raise ValueError(f"{c} is not a blob or binary column ({f.type})")
        legacy[c] = {}
        for fid, df in file_of[c].items():
            if df.file_major_version != 0 or df.base_id is not None:
                raise ValueError(
                    f"{c} is a plain binary column in a Lance "
                    f"{df.file_major_version}.{df.file_minor_version} data file, whose values are "
                    "encoded in pages and cannot be read as byte ranges; write it as a blob "
                    "column, or forebay.prime the dataset"
                )
            legacy[c][fid] = legacy_binary_ranges(
                f"{data_dir}/{df.path}", ids[c], list(df.fields), endpoint
            )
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
    sc = ds.scanner(
        columns=scan_cols, with_row_address=True, scan_in_order=True, batch_size=batch_rows
    )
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
            if d.type.get_field_index("kind") < 0:
                raise ValueError(
                    f"{lance_dir}: {c} is a blob column of an older kind than lance.blob.v2, whose "
                    "values cannot be located; write it with data_storage_version='2.2', or "
                    "forebay.prime the dataset"
                )

            def numbers(name: str) -> np.ndarray:
                return np.asarray(d.field(name).fill_null(0).to_numpy(zero_copy_only=False))  # noqa: B023

            null = d.is_null().to_numpy(zero_copy_only=False)
            kind = numbers("kind")
            pos = numbers("position").astype(np.int64)
            size = numbers("size").astype(np.int64)
            bid = numbers("blob_id")
            buri = d.field("blob_uri").to_pylist()
            for i, fi in enumerate(frag.tolist()):
                if null[i]:
                    # (a null is an empty blob, as in a legacy file)
                    o.append(oid(f"{data_dir}/{file_of[c][fi].path}"))
                    s.append(0)
                    n.append(0)
                    continue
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
                    raise ValueError(
                        f"{c}: blob kind {k} at row address {int(addr[i])} cannot be located"
                    )
                n.append(int(size[i]))
        for c in scal:
            col = b.column(c)
            t = col.type
            if (pa.types.is_list(t) or pa.types.is_large_list(t)) and (
                pa.types.is_string(t.value_type) or pa.types.is_large_string(t.value_type)
            ):
                # Lists of strings: several captions per row.
                vals[c].extend(col.to_pylist())
            elif pa.types.is_list(t) or pa.types.is_large_list(t):
                vals[c].extend(np.asarray([] if v is None else v) for v in col.to_pylist())
            elif pa.types.is_string(t) or pa.types.is_large_string(t):
                vals[c].extend(col.to_pylist())
            elif col.null_count and (pa.types.is_integer(t) or pa.types.is_boolean(t)):
                # (nulls in an integer or bool column: its values, masked there, not floats)
                null = col.is_null().to_numpy(zero_copy_only=False)
                fill = pa.scalar(False if pa.types.is_boolean(t) else 0, t)
                vals[c].append(
                    np.ma.MaskedArray(col.fill_null(fill).to_numpy(zero_copy_only=False), mask=null)
                )
            else:
                vals[c].append(col.to_numpy(zero_copy_only=False))
    scalars: dict[str, Any] = {}
    for c in scal:
        v = vals[c]
        scalars[c] = (
            np.ma.concatenate(v)
            if v and any(isinstance(x, np.ma.MaskedArray) for x in v)
            else np.concatenate(v)
            if v
            and isinstance(v[0], np.ndarray)
            and v[0].ndim == 1
            and not (
                pa.types.is_list(schema.field(c).type)
                or pa.types.is_large_list(schema.field(c).type)
            )
            else v
        )
    rows = len(loc[media[0]][0]) if media else ds.count_rows()
    names = [M.object_name(p) for p in objects]
    return place.done(
        M.write_indexed(
            uri,
            {c: (v[0], v[1], v[2]) for c, v in loc.items()},
            scalars,
            names,
            f"forebay.index.lance (pylance {lance.__version__})",
            out,
            endpoint,
            None,
            int(ds.version),
            rows,
        )
    )


def blob_path(data_dir: str, data_file_key: str, blob_id: int) -> str:
    """Where Lance keeps a packed or dedicated blob file (lance-core `blob_path`)."""
    rev = int(f"{blob_id & 0xFFFFFFFF:032b}"[::-1], 2)
    return f"{data_dir}/{data_file_key}/{rev:032b}.blob"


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
            # Packed batch_offsets.
            if field == 2:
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


def legacy_binary_ranges(
    data_file_path: str, field_id: int, fields: Sequence[int], endpoint: str | None = None
) -> list[tuple[int, int]]:
    """Rows' `(start, length)` in a legacy (0.x) Lance data file's plain binary field `field_id`.

    The legacy format writes each batch of a binary column as its values, back to back, followed by
    `rows + 1` little-endian i64 absolute positions; the page table (`(position, length)` i64 pairs
    per field and batch) points at those positions. Only the footer, the metadata, the page table
    and the position arrays are read.

    Raises:
        ValueError: The file is not a legacy Lance file, or a range is invalid."""
    path = data_file_path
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
        offsets, page_table = _metadata(raw[4 : 4 + n])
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
                raise ValueError(
                    f"{path}: batch {b} of field {field_id} has an invalid value range"
                )
            out.extend(zip(p[:-1].tolist(), ln.tolist()))
    return out


__all__ = ["blob_path", "index", "legacy_binary_ranges", "storage_options"]

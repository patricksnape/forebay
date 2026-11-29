"""Ingest parquet with embedded media into a forebay Lance dataset.

For Hugging Face image / audio datasets, LAION / DataComp-style
tables with image bytes.

    python -m forebay.tools.ingest_parquet OUT_URI 'data/train-*.parquet' --blob image [--blob audio]

Parquet stores binary values inside encoded (usually compressed) pages, so they cannot be read as
byte ranges; this copies each `--blob` column's bytes verbatim (no re-encode) into a packed Lance
blob column and keeps every other column (captions, labels, ids, metadata) as ordinary columns. A
blob column may be plain binary or a Hugging Face struct {bytes, path} (the bytes are taken; a
struct without bytes reads the file at `path`). Numbers, booleans, strings and lists of numbers keep their
type; other column types (timestamps, structs, lists of strings) are stored as their text. Then the forebay
manifest is built. Text columns are read by Pipeline.text straight from the Lance table. Needs pyarrow (to read
the parquet).
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forebay._paths import location


def _column_type(t: pa.DataType, fl: Any) -> Any:
    """The `forebay.lance` type of a parquet column (None: stored as text)."""
    if pa.types.is_boolean(t):
        return np.bool_
    if pa.types.is_integer(t) or pa.types.is_floating(t):
        return np.dtype(t.to_pandas_dtype())
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return str
    if (pa.types.is_list(t) or pa.types.is_large_list(t)) and (pa.types.is_integer(t.value_type)
                                                                or pa.types.is_floating(t.value_type)):
        return fl.List(np.dtype(t.value_type.to_pandas_dtype()))
    return None


def _bytes_column(col: pa.ChunkedArray | pa.Array, root: str | None) -> list[bytes]:
    """Binary values of a blob column (binary, or HF struct {bytes, path})."""
    t = col.type
    vals = col.to_pylist()
    if pa.types.is_struct(t):
        out: list[bytes] = []
        for v in vals:
            if v is None:
                out.append(b"")
            elif v.get("bytes") is not None:
                out.append(v["bytes"])
            elif v.get("path"):
                p = v["path"] if os.path.isabs(v["path"]) or root is None else os.path.join(root, v["path"])
                with open(p, "rb") as f:
                    out.append(f.read())
            else:
                out.append(b"")
        return out
    if pa.types.is_binary(t) or pa.types.is_large_binary(t):
        return [b"" if v is None else v for v in vals]
    raise ValueError(f"blob column of type {t}: binary or struct {{bytes, path}} expected")


def ingest(out: str, files: str | Sequence[str], blobs: Sequence[str], key: str | None = None,
           rows_per_batch: int = 1024, storage_options: dict[str, str] | None = None) -> str:
    """Write OUT (Lance) from parquet `files` (paths or a glob).

    `blobs`: the media columns. The
    manifest's key column is `key` (default: an `id` column if present, else a new row index)."""
    from forebay import lance as fl

    out = location(out)
    paths = sorted(glob.glob(files)) if isinstance(files, str) else list(files)
    if not paths:
        raise ValueError(f"no parquet files match {files!r}")
    first = pq.ParquetFile(paths[0]).schema_arrow
    missing = [b for b in blobs if b not in first.names]
    if missing:
        raise ValueError(f"no column(s) {missing} in {paths[0]} (have {first.names})")
    add_id = key is None and "id" not in first.names
    sch: dict[str, Any] = {"id": np.int64} if add_id else {}
    as_text: set[str] = set()
    for f in first:
        if f.name in blobs:
            sch[f.name] = fl.Blob()
        else:
            t = _column_type(f.type, fl)
            if t is None:
                as_text.add(f.name)
            sch[f.name] = str if t is None else t

    def batches() -> Iterator[dict[str, Any]]:
        n = 0
        for p in paths:
            root = os.path.dirname(os.path.abspath(p))
            for rb in pq.ParquetFile(p).iter_batches(batch_size=rows_per_batch):
                cols: dict[str, Any] = {}
                if add_id:
                    cols["id"] = list(range(n, n + rb.num_rows))
                for f in first:
                    c = rb.column(f.name)
                    if f.name in blobs:
                        cols[f.name] = _bytes_column(c, root)
                    elif f.name in as_text:
                        cols[f.name] = [None if v is None else str(v) for v in c.to_pylist()]
                    else:
                        cols[f.name] = c.to_pylist()
                n += rb.num_rows
                yield cols

    if "://" not in out:
        shutil.rmtree(out, ignore_errors=True)
    fl.write(out, sch, batches(), storage_options=storage_options or None)
    fl.build_manifest(out, blobs=list(blobs), columns=[key or "id"], storage_options=storage_options or None)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("files", help="parquet path or glob")
    ap.add_argument("--blob", action="append", required=True, help="media column (repeatable)")
    ap.add_argument("--key", default=None)
    ap.add_argument("--storage-option", action="append", default=[])
    a = ap.parse_args(argv)
    so = dict(x.split("=", 1) for x in a.storage_option)
    print(ingest(a.out, a.files, a.blob, a.key, storage_options=so))


if __name__ == "__main__":
    main()

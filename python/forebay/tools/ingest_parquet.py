r"""Ingest parquet with embedded media into a forebay dataset.

For Hugging Face image / audio datasets, LAION / DataComp-style
tables with image bytes.

    python -m forebay.tools.ingest_parquet DATASET_DIR 'data/train-*.parquet' --blob image \
        [--blob audio]

Parquet stores binary values inside encoded (usually compressed) pages, so they cannot be read as
byte ranges; this copies each `--blob` column's bytes verbatim (no re-encode) into forebay's media
files (`forebay.writer`) and keeps every other column (captions, labels, ids, metadata) as ordinary
columns. A blob column may be plain binary or a Hugging Face struct {bytes, path} (the bytes are
taken; a struct without bytes reads the file at `path`). Numbers, booleans, strings and lists of
numbers keep their type; other column types (timestamps, structs, lists of strings) are stored as
their text. All of them go into the manifest, where plans and `forebay.Text` read them. Needs
pyarrow (to read the parquet).
"""

from __future__ import annotations

import argparse
import glob
import os
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forebay._paths import location


def _column_type(t: pa.DataType, fl: Any) -> Any:
    """The `forebay.writer` type of a parquet column (None: stored as text)."""
    if pa.types.is_boolean(t):
        return np.bool_
    if pa.types.is_integer(t) or pa.types.is_floating(t):
        return np.dtype(t.to_pandas_dtype())
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return str
    if (pa.types.is_list(t) or pa.types.is_large_list(t)) and (
        pa.types.is_integer(t.value_type) or pa.types.is_floating(t.value_type)
    ):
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
                p = (
                    v["path"]
                    if os.path.isabs(v["path"]) or root is None
                    else os.path.join(root, v["path"])
                )
                with open(p, "rb") as f:
                    out.append(f.read())
            else:
                out.append(b"")
        return out
    if pa.types.is_binary(t) or pa.types.is_large_binary(t):
        return [b"" if v is None else v for v in vals]
    raise ValueError(f"blob column of type {t}: binary or struct {{bytes, path}} expected")


def ingest(
    dataset_dir: str,
    parquet_paths: str | Sequence[str],
    blobs: Sequence[str],
    key: str | None = None,
    rows_per_batch: int = 1024,
    endpoint: str | None = None,
) -> str:
    """Write the dataset `dataset_dir` from the files `parquet_paths` (paths or a glob).

    A dataset already there is replaced.

    `blobs`: the media columns. The rows' key column is `key` (default: an `id` column if present,
    else a new row index)."""
    from forebay import writer as fl

    out = location(dataset_dir)
    files = parquet_paths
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

    fl.write(
        out,
        sch,
        batches(),
        endpoint=endpoint,
        overwrite=True,
        builder="forebay.tools.ingest_parquet",
    )
    return out


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dataset_dir")
    ap.add_argument("parquet_paths", help="parquet path or glob")
    ap.add_argument("--blob", action="append", required=True, help="media column (repeatable)")
    ap.add_argument("--key", default=None)
    ap.add_argument(
        "--endpoint", default=None, help="object-store endpoint for an s3:// DATASET_DIR"
    )
    a = ap.parse_args(argv)
    print(ingest(a.dataset_dir, a.parquet_paths, a.blob, a.key, endpoint=a.endpoint))


if __name__ == "__main__":
    main()

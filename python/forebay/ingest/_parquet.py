"""`forebay.ingest.parquet`: tables with embedded media as one dataset."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay._indexed import Indexed
from forebay._inputs import check_names, reading
from forebay._output import check_output
from forebay._paths import path_str
from forebay.ingest._common import Progress, expand

if TYPE_CHECKING:
    import pyarrow as pa


def _column_type(t: pa.DataType, fl: Any) -> Any:
    """The `forebay.writer` type of a parquet column (None: stored as text)."""
    import pyarrow as pa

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
    import pyarrow as pa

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


def parquet(
    dataset_dir: str | os.PathLike[str],
    parquet_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    blobs: Sequence[str],
    *,
    key: str | None = None,
    rows_per_batch: int = 1024,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Write a dataset from Parquet files that hold media, as Hugging Face and LAION tables do.

    Parquet keeps binary values inside encoded pages, so they cannot be read in place. The bytes of
    each column of `blobs` are copied unchanged. Such a column is binary, or a Hugging Face struct
    of `bytes` and `path`; without `bytes`, the file at `path` is read. The other columns keep their
    type if they hold numbers, booleans, strings or lists of numbers, and are stored as text
    otherwise. Needs pyarrow.

    ```python
    written = forebay.ingest.parquet("data/ds", "data/train-*.parquet", ["image"])
    ```

    Args:
        dataset_dir: Where to write the dataset: a directory, or an `s3://` prefix.
        parquet_paths: A file, a glob, or a list of files, which all have the same columns.
        blobs: The columns of media.
        key: The column that names the rows. `None` uses the column `id`, or adds one that counts
            the rows.
        rows_per_batch: How many rows are read at a time.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        overwrite: Replace a dataset already at `dataset_dir`. Its files are deleted once the new
            dataset is complete.

    Returns:
        An [`Indexed`][forebay.index.Indexed]: the written dataset as `.dataset`.

    Raises:
        FileExistsError: `dataset_dir` holds a dataset and `overwrite` is false, or files that are
            not a dataset's.
        FileNotFoundError: A path does not exist.
        ImportError: pyarrow is not installed.
        ValueError: No files match, a file has other columns than the first, or a column of `blobs`
            is missing or holds no bytes."""
    from forebay import writer as fl

    try:
        import pyarrow.parquet as pq
    except ImportError as e:
        raise ImportError("forebay.ingest.parquet needs pyarrow: pip install pyarrow") from e
    if isinstance(blobs, str):
        raise TypeError(f"forebay.ingest.parquet(blobs=): a list of columns, such as [{blobs!r}]")
    dataset_dir = path_str(dataset_dir)
    paths = expand("forebay.ingest.parquet(parquet_paths=)", parquet_paths, dataset_dir)
    check_output("forebay.ingest.parquet", dataset_dir, overwrite, endpoint, paths)

    def opened(p: str) -> pq.ParquetFile:
        with reading(p, "Parquet"):
            return pq.ParquetFile(p)

    first = opened(paths[0]).schema_arrow
    for name, given in (("blobs", blobs), ("key", () if key is None else (key,))):
        check_names(f"forebay.ingest.parquet({name}=)", given, first.names, paths[0])
    for p in paths[1:]:
        have = opened(p).schema_arrow.names
        check_names(f"forebay.ingest.parquet: the columns of {paths[0]}", first.names, have, p)
        check_names(f"forebay.ingest.parquet: the columns of {p}", have, first.names, paths[0])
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

    progress = Progress("rows", dataset_dir)
    written = fl.write(
        dataset_dir,
        sch,
        progress.counted(batches()),
        endpoint=endpoint,
        overwrite=overwrite,
        builder="forebay.ingest.parquet",
    )
    progress.finish()
    return written

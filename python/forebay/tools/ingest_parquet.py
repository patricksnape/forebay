"""Ingest parquet with embedded media into a forebay Lance dataset.

For Hugging Face image / audio datasets, LAION / DataComp-style
tables with image bytes.

    python -m forebay.tools.ingest_parquet OUT_URI 'data/train-*.parquet' --blob image [--blob audio]

Parquet stores binary values inside encoded (usually compressed) pages, so they cannot be read as
byte ranges; this copies each `--blob` column's bytes verbatim (no re-encode) into a packed Lance
blob column and keeps every other column (captions, labels, ids, metadata) as ordinary columns. A
blob column may be plain binary or a Hugging Face struct {bytes, path} (the bytes are taken; a
struct without bytes reads the file at `path`). Then the forebay manifest is built (needs
forebay-manifest on PATH, or --manifest-bin). Text columns are read by Pipeline.text straight from
the Lance table (Lance stores them compressed, columnar).
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
from collections.abc import Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from forebay._paths import location

PACK_ALL = 1 << 40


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
           rows_per_batch: int = 1024, manifest_bin: str | None = None,
           storage_options: dict[str, str] | None = None) -> str:
    """Write OUT (Lance) from parquet `files` (paths or a glob).

    `blobs`: the media columns. The
    manifest's key column is `key` (default: an `id` column if present, else a new row index)."""
    out = location(out)
    import lance
    from lance.blob import blob_array, blob_field

    paths = sorted(glob.glob(files)) if isinstance(files, str) else list(files)
    if not paths:
        raise ValueError(f"no parquet files match {files!r}")
    first = pq.ParquetFile(paths[0]).schema_arrow
    missing = [b for b in blobs if b not in first.names]
    if missing:
        raise ValueError(f"no column(s) {missing} in {paths[0]} (have {first.names})")
    fields: list[pa.Field] = []
    add_id = key is None and "id" not in first.names
    if add_id:
        fields.append(pa.field("id", pa.int64()))
    for f in first:
        fields.append(blob_field(f.name, dedicated_size_threshold=PACK_ALL) if f.name in blobs else f)
    sch = pa.schema(fields)

    def batches() -> Iterator[pa.RecordBatch]:
        n = 0
        for p in paths:
            root = os.path.dirname(os.path.abspath(p))
            for rb in pq.ParquetFile(p).iter_batches(batch_size=rows_per_batch):
                cols: list[pa.Array | pa.ChunkedArray] = []
                if add_id:
                    cols.append(pa.array(range(n, n + rb.num_rows), pa.int64()))
                for f in first:
                    c = rb.column(f.name)
                    cols.append(blob_array(_bytes_column(c, root)) if f.name in blobs else c)
                n += rb.num_rows
                yield pa.record_batch(cols, schema=sch)

    if "://" not in out:
        shutil.rmtree(out, ignore_errors=True)
    lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches()), out, schema=sch,
                        storage_options=storage_options or None)
    exe = manifest_bin or shutil.which("forebay-manifest")
    if exe is None:
        raise RuntimeError("ingest_parquet needs forebay-manifest (pass manifest_bin= or put it on PATH)")
    cmd = [exe, out, "--out", out.rstrip("/") + "/_forebay", "--column", key or "id"]
    for b in blobs:
        cmd += ["--blob", b]
    for k, v in (storage_options or {}).items():
        cmd += ["--storage-option", f"{k}={v}"]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("files", help="parquet path or glob")
    ap.add_argument("--blob", action="append", required=True, help="media column (repeatable)")
    ap.add_argument("--key", default=None)
    ap.add_argument("--manifest-bin", default=None)
    ap.add_argument("--storage-option", action="append", default=[])
    a = ap.parse_args(argv)
    so = dict(x.split("=", 1) for x in a.storage_option)
    print(ingest(a.out, a.files, a.blob, a.key, manifest_bin=a.manifest_bin, storage_options=so))


if __name__ == "__main__":
    main()

"""Build a forebay T1 (indexed) Lance dataset from media files.

    python -m forebay.tools.ingest_lance OUT_URI FILE [FILE ...] [--storage-option k=v ...]

Each row keeps the original container bytes verbatim (packed blob, never one object per file) plus
forebay's compact binary media index (blob) and planner metadata columns.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os

import pyarrow as pa

import forebay._forebay as fb

PACK_ALL = 1 << 40  # dedicated_size_threshold: keep every payload in packed .blob files


def schema():
    import lance.blob

    return pa.schema([
        pa.field("id", pa.int64()),
        pa.field("source", pa.string()),
        lance.blob.blob_field("media", dedicated_size_threshold=PACK_ALL),
        lance.blob.blob_field("media_index", dedicated_size_threshold=PACK_ALL),
        pa.field("format", pa.string()),
        pa.field("duration_s", pa.float64()),
        pa.field("video_codec", pa.string()),
        pa.field("width", pa.int32()),
        pa.field("height", pa.int32()),
        pa.field("fps", pa.float32()),
        pa.field("frames", pa.int32()),
        pa.field("keyframe_times", pa.list_(pa.float32())),
        pa.field("audio_codec", pa.string()),
        pa.field("audio_rate", pa.int32()),
        pa.field("audio_channels", pa.int32()),
    ])


def _row(i_path):
    i, path = i_path
    index, s = fb.ingest(path)
    with open(path, "rb") as f:
        media = f.read()
    return i, path, media, index, s


def batches(paths, rows_per_batch=32, workers=None):
    from lance.blob import blob_array

    sch = schema()
    with cf.ThreadPoolExecutor(workers or min(8, os.cpu_count() or 1)) as ex:
        buf = []
        for row in ex.map(_row, enumerate(paths)):
            buf.append(row)
            if len(buf) == rows_per_batch:
                yield _batch(buf, sch, blob_array)
                buf = []
        if buf:
            yield _batch(buf, sch, blob_array)


def _batch(rows, sch, blob_array):
    get = lambda k: [r[4].get(k) for r in rows]
    return pa.record_batch([
        pa.array([r[0] for r in rows], pa.int64()),
        pa.array([str(r[1]) for r in rows]),
        blob_array([r[2] for r in rows]),
        blob_array([r[3] for r in rows]),
        pa.array(get("format")),
        pa.array(get("duration_s"), pa.float64()),
        pa.array(get("video_codec")),
        pa.array(get("width"), pa.int32()),
        pa.array(get("height"), pa.int32()),
        pa.array(get("fps"), pa.float32()),
        pa.array(get("frames"), pa.int32()),
        pa.array(get("keyframe_times"), pa.list_(pa.float32())),
        pa.array(get("audio_codec")),
        pa.array(get("audio_rate"), pa.int32()),
        pa.array(get("audio_channels"), pa.int32()),
    ], schema=sch)


def main(argv=None):
    import lance

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--storage-option", action="append", default=[], metavar="K=V")
    ap.add_argument("--rows-per-file", type=int, default=None, help="rows per Lance fragment")
    a = ap.parse_args(argv)
    so = dict(kv.split("=", 1) for kv in a.storage_option)
    sch = schema()
    reader = pa.RecordBatchReader.from_batches(sch, batches(a.files))
    kw = {"max_rows_per_file": a.rows_per_file} if a.rows_per_file else {}
    lance.write_dataset(reader, a.out, schema=sch, mode="overwrite", storage_options=so or None, **kw)
    ds = lance.dataset(a.out, storage_options=so or None)
    print(f"wrote {ds.count_rows()} rows, {len(ds.get_fragments())} fragments to {a.out}")


if __name__ == "__main__":
    main()

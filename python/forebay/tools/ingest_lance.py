"""Build a forebay T1 (indexed) Lance dataset from media files.

    python -m forebay.tools.ingest_lance OUT_URI FILE [FILE ...] [--storage-option k=v ...]

Each row keeps the original container bytes verbatim (packed blob, never one object per file) plus
forebay's compact binary media index (blob) and planner metadata columns.

Audio codecs forebay cannot decode (e.g. AC-3) are kept as-is and flagged (`audio_decodable`), or with
`--transcode-audio flac|aac` the file is remuxed with the video stream copied untouched and only the
audio re-encoded (needs ffmpeg).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import shutil
import subprocess
import tempfile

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
        pa.field("audio_decodable", pa.bool_()),
        pa.field("audio_transcoded", pa.bool_()),
    ])


TRANSCODE = None  # set from --transcode-audio


def _transcode_audio(path, codec):
    """Remux `path` with video copied and audio re-encoded to `codec`; returns the new file path."""
    tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(path)[1], delete=False)
    tmp.close()
    enc = {"flac": ["-c:a", "flac"], "aac": ["-c:a", "aac", "-b:a", "192k"]}[codec]
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", path, "-map", "0:v:0", "-map", "0:a?",
                    "-c:v", "copy", *enc, tmp.name], check=True)
    return tmp.name


def _row(i_path):
    i, path = i_path
    index, s = fb.ingest(path)
    src, transcoded = path, False
    if TRANSCODE and s.get("audio_codec") and not s.get("audio_decodable"):
        src = _transcode_audio(path, TRANSCODE)
        index, s = fb.ingest(src)
        transcoded = True
    with open(src, "rb") as f:
        media = f.read()
    if transcoded:
        os.unlink(src)
    s["audio_transcoded"] = transcoded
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
        pa.array(get("audio_decodable"), pa.bool_()),
        pa.array([r[4]["audio_transcoded"] for r in rows], pa.bool_()),
    ], schema=sch)


def main(argv=None):
    import lance

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--storage-option", action="append", default=[], metavar="K=V")
    ap.add_argument("--rows-per-file", type=int, default=None, help="rows per Lance fragment")
    ap.add_argument("--transcode-audio", choices=["flac", "aac"], default=None,
                    help="re-encode audio forebay cannot decode (video is copied untouched)")
    a = ap.parse_args(argv)
    global TRANSCODE
    TRANSCODE = a.transcode_audio
    if TRANSCODE and shutil.which("ffmpeg") is None:
        ap.error("--transcode-audio needs ffmpeg")
    so = dict(kv.split("=", 1) for kv in a.storage_option)
    sch = schema()
    reader = pa.RecordBatchReader.from_batches(sch, batches(a.files))
    kw = {"max_rows_per_file": a.rows_per_file} if a.rows_per_file else {}
    lance.write_dataset(reader, a.out, schema=sch, mode="overwrite", storage_options=so or None, **kw)
    ds = lance.dataset(a.out, storage_options=so or None)
    print(f"wrote {ds.count_rows()} rows, {len(ds.get_fragments())} fragments to {a.out}")


if __name__ == "__main__":
    main()

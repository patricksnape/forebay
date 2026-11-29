"""Build a forebay T1 (indexed) Lance dataset from media files or folders.

    python -m forebay.tools.ingest_lance OUT_URI FILE_OR_DIR [...] [--gop S] [--short-side N]
        [--seed 0] [--workers 8] [--no-manifest] [--storage-option k=v ...]

Each row keeps the container bytes verbatim (packed blob, never one object per file) plus forebay's
compact binary media index (blob) and planner metadata columns (duration, size, fps, keyframes, ...).
Directories are walked recursively; a file's first sub-directory is its class (`label`: index in the
sorted class names, `class`: the name), as for a folder source. Rows are written in a seeded random
order (--seed -1 keeps input order) so runs of adjacent rows mix classes. The forebay manifest
(`OUT_URI/_forebay`) is built at the end (--no-manifest skips it).

--gop S / --short-side N re-encode the video on the way in (H.264, a keyframe every S seconds, short
side scaled to N; audio copied): what `Pipeline.explain()` suggests for long-GOP or oversized sources.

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
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

import forebay._forebay as fb
from forebay._typing import JSON
from forebay.host import cores

if TYPE_CHECKING:
    from forebay.options import Encoder, X264Preset

#: One ingested row: (id, source path, media bytes, media index bytes, ingest stats, label, class name).
_Row: TypeAlias = tuple[int, str, bytes, bytes, JSON, int, str | None]

def schema() -> dict[str, Any]:
    """The dataset's columns (`forebay.lance` types)."""
    from forebay import lance as fl

    return {"id": np.int64, "source": str, "label": np.int64, "class": str, "media": fl.Blob(),
            "media_index": fl.Blob(), "format": str, "duration_s": np.float64, "video_codec": str, "width": np.int32,
            "height": np.int32, "fps": np.float32, "frames": np.int32, "keyframe_times": fl.List(np.float32),
            "audio_codec": str, "audio_rate": np.int32, "audio_channels": np.int32, "audio_decodable": np.bool_,
            "audio_transcoded": np.bool_}


TRANSCODE: str | None = None  # set from --transcode-audio
REENCODE: tuple[float | None, int | None] | None = None  # (gop seconds | None, short side | None), set from --gop / --short-side
MEDIA_EXT = (".mp4", ".m4v", ".mov", ".mkv", ".webm")


def encode_video(path: str, dst: str, gop: float | None = None, short_side: int | None = None, crf: int = 20,
                 preset: "X264Preset | None" = None, encoder: "Encoder | None" = None) -> str:
    """H.264 re-encode of `path` into `dst`.

    A keyframe every `gop` seconds (on a fixed time grid,
    no scene-cut keyframes), short side scaled to `short_side`, audio copied. encoder fb.Encoder.X264
    (default: libx264 `preset` (fb.X264Preset, default VERYFAST), CRF `crf`) or NVENC (h264_nvenc p4,
    constant quality `crf`, forced IDRs)."""
    from forebay.options import Encoder, X264Preset

    encoder = Encoder.of(Encoder.X264 if encoder is None else encoder, "encode_video(encoder=)")
    preset = X264Preset.of(X264Preset.VERYFAST if preset is None else preset, "encode_video(preset=)")
    vf: list[str] = []
    if short_side:
        vf = ["-vf", f"scale='if(lt(iw,ih),{short_side},-2)':'if(lt(iw,ih),-2,{short_side})'"]
    kf = ["-force_key_frames", f"expr:gte(t,n_forced*{gop})"] if gop else []
    if encoder is Encoder.X264:
        enc = ["-c:v", "libx264", "-preset", preset.value, "-crf", str(crf), *(["-sc_threshold", "0"] if gop else [])]
    else:
        # Only the forced keyframes (a GOP longer than any clip), as IDRs; no scene-cut I-frames.
        enc = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
               *(["-forced-idr", "1", "-g", "100000", "-no-scenecut", "1"] if gop else [])]
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", path, "-map", "0:v:0",
                    "-map", "0:a?", *vf, "-fps_mode", "passthrough", *enc, "-pix_fmt", "yuv420p", *kf,
                    "-c:a", "copy", "-movflags", "+faststart", dst], check=True)
    return dst


def _reencode(path: str, gop: float | None, short_side: int | None) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    return encode_video(path, tmp.name, gop, short_side)


def collect(inputs: Iterable[str]) -> list[tuple[str, str | None]]:
    """(path, class name | None) for every media file in `inputs` (files, or directories walked)."""
    out: list[tuple[str, str | None]] = []
    for p in inputs:
        if os.path.isdir(p):
            for root, _, files in os.walk(p, followlinks=True):
                for f in files:
                    if f.lower().endswith(MEDIA_EXT):
                        full = os.path.join(root, f)
                        rel = os.path.relpath(full, p).split(os.sep)
                        out.append((full, rel[0] if len(rel) > 1 else None))
        else:
            out.append((p, None))
    return sorted(out)


def _transcode_audio(path: str, codec: str) -> str:
    """Remux `path` with video copied and audio re-encoded to `codec`; returns the new file path."""
    tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(path)[1], delete=False)
    tmp.close()
    enc = {"flac": ["-c:a", "flac"], "aac": ["-c:a", "aac", "-b:a", "192k"]}[codec]
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", path, "-map", "0:v:0", "-map", "0:a?",
                    "-c:v", "copy", *enc, tmp.name], check=True)
    return tmp.name


def _row(i_path: tuple[int, str]) -> tuple[int, str, bytes, bytes, JSON]:
    i, path = i_path
    src, temp, audio_transcoded = path, False, False
    if REENCODE:
        src, temp = _reencode(path, *REENCODE), True
    index, s = fb.ingest(src)
    if TRANSCODE and s.get("audio_codec") and not s.get("audio_decodable"):
        new = _transcode_audio(src, TRANSCODE)
        if temp:
            os.unlink(src)
        src, temp, audio_transcoded = new, True, True
        index, s = fb.ingest(src)
    with open(src, "rb") as f:
        media = f.read()
    if temp:
        os.unlink(src)
    s["audio_transcoded"] = audio_transcoded
    return i, path, media, index, s


def batches(paths: Sequence[str], rows_per_batch: int = 32, workers: int | None = None,
            labels: Mapping[str, tuple[int, str | None]] | None = None) -> Iterator[dict[str, Any]]:
    """The ingested rows of `paths` (indexed, optionally re-encoded) in batches of `rows_per_batch`."""
    labels = labels or {}
    with cf.ThreadPoolExecutor(workers or min(8, cores())) as ex:
        buf: list[_Row] = []
        for row in ex.map(_row, enumerate(paths)):
            buf.append(row + labels.get(row[1], (-1, None)))
            if len(buf) == rows_per_batch:
                yield _batch(buf)
                buf = []
        if buf:
            yield _batch(buf)


def _batch(rows: Sequence[_Row]) -> dict[str, Any]:
    def get(k: str) -> list[Any]:
        return [r[4].get(k) for r in rows]

    return {"id": [r[0] for r in rows], "source": [str(r[1]) for r in rows], "label": [r[5] for r in rows],
            "class": [r[6] for r in rows], "media": [r[2] for r in rows], "media_index": [r[3] for r in rows],
            **{k: get(k) for k in ("format", "duration_s", "video_codec", "width", "height", "fps", "frames",
                                   "keyframe_times", "audio_codec", "audio_rate", "audio_channels",
                                   "audio_decodable")},
            "audio_transcoded": [r[4]["audio_transcoded"] for r in rows]}


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    from forebay import lance as fl

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("files", nargs="+", help="media files and/or directories (walked; first sub-directory = class)")
    ap.add_argument("--seed", type=int, default=0, help="row order shuffle seed (-1: input order)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--gop", type=float, default=None, help="re-encode: a keyframe every GOP seconds")
    ap.add_argument("--short-side", type=int, default=None, help="re-encode: scale the short side to N pixels")
    ap.add_argument("--no-manifest", action="store_true", help="skip building OUT/_forebay")
    ap.add_argument("--storage-option", action="append", default=[], metavar="K=V")
    ap.add_argument("--rows-per-file", type=int, default=None, help="rows per Lance fragment")
    ap.add_argument("--transcode-audio", choices=["flac", "aac"], default=None,
                    help="re-encode audio forebay cannot decode (video is copied untouched)")
    a = ap.parse_args(argv)
    global TRANSCODE, REENCODE
    TRANSCODE = a.transcode_audio
    if a.gop or a.short_side:
        REENCODE = (a.gop, a.short_side)
    if (TRANSCODE or REENCODE) and shutil.which("ffmpeg") is None:
        ap.error("--transcode-audio / --gop / --short-side need ffmpeg")
    so = dict(kv.split("=", 1) for kv in a.storage_option)
    found = collect(a.files)
    if not found:
        ap.error("no media files found")
    classes = sorted({c for _, c in found if c is not None})
    labels = {p: (classes.index(c), c) if c is not None else (-1, None) for p, c in found}
    paths = [p for p, _ in found]
    if a.seed >= 0:
        import random

        random.Random(a.seed).shuffle(paths)
    fl.write(a.out, schema(), batches(paths, workers=a.workers, labels=labels), mode="overwrite",
             storage_options=so or None, max_rows_per_file=a.rows_per_file)
    info = fl.info(a.out, so or None)
    print(f"wrote {info.rows} rows, {info.fragments} fragments to {a.out}")
    if not a.no_manifest:
        build_manifest(a.out, so)


def build_manifest(uri: str, storage_options: Mapping[str, str] | None = None, quiet: bool = False) -> None:
    """Build the forebay manifest of a video dataset written by this tool."""
    from forebay import lance as fl

    fl.build_manifest(uri, blobs=["media", "media_index"],
                                                 columns=["label", "duration_s", "width", "height", "fps", "source"],
                                                 storage_options=storage_options)
    if not quiet:
        print(f"manifest: {uri.rstrip('/')}/_forebay")


if __name__ == "__main__":
    main()

r"""Build a forebay video dataset from media files or folders.

    python -m forebay.tools.ingest_video DATASET_DIR FILE_OR_DIR [...] [--gop S] [--short-side N] \
        [--encoder x264|nvenc] [--ffmpeg PROGRAM] [--seed 0] [--workers 8] [--endpoint URL]

Each row keeps the container bytes verbatim (in the media files, never one object per file) plus
forebay's compact binary media index and planner metadata columns (duration, size, fps, keyframes,
...), written with `forebay.writer`. Directories are walked recursively; a file's first
sub-directory is its class (`label`: index in the sorted class names, `class`: the name), as for a
folder source. Rows are written in a seeded random order (--seed -1 keeps input order) so runs of
adjacent rows mix classes. The manifest (`DATASET_DIR/_forebay`) is written with them.

--gop S / --short-side N re-encode the video on the way in (H.264, a keyframe every S seconds, short
side scaled to N; audio copied): what `Pipeline.explain()` suggests for long-GOP or oversized
sources. --encoder x264 (default) runs libx264 in the ffmpeg program (--ffmpeg, default `ffmpeg`);
nvenc encodes on the GPU in-process.

Audio codecs forebay cannot decode (e.g. AC-3) are kept as-is and flagged (`audio_decodable`), or
with `--transcode-audio flac|aac` the file is remuxed with the video stream copied untouched and
only the audio re-encoded (in the ffmpeg program).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from forebay import _forebay
from forebay._typing import JSON
from forebay.host import cores

if TYPE_CHECKING:
    from forebay.options import Encoder, X264Preset

#: An ingested row: (id, source path, media bytes, media index bytes, ingest stats, label, class).
_Row: TypeAlias = tuple[int, str, bytes, bytes, JSON, int, str | None]


def schema() -> dict[str, Any]:
    """The dataset's columns (`forebay.writer` types)."""
    from forebay import writer

    return {
        "id": np.int64,
        "source": str,
        "label": np.int64,
        "class": str,
        "media": writer.Blob(),
        "media_index": writer.Blob(),
        "format": str,
        "duration_s": np.float64,
        "video_codec": str,
        "width": np.int32,
        "height": np.int32,
        "fps": np.float32,
        "frames": np.int32,
        "keyframe_times": writer.List(np.float32),
        "audio_codec": str,
        "audio_rate": np.int32,
        "audio_channels": np.int32,
        "audio_decodable": np.bool_,
        "audio_transcoded": np.bool_,
    }


# Set from --transcode-audio.
TRANSCODE: str | None = None
# (gop seconds | None, short side | None, encoder), set from --gop / --short-side / --encoder
REENCODE: "tuple[float | None, int | None, Encoder] | None" = None
# Set from --ffmpeg.
FFMPEG = "ffmpeg"
MEDIA_EXT = (".mp4", ".m4v", ".mov", ".mkv", ".webm")


def encode_video(
    video_path: str,
    mp4_path: str,
    gop: float | None = None,
    short_side: int | None = None,
    crf: int = 20,
    preset: "X264Preset | None" = None,
    encoder: "Encoder | None" = None,
    ffmpeg: str = "ffmpeg",
) -> str:
    """Re-encode the video at `video_path` as H.264 in the MP4 file `mp4_path`, copying its audio.

    Keyframes are placed every `gop` seconds on a fixed time grid, with no keyframes added at scene
    cuts, and the short side is scaled down to at most `short_side`. The encoder is one of two:

    - `forebay.options.Encoder.X264`, the default, runs libx264 in the `ffmpeg` program, because
      libx264 is GPL-licensed and Forebay does not link it. It uses `preset`, a
      `forebay.options.X264Preset` that defaults to `VERYFAST`, and the constant rate factor `crf`.
    - `forebay.options.Encoder.NVENC` encodes in-process on an NVIDIA GPU, with preset p4, constant
      quality `crf`, and the keyframes forced as IDR frames.

    Args:
        video_path: The source video.
        mp4_path: The MP4 file to write.
        gop: The seconds between keyframes. `None` keeps the encoder's own placement.
        short_side: The largest short side, in pixels. `None` keeps the source size.
        crf: The constant rate factor with x264, or the constant-quality level with NVENC.
        preset: The x264 preset. `None` means `VERYFAST`.
        encoder: The `forebay.options.Encoder`. `None` means `X264`.
        ffmpeg: The ffmpeg program that runs x264.

    Returns:
        `mp4_path`."""
    from forebay import _forebay
    from forebay.options import Encoder, X264Preset

    encoder = Encoder.of(Encoder.X264 if encoder is None else encoder, "encode_video(encoder=)")
    preset = X264Preset.of(
        X264Preset.VERYFAST if preset is None else preset, "encode_video(preset=)"
    )
    _forebay.encode_video(
        video_path, mp4_path, gop, short_side, crf, encoder.value, preset.value, ffmpeg
    )
    return mp4_path


def _reencode(path: str, gop: float | None, short_side: int | None, encoder: "Encoder") -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    return encode_video(path, tmp.name, gop, short_side, encoder=encoder, ffmpeg=FFMPEG)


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
    from forebay import _forebay

    tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(path)[1], delete=False)
    tmp.close()
    _forebay.transcode_audio(path, tmp.name, codec, FFMPEG)
    return tmp.name


def _row(i_path: tuple[int, str]) -> tuple[int, str, bytes, bytes, JSON]:
    i, path = i_path
    src, temp, audio_transcoded = path, False, False
    if REENCODE:
        src, temp = _reencode(path, *REENCODE), True
    index, s = _forebay.ingest(src)
    if TRANSCODE and s.get("audio_codec") and not s.get("audio_decodable"):
        new = _transcode_audio(src, TRANSCODE)
        if temp:
            os.unlink(src)
        src, temp, audio_transcoded = new, True, True
        index, s = _forebay.ingest(src)
    with open(src, "rb") as f:
        media = f.read()
    if temp:
        os.unlink(src)
    s["audio_transcoded"] = audio_transcoded
    return i, path, media, index, s


def batches(
    paths: Sequence[str],
    rows_per_batch: int = 32,
    workers: int | None = None,
    labels: Mapping[str, tuple[int, str | None]] | None = None,
) -> Iterator[dict[str, Any]]:
    """`paths`' ingested rows (indexed, optionally re-encoded) in batches of `rows_per_batch`."""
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

    return {
        "id": [r[0] for r in rows],
        "source": [str(r[1]) for r in rows],
        "label": [r[5] for r in rows],
        "class": [r[6] for r in rows],
        "media": [r[2] for r in rows],
        "media_index": [r[3] for r in rows],
        **{
            k: get(k)
            for k in (
                "format",
                "duration_s",
                "video_codec",
                "width",
                "height",
                "fps",
                "frames",
                "keyframe_times",
                "audio_codec",
                "audio_rate",
                "audio_channels",
                "audio_decodable",
            )
        },
        "audio_transcoded": [r[4]["audio_transcoded"] for r in rows],
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    from forebay import writer
    from forebay.options import Encoder

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dataset_dir")
    ap.add_argument(
        "files",
        nargs="+",
        help="media files and/or directories (walked; first sub-directory = class)",
    )
    ap.add_argument("--seed", type=int, default=0, help="row order shuffle seed (-1: input order)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument(
        "--gop", type=float, default=None, help="re-encode: a keyframe every GOP seconds"
    )
    ap.add_argument(
        "--short-side", type=int, default=None, help="re-encode: scale the short side to N pixels"
    )
    ap.add_argument(
        "--encoder",
        choices=[e.value for e in Encoder],
        default=Encoder.X264.value,
        help="re-encode: x264 (in the ffmpeg program) or nvenc (on the GPU, in-process)",
    )
    ap.add_argument(
        "--ffmpeg", default="ffmpeg", help="the ffmpeg program (x264 re-encodes, --transcode-audio)"
    )
    ap.add_argument(
        "--endpoint", default=None, help="object-store endpoint for an s3:// DATASET_DIR"
    )
    ap.add_argument(
        "--transcode-audio",
        choices=["flac", "aac"],
        default=None,
        help="re-encode audio forebay cannot decode (video is copied untouched)",
    )
    a = ap.parse_args(argv)
    global TRANSCODE, REENCODE, FFMPEG
    TRANSCODE, FFMPEG = a.transcode_audio, a.ffmpeg
    encoder = Encoder(a.encoder)
    if a.gop or a.short_side:
        REENCODE = (a.gop, a.short_side, encoder)
    needs = TRANSCODE or (REENCODE and encoder is Encoder.X264)
    if needs and shutil.which(FFMPEG) is None:
        ap.error(
            f"--transcode-audio and x264 re-encodes need the ffmpeg program ({FFMPEG!r} not found)"
        )
    found = collect(a.files)
    if not found:
        ap.error("no media files found")
    classes = sorted({c for _, c in found if c is not None})
    labels = {p: (classes.index(c), c) if c is not None else (-1, None) for p, c in found}
    paths = [p for p, _ in found]
    if a.seed >= 0:
        import random

        random.Random(a.seed).shuffle(paths)
    written = writer.write(
        a.dataset_dir,
        schema(),
        batches(paths, workers=a.workers, labels=labels),
        endpoint=a.endpoint,
        overwrite=True,
        builder="forebay.tools.ingest_video",
    )
    print(f"wrote {written.rows} rows to {a.dataset_dir}")


if __name__ == "__main__":
    main()

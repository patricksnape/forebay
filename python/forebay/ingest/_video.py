"""`forebay.ingest.video`: media files as one dataset, with their indexes and metadata."""

from __future__ import annotations

import concurrent.futures as cf
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from forebay import _forebay
from forebay._checks import positive
from forebay._indexed import Indexed
from forebay._output import check_output, is_written
from forebay._paths import path_str
from forebay._typing import JSON
from forebay.host import cores
from forebay.index._files import AUDIO_EXT
from forebay.ingest._common import Progress, expand, shuffled

if TYPE_CHECKING:
    from forebay.options import Codec, Encoder, X264Preset

#: An ingested row: (id, source path, media bytes, media index bytes, ingest stats, label, class).
_Row: TypeAlias = tuple[int, str, bytes, bytes, JSON, int, str | None]


def schema() -> dict[str, Any]:
    """The dataset's columns (`forebay.writer` types)."""
    from forebay import writer

    return {
        "id": np.int64,
        "source": str,
        "label": np.int64,
        "class": writer.Category(),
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


MEDIA_EXT = (".mp4", ".m4v", ".mov", ".mkv", ".webm", *AUDIO_EXT)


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


@dataclass(frozen=True)
class _Convert:
    """What `video` changes in a file before it is stored."""

    gop: float | None = None
    short_side: int | None = None
    encoder: Encoder | None = None
    #: The audio codec that replaces one forebay cannot decode.
    audio: Codec | None = None
    ffmpeg: str = "ffmpeg"

    @property
    def video(self) -> bool:
        """Whether the pictures are encoded again."""
        return self.gop is not None or self.short_side is not None


def _reencode(path: str, to: _Convert) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp.close()
    return encode_video(path, tmp.name, to.gop, to.short_side, encoder=to.encoder, ffmpeg=to.ffmpeg)


def collect(inputs: Iterable[str]) -> list[tuple[str, str | None]]:
    """(path, class name | None) for every media file in `inputs` (files, or directories walked)."""
    out: list[tuple[str, str | None]] = []
    for p in inputs:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p, followlinks=True):
                dirs[:] = [d for d in dirs if not is_written(root, d)]
                for f in files:
                    if f.lower().endswith(MEDIA_EXT) and not f.startswith("."):
                        full = os.path.join(root, f)
                        rel = os.path.relpath(full, p).split(os.sep)
                        out.append((full, rel[0] if len(rel) > 1 else None))
        else:
            out.append((p, None))
    return sorted(out)


def _transcode_audio(path: str, codec: str, ffmpeg: str) -> str:
    """Remux `path` with video copied and audio re-encoded to `codec`; returns the new file path."""
    from forebay import _forebay

    tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(path)[1], delete=False)
    tmp.close()
    _forebay.transcode_audio(path, tmp.name, codec, ffmpeg)
    return tmp.name


def _row(to: _Convert, i_path: tuple[int, str]) -> tuple[int, str, bytes, bytes, JSON]:
    i, path = i_path
    src, temp, audio_transcoded = path, False, False
    if to.video:
        src, temp = _reencode(path, to), True
    index, s = _forebay.ingest(src)
    if to.audio is not None and s.get("audio_codec") and not s.get("audio_decodable"):
        new = _transcode_audio(src, to.audio.value, to.ffmpeg)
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
    to: _Convert = _Convert(),
) -> Iterator[dict[str, Any]]:
    """`paths`' ingested rows (indexed, optionally re-encoded) in batches of `rows_per_batch`."""
    labels = labels or {}
    with cf.ThreadPoolExecutor(workers or min(8, cores())) as ex:
        buf: list[_Row] = []
        for row in ex.map(partial(_row, to), enumerate(paths)):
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


def video(
    dataset_dir: str | os.PathLike[str],
    media_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    seed: int | None = 0,
    gop: float | None = None,
    short_side: int | None = None,
    encoder: Encoder | None = None,
    transcode_audio: Codec | None = None,
    ffmpeg: str = "ffmpeg",
    workers: int | None = None,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Write a dataset from video and audio files, as they are or encoded again.

    Each row has a file's bytes as the column `media` and forebay's index of its packets as
    `media_index`, with its duration, size, frame rate, codecs and keyframe times. Directories are
    searched recursively for video and audio files, by their extensions, and a file's first
    directory below them is its class: `class` has the name and `label` its position in the sorted
    names. To read the files where they are instead, use
    [`forebay.index.files`][forebay.index.files].

    ```python
    written = forebay.ingest.video("data/ds", "data/videos", gop=0.5)
    ```

    Args:
        dataset_dir: Where to write the dataset: a directory, or an `s3://` prefix.
        media_paths: A file, a directory, a glob, or a list of files and directories.
        seed: The seed of the random order the rows are written in, so that rows stored next to
            each other mix classes. `None` keeps the order of the sorted paths.
        gop: Encode the video again as H.264 with a keyframe every `gop` seconds. The audio is
            copied. `None` places no keyframes.
        short_side: Encode the video again with its short side scaled down to this many pixels.
        encoder: What encodes the video. `None` is `forebay.options.Encoder.X264`, which runs in the
            `ffmpeg` program. `forebay.options.Encoder.NVENC` uses the GPU.
        transcode_audio: Encode audio that forebay cannot decode, such as AC-3, as
            `forebay.Codec.FLAC` or `forebay.Codec.AAC`, in the `ffmpeg` program. The video is
            copied. `None` stores such audio as it is, and the column `audio_decodable` is false.
        ffmpeg: The ffmpeg program.
        workers: How many files are read at once. `None` is one per core, at most 8.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        overwrite: Replace a dataset already at `dataset_dir`. Its files are deleted once the new
            dataset is complete.

    Returns:
        An [`Indexed`][forebay.index.Indexed]: the written dataset as `.dataset`.

    Raises:
        FileExistsError: `dataset_dir` holds a dataset and `overwrite` is false, or files that are
            not a dataset's.
        FileNotFoundError: A path does not exist, or the ffmpeg program is needed and missing.
        ValueError: There are no media files, or an option is out of range."""
    from forebay import writer
    from forebay.options import Codec, Encoder

    dataset_dir = path_str(dataset_dir)
    if gop is not None:
        positive(gop, "forebay.ingest.video(gop=)")
    if short_side is not None:
        positive(short_side, "forebay.ingest.video(short_side=)")
    encoder = Encoder.of(
        Encoder.X264 if encoder is None else encoder, "forebay.ingest.video(encoder=)"
    )
    if transcode_audio is not None:
        transcode_audio = Codec.of_any(
            transcode_audio, "forebay.ingest.video(transcode_audio=)", (Codec.FLAC, Codec.AAC)
        )
    to = _Convert(gop, short_side, encoder, transcode_audio, ffmpeg)
    x264 = to.video and encoder is Encoder.X264
    if (x264 or transcode_audio is not None) and shutil.which(ffmpeg) is None:
        raise FileNotFoundError(
            f"forebay.ingest.video(ffmpeg=): no program {ffmpeg!r}, which encodes audio, and video "
            "with forebay.options.Encoder.X264"
        )
    given = expand("forebay.ingest.video(media_paths=)", media_paths, dataset_dir)
    check_output("forebay.ingest.video", dataset_dir, overwrite, endpoint, given)
    found = collect(given)
    if not found:
        raise ValueError(
            f"forebay.ingest.video: no media files in {media_paths!r}: a "
            f"directory is searched for {', '.join(MEDIA_EXT)}"
        )
    classes = sorted({c for _, c in found if c is not None})
    labels = {p: (classes.index(c), c) if c is not None else (-1, None) for p, c in found}
    paths = shuffled("forebay.ingest.video", [p for p, _ in found], seed)
    progress = Progress("files", dataset_dir)
    written = writer.write(
        dataset_dir,
        schema(),
        progress.counted(batches(paths, workers=workers, labels=labels, to=to)),
        endpoint=endpoint,
        overwrite=overwrite,
        builder="forebay.ingest.video",
    )
    progress.finish()
    return written

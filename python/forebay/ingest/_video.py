"""`forebay.ingest.video`: media files as one dataset, with their indexes and metadata."""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import os
import shutil
import tempfile
import warnings
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from forebay import _forebay
from forebay._checks import positive
from forebay._indexed import Indexed
from forebay._inputs import OURS, by_extension, class_list
from forebay._output import check_output, is_written
from forebay._paths import path_str
from forebay._typing import JSON
from forebay.host import cores
from forebay.index._files import AUDIO_EXT
from forebay.ingest._common import Progress, expand, shuffled

if TYPE_CHECKING:
    from forebay.options import Codec, Encoder, X264Preset

#: An ingested file: its path, its media bytes, its media index's bytes and its facts.
_Media: TypeAlias = tuple[str, bytes, bytes, JSON]


def schema(classes: Sequence[str]) -> dict[str, Any]:
    """The dataset's columns (`forebay.writer` types), with the class names in label order."""
    from forebay import writer

    return {
        "id": np.int64,
        "source": str,
        "label": np.int64,
        "class": writer.Category(classes),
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


#: The files that a directory is searched for.
MEDIA_EXT = (
    *(".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".3gp", ".3g2", ".f4v", ".mka"),
    *AUDIO_EXT,
)
#: Media files that forebay cannot store as they are, because of how they hold their packets or of
#: what is in them.
_OTHER_MEDIA = (
    *(".mpg", ".mpeg", ".vob", ".ts", ".mts", ".m2ts", ".flv", ".wmv", ".asf", ".ogv", ".mxf"),
    *(".rm", ".rmvb", ".divx", ".h264", ".264", ".hevc", ".h265", ".ivf", ".y4m", ".gif"),
    *(".wma", ".ac3", ".eac3", ".dts", ".aif", ".aiff", ".aifc", ".caf", ".au", ".amr", ".ape"),
)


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


def _raise(e: OSError) -> None:
    raise e


@dataclass(frozen=True)
class _Found:
    """The media files of the inputs."""

    #: (path, class name | None), sorted.
    files: list[tuple[str, str | None]]
    #: The folders directly in the directories given.
    folders: set[str]
    #: Media files of other extensions than `MEDIA_EXT`.
    skipped: list[str]


def collect(inputs: Iterable[str]) -> _Found:
    """The media files in `inputs` (files, or directories searched).

    Files and folders whose names start with a dot are left out, and so are forebay's own.

    Raises:
        OSError: A directory cannot be read."""
    out: list[tuple[str, str | None]] = []
    folders: set[str] = set()
    skipped: list[str] = []
    for p in inputs:
        if not os.path.isdir(p):
            out.append((p, None))
            continue
        for root, dirs, files in os.walk(p, followlinks=True, onerror=_raise):
            dirs[:] = [d for d in dirs if not d.startswith(".") and not is_written(root, d)]
            if root == p:
                folders.update(dirs)
            for f in files:
                full = os.path.join(root, f)
                if f.startswith("."):
                    continue
                if f.lower().endswith(MEDIA_EXT):
                    rel = os.path.relpath(full, p).split(os.sep)
                    out.append((full, rel[0] if len(rel) > 1 else None))
                elif f.lower().endswith(_OTHER_MEDIA):
                    skipped.append(full)
    return _Found(sorted(out, key=lambda x: (x[0], x[1] or "")), folders, sorted(skipped))


def _warn(message: str) -> None:
    warnings.warn(f"forebay.ingest.video: {message}", skip_file_prefixes=OURS)


def _shown(paths: Sequence[str]) -> str:
    return ", ".join(paths[:3]) + (", ..." if len(paths) > 3 else "")


def _warn_unlabeled(files: Sequence[tuple[str, str | None]]) -> None:
    """Warn when files have no class although their folders suggest one."""
    loose = [p for p, c in files if c is None]
    if not loose:
        return
    if len(loose) < len(files):
        _warn(
            f"{len(loose)} of {len(files)} files are in no class folder ({_shown(loose)}): their "
            "label is -1"
        )
    elif len({os.path.dirname(os.path.abspath(p)) for p in loose}) > 1:
        _warn(
            "the files are in several folders and have no class. A file's class is the first "
            "folder below a directory in media_paths, so pass the parent directory of the class "
            "folders, not the folders or a glob"
        )


@dataclass(frozen=True)
class _Bad:
    """A file that cannot be stored, and why."""

    path: str
    why: str


def _row(to: _Convert, temp_dir: str, i_path: tuple[int, str]) -> _Media | _Bad:
    i, path = i_path
    with open(path, "rb"):
        # (a file that cannot be read is an error, and one that is damaged is left out)
        pass
    made: list[str] = []

    def temp(suffix: str) -> str:
        made.append(os.path.join(temp_dir, f"{i}-{len(made)}{suffix}"))
        return made[-1]

    try:
        index, s = _forebay.ingest(path)
        src, transcoded = path, False
        if to.video and s.get("video_codec"):
            src = encode_video(
                path,
                temp(".mp4"),
                to.gop,
                to.short_side,
                encoder=to.encoder,
                ffmpeg=to.ffmpeg,
            )
            index, s = _forebay.ingest(src)
        if to.audio is not None and s.get("audio_codec") and not s.get("audio_decodable"):
            # (a QuickTime file cannot hold FLAC, and an MP4 file can)
            mp4 = "mp4" in str(s.get("format"))
            new = temp(".mp4" if mp4 else ".mkv")
            _forebay.transcode_audio(src, new, to.audio.value, to.ffmpeg)
            src, transcoded = new, True
            index, s = _forebay.ingest(src)
        with open(src, "rb") as f:
            media = f.read()
    except RuntimeError as e:
        text = str(e)
        return _Bad(path, text if path in text else f"{path}: {text}")
    finally:
        for m in made:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(m)
    s["audio_transcoded"] = transcoded
    return path, media, index, s


def batches(
    paths: Sequence[str],
    labels: Mapping[str, tuple[int, str | None]],
    bad: list[_Bad],
    rows_per_batch: int = 32,
    workers: int | None = None,
    to: _Convert = _Convert(),
) -> Iterator[dict[str, Any]]:
    """`paths`' ingested rows (indexed, optionally re-encoded) in batches of `rows_per_batch`.

    The files that cannot be ingested have no row, and go to `bad`."""
    with (
        tempfile.TemporaryDirectory(prefix="forebay-", ignore_cleanup_errors=True) as d,
        cf.ThreadPoolExecutor(workers or min(8, cores())) as ex,
    ):
        done, buf = 0, []
        try:
            for row in ex.map(partial(_row, to, d), enumerate(paths)):
                if isinstance(row, _Bad):
                    bad.append(row)
                    continue
                buf.append(row)
                if len(buf) == rows_per_batch:
                    yield _batch(buf, done, labels)
                    done, buf = done + len(buf), []
        finally:
            ex.shutdown(cancel_futures=True)
        if buf:
            yield _batch(buf, done, labels)


def _batch(
    rows: Sequence[_Media], first: int, labels: Mapping[str, tuple[int, str | None]]
) -> dict[str, Any]:
    def get(k: str) -> list[Any]:
        return [s.get(k) for *_, s in rows]

    return {
        "id": list(range(first, first + len(rows))),
        "source": [p for p, *_ in rows],
        "label": [labels[p][0] for p, *_ in rows],
        "class": [labels[p][1] for p, *_ in rows],
        "media": [m for _, m, _, _ in rows],
        "media_index": [x for _, _, x, _ in rows],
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
                "audio_transcoded",
            )
        },
    }


def video(
    dataset_dir: str | os.PathLike[str],
    media_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    classes: Sequence[str] | None = None,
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
    `media_index`, with its duration, size, frame rate, codecs and keyframe times. To read
    the files where they are instead, use [`forebay.index.files`][forebay.index.files].

    ```python
    written = forebay.ingest.video("data/ds", "data/videos", gop=0.5)
    ```

    Directories are searched recursively for video and audio files, by their extensions. The first
    folder below a directory in `media_paths` is the class of the files in it, so pass the directory
    that holds the class folders, not the folders themselves or a glob. `class` has the name and
    `label` its position in the list of classes, or -1 without one. A class folder without media
    files keeps its number, with a warning.

    A file that is damaged, or that cannot be encoded, is left out with a warning that names it.

    Args:
        dataset_dir: Where to write the dataset: a directory, or an `s3://` prefix.
        media_paths: A directory, a file, a glob, or a list of files and directories.
        classes: The class names in label order, for example another split's
            (`forebay.Dataset(train).classes`), so that the same class has the same label in both.
            `None` sorts the names of the folders.
        seed: The seed of the random order the rows are written in, so that rows stored next to
            each other mix classes. `None` keeps the order of the sorted paths.
        gop: Encode the video again as H.264 with a keyframe every `gop` seconds. The audio is
            copied. `None` places no keyframes. A file without video is stored as it is.
        short_side: Encode the video again with its short side scaled down to this many pixels.
        encoder: What encodes the video. `None` is `forebay.options.Encoder.X264`, which runs in the
            `ffmpeg` program. `forebay.options.Encoder.NVENC` uses the GPU.
        transcode_audio: Encode audio that forebay cannot decode, such as AC-3, as
            `forebay.Codec.FLAC` or `forebay.Codec.AAC`, in the `ffmpeg` program. The video is
            copied, into an MP4 or a Matroska file. `None` stores such audio as it is, and the
            column `audio_decodable` is false.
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
        OSError: A file or directory cannot be read.
        ValueError: There are no media files, none can be ingested, a folder is not in `classes`, or
            an option is out of range."""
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
    if found.skipped:
        _warn(
            f"left out {len(found.skipped)} media files of formats that forebay does not store: "
            f"{by_extension(found.skipped)} (such as {_shown(found.skipped)}). Rewrite them as "
            "MP4, for example with ffmpeg"
        )
    if not found.files:
        raise ValueError(
            f"forebay.ingest.video: no media files in {media_paths!r}: a "
            f"directory is searched for {', '.join(MEDIA_EXT)}"
        )
    _warn_unlabeled(found.files)
    used = {c for _, c in found.files if c is not None}
    names = class_list("forebay.ingest.video", used, found.folders if used else (), classes)
    code = {c: y for y, c in enumerate(names)}
    labels = {p: (code[c], c) if c is not None else (-1, None) for p, c in found.files}
    paths = shuffled("forebay.ingest.video", [p for p, _ in found.files], seed)
    progress = Progress("files", dataset_dir)
    bad: list[_Bad] = []

    def left_out() -> str:
        return "; ".join(b.why for b in bad[:3]) + ("; ..." if len(bad) > 3 else "")

    def rows() -> Iterator[dict[str, Any]]:
        yield from progress.counted(batches(paths, labels, bad, workers=workers, to=to))
        if len(bad) == len(paths):
            raise ValueError(
                f"forebay.ingest.video: none of the {len(paths)} files can be ingested: "
                f"{left_out()}"
            )

    written = writer.write(
        dataset_dir,
        schema(names),
        rows(),
        endpoint=endpoint,
        overwrite=overwrite,
        builder="forebay.ingest.video",
    )
    progress.finish()
    if bad:
        _warn(f"left out {len(bad)} of {len(paths)} files that cannot be ingested: {left_out()}")
    return written

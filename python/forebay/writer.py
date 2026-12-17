"""Write a dataset from values: blob columns into Arrow media files, everything else into the manifest.

This is the format `forebay.prime` writes, for data that is not in files yet: decoded frames, encoded tensors,
videos re-encoded on ingest. Rows go in the order they are written, `group_rows` per record batch, so a
group's values of one column are one contiguous range.

```python
from forebay import writer

schema = {"image": writer.Blob(), "label": np.int64, "speaker": writer.Category(), "caption": writer.Text(),
          "boxes": writer.List(np.float32)}
with writer.Writer("data/ds", schema) as w:
    w.write({"image": jpegs, "label": labels, "speaker": speakers, "caption": captions, "boxes": boxes})
ds = forebay.Dataset("data/ds")
```
"""
from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from forebay import _forebay, _table
from forebay._paths import location
from forebay.options import BlobFilter, Codec, DType, Encoder, Gop, Role, X264Preset, check_option
from forebay.tools import _manifest as M

if TYPE_CHECKING:
    from forebay import Pipeline
    from forebay.kinds import Kind
    from forebay.priming import Geometry


@dataclass(frozen=True)
class Blob:
    """A column of binary payloads (images, video, tensors), stored in the media files and read by byte range."""


@dataclass(frozen=True)
class List:
    """A column of lists of numbers of `dtype` (e.g. keyframe times, boxes).

    Args:
        dtype: The element type."""

    dtype: Any


@dataclass(frozen=True)
class Category:
    """A column of strings that name a category of each row (a speaker, a source, a split).

    The column is an attribute however many of its values differ: `Plan(where=)`, weights and `Pipeline.fields`
    use it, and `fields` delivers its int64 codes. A plain `str` column is a category only when at most half its
    values differ, and text otherwise."""


@dataclass(frozen=True)
class Text:
    """A column of free text (captions, transcripts), stored as text however few of its values differ.

    Text is not an attribute: `Pipeline.text` and `forebay.text` read it, filters and weights do not."""


@dataclass(frozen=True)
class Tensor:
    """A column of arrays of `dtype` and `shape`, stored as raw bytes or compressed (read with `Pipeline.tensor`).

    A value is cast to `dtype` when NumPy casts it safely or within its kind (float64 to float32), else refused.

    Args:
        dtype: The element type ([`forebay.DType`][forebay.DType] or a NumPy dtype).
        shape: Each array's shape; `None` for a first dimension that varies between rows (a ragged tensor, such as
            `(None, 16)`). The column's `forebay.kinds.Kind` records the shape.
        codec: `forebay.Codec.RAW` stores the array's bytes. `forebay.Codec.FBZC` stores them as a chunked,
            lossless zstd blob ([`encode_blob`][forebay.writer.encode_blob], with the byte-shuffle filter for
            dtypes of more than one byte); the tensor lane decodes it on its CPU threads. Compression helps
            when the data is compressible or the storage is remote.

    Raises:
        TypeError: `codec` is not a `forebay.Codec`.
        ValueError: `codec` is neither `RAW` nor `FBZC`.
    """

    dtype: Any
    shape: tuple[int | None, ...] = ()
    codec: Codec = Codec.RAW

    def __post_init__(self) -> None:
        """Check the codec."""
        object.__setattr__(self, "codec", Codec.of_any(self.codec, "Tensor(codec=)", (Codec.RAW, Codec.FBZC)))


@dataclass(frozen=True)
class Image:
    """A column of encoded images: how `Writer` encodes pixel arrays and how `forebay.prime` re-encodes an image column.

    A `Writer` value is an array `(height, width)` or `(height, width, channels)` of uint8 or uint16 (read with
    `Pipeline.image`). `forebay.prime` takes the column's encoded images. Each image is scaled so that its short
    side is at most `short_side` and its long side at most `max_side`, then encoded with `codec`. Images are
    never scaled up. Images are scaled with area interpolation and masks with nearest neighbour.

    ```python
    forebay.writer.Image()                                            # lossless PNG
    forebay.writer.Image(forebay.Codec.JPEG, short_side=320, quality=90)
    forebay.writer.Image(forebay.Codec.FBZC)                          # lossless, decodable on the GPU
    ```

    Args:
        codec: `forebay.Codec.PNG` is lossless (a `Writer` takes 1 to 4 channels, 8 or 16 bits). `JPEG` is lossy
            (8-bit RGB). `FBZC` is lossless, decodable on the GPU, and takes 8-bit RGB. Masks support only `PNG`.
            `RAW` stores a deterministic lane's output tensor and needs `geometry`, which `prime_for` sets.
        quality: The JPEG quality.
        chunk_kb: For FBZC, the size of each independent zstd frame, in KiB. Smaller frames give a GPU
            decompressor (nvCOMP) more parallel work per image; larger frames compress slightly better.
        short_side: The largest short side, in pixels. `None` sets no limit.
        max_side: The largest long side, in pixels. `None` sets no limit.
        geometry: A deterministic image lane's resize, done here instead of at load time: `forebay.priming.Letterbox`,
            `ShortSide`, `Squash` or `Whole`. `forebay.priming.prime_for` sets it. Each image is stored at the size
            the lane would resize it to, with dimensions of the same parity as the output so that the lane's
            centring offsets are whole pixels, and the lane then copies pixels one to one.

    Raises:
        TypeError: `codec` is not a `forebay.Codec`, for example a string, or `geometry` is not one of the four
            geometries.
        ValueError: `codec` is `RAW` without `geometry`.
    """

    codec: Codec = Codec.PNG
    quality: int = 90
    chunk_kb: int = 8
    short_side: int | None = None
    max_side: int | None = None
    geometry: Geometry | None = None

    def __post_init__(self) -> None:
        from forebay.priming import GEOMETRIES

        object.__setattr__(self, "codec", Codec.of_any(self.codec, "forebay.writer.Image(codec=)",
                                                       (Codec.JPEG, Codec.PNG, Codec.FBZC, Codec.RAW)))
        if self.geometry is not None and not isinstance(self.geometry, GEOMETRIES):
            raise TypeError("forebay.writer.Image(geometry=): forebay.priming Letterbox, ShortSide, Squash or Whole "
                            f"(got {self.geometry!r})")
        if self.codec is Codec.RAW and not self.geometry:
            raise ValueError("forebay.writer.Image(forebay.Codec.RAW) stores a deterministic lane's output: needs "
                             "geometry (forebay.priming.prime_for sets it)")

    @property
    def lossless(self) -> bool:
        """Whether the codec is lossless (anything but JPEG)."""
        return self.codec is not Codec.JPEG

    def label(self) -> str:
        """Return a one-line description of the transcode (codec, quality, geometry, size limits)."""
        s = self.codec.value + (f" q{self.quality}" if self.codec is Codec.JPEG else "") + (
            f" as the lane resizes ({type(self.geometry).__name__})" if self.geometry else "") + (
            f" {self.chunk_kb} KiB frames" if self.codec is Codec.FBZC and self.chunk_kb != 8 else "")
        return s + (f" short side <= {self.short_side}" if self.short_side else "") + (
            f" long side <= {self.max_side}" if self.max_side else "")


@dataclass(frozen=True)
class Video:
    """An H.264 video column: encoded from frame arrays by `Writer`, or re-encoded by [`forebay.prime`][forebay.prime].

    A `Writer` value is a uint8 array `(frames, height, width, 3)` of RGB frames with even sides (read with
    `Pipeline.video`). It is encoded to an MP4 file at `fps` with `encoder`, and the row gets the media index, the
    frame size (see [`Writer`][forebay.writer.Writer]) and the planner's columns (`duration_s`, `fps`, `frames` and
    `video_codec`, on the first video column). `prime` takes the column's encoded videos and keeps their frame rate.

    The keyframe interval, or GOP, trades decode work for bytes. A clip that starts at a random time is decoded
    from the keyframe before its start, so a shorter GOP wastes fewer decoded frames, but its extra intra frames
    make the files larger. [`choose_gop`][forebay.gop.choose_gop] measures that trade for a pipeline's clips.

    ```python
    forebay.writer.Video(fps=30, gop=1.0)                                      # frames written with a Writer
    spec = forebay.writer.Video(gop=forebay.options.Gop.AUTO, pipeline=pipe)   # or gop=0.5 (seconds), short_side=320
    forebay.prime(src, out, transcode={"media": spec})           # re-encodes media, rebuilds its media index
    ```

    Args:
        fps: The frame rate of the arrays a `Writer` encodes. `prime` takes none.
        gop: The keyframe interval. A `Writer` takes seconds, `None` or `forebay.options.Gop.AUTO` (the default),
            which there is a keyframe every second: a `Writer` has no clips to measure. `prime` takes any of:

            - a number of seconds;
            - `forebay.options.Gop.AUTO`, one interval for the dataset, chosen by `choose_gop` for `pipeline`;
            - `forebay.options.Gop.PER_VIDEO`, one interval per video, chosen by `choose_per_video` within the same byte
              budget;
            - `{source row: seconds}`, an interval for each video;
            - `None`, the encoder's own keyframe placement.
        short_side: The encode's short side, at most this many pixels. A smaller video is not scaled up.
            `None` keeps the source size.
        crf: The constant rate factor; lower is better quality. With NVENC, its constant-quality level.
        preset: The libx264 speed and size preset, a `forebay.options.X264Preset`.
        encoder: `forebay.options.Encoder.X264` encodes on the CPU; `forebay.options.Encoder.NVENC` encodes in-process on an
            NVIDIA GPU.
        ffmpeg: The ffmpeg program that runs `forebay.options.Encoder.X264`. libx264 is GPL-licensed, so Forebay never
            links it and runs the encode in this program instead. NVENC needs no ffmpeg program: a `Writer` converts
            the RGB frames to YUV 4:2:0 and hands them to the GPU's encoder in-process.
        candidates: The intervals, in seconds, that `forebay.options.Gop.AUTO` and `PER_VIDEO` choose among.
        budget: The bytes the chosen interval may cost, as a multiple of the smallest candidate re-encode. With
            `PER_VIDEO`, a multiple of the longest interval's re-encode.
        sample: The number of videos re-encoded at every candidate interval to measure them.
        steps: The pipeline steps planned over each candidate to count decoded frames.
        min_starts_per_s: The fewest keyframes per second a candidate may give, measured on the encoded sample.
            This matters for pipelines with `align=forebay.Align.KEYFRAME`, whose clips start only on keyframes,
            so the interval also limits how many distinct starts there are. `None` means 1.0 for keyframe-aligned
            pipelines and no limit otherwise.
        pipeline: The pipeline whose clips the interval is chosen for. `None` uses the primed dataset's `order`
            pipeline.
        workers: The encode threads.

    Raises:
        TypeError: `encoder`, `preset` or `gop` has the wrong type, for example a string.
        ValueError: `fps` is not positive.
    """

    fps: float | None = None
    gop: "float | Gop | dict[int, float] | None" = Gop.AUTO
    short_side: int | None = None
    crf: int = 20
    preset: X264Preset = X264Preset.VERYFAST
    encoder: Encoder = Encoder.X264
    ffmpeg: str = "ffmpeg"
    candidates: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
    budget: float = 1.3
    sample: int = 24
    steps: int = 100
    min_starts_per_s: float | None = None
    pipeline: "Pipeline | None" = None
    workers: int = 4

    def __post_init__(self) -> None:
        object.__setattr__(self, "encoder", Encoder.of(self.encoder, "forebay.writer.Video(encoder=)"))
        X264Preset.of(self.preset, "forebay.writer.Video(preset=)")
        check_option(self.gop, (Gop, int, float, dict, type(None)), "forebay.writer.Video(gop=)")
        if self.fps is not None and not (self.fps > 0 and self.fps < float("inf")):
            raise ValueError(f"forebay.writer.Video(fps=): frames per second > 0 (got {self.fps!r})")


@dataclass(frozen=True)
class Audio:
    """An audio column: PCM arrays encoded to a file by `Writer` (read with `Pipeline.audio`).

    A value is an int16 or float32 array `(samples,)` or `(channels, samples)` at `rate` Hz. Floats are
    quantised to 16 bits (a value of 1.0 is full scale and clips). FLAC is lossless: an int16 array decodes to
    the same samples. The encode runs in the `ffmpeg` program, and the row gets a `duration` column (seconds,
    on the first audio column).

    ```python
    forebay.writer.Audio(16000)                        # lossless FLAC
    forebay.writer.Audio(44100, forebay.Codec.AAC)
    ```

    Args:
        rate: The arrays' sample rate in Hz.
        codec: `forebay.Codec.FLAC` (lossless) or `forebay.Codec.AAC` (192 kb/s).
        ffmpeg: The ffmpeg program that encodes.

    Raises:
        TypeError: `codec` is not a `forebay.Codec`.
        ValueError: `rate` is not positive, or `codec` is neither `FLAC` nor `AAC`.
    """

    rate: int
    codec: Codec = Codec.FLAC
    ffmpeg: str = "ffmpeg"

    def __post_init__(self) -> None:
        object.__setattr__(self, "codec", Codec.of_any(self.codec, "forebay.writer.Audio(codec=)",
                                                       (Codec.FLAC, Codec.AAC)))
        if int(self.rate) != self.rate or self.rate <= 0:
            raise ValueError(f"forebay.writer.Audio(rate=): samples per second, a positive integer (got {self.rate!r})")


@dataclass(frozen=True)
class Volume:
    """A 3D image volume for [`Pipeline.patches`][forebay.Pipeline.patches]: an array `([C,] D, H, W)`.

    A dataset of volumes holds two, `image` and `label` (the label map, `label=True`, integers 0 to 255), stored in
    chunks of `chunk` voxels per side (FBZC each, so a patch reads only the chunks it touches) with an index of every
    label's voxels for drawing patch centres. [`forebay.index.from_loader`][forebay.index.from_loader] writes them
    (`forebay.tools.ingest_volumes` from files).

    Args:
        label: This column is the label map.
        chunk: Voxels per chunk side.
        level: The zstd level.
    """

    label: bool = False
    chunk: int = 32
    level: int = 3


@dataclass(frozen=True)
class Tokens:
    """A document's token ids, an array `(n,)`, for [`Pipeline.tokens`][forebay.Pipeline.tokens].

    [`forebay.index.from_loader`][forebay.index.from_loader] writes a loader's documents as Megatron shards, in order,
    and indexes them (`forebay.index.tokens`).

    Args:
        dtype: The stored ids: `forebay.DType.UINT16` (ids below 65,536) or `INT32`.
    """

    dtype: DType = DType.UINT16

    def __post_init__(self) -> None:
        if self.dtype not in (DType.UINT16, DType.INT32):
            raise ValueError("writer.Tokens(dtype=): forebay.DType.UINT16 or INT32 (Megatron's)")


@dataclass(frozen=True)
class LossMask:
    """A document's loss mask, beside a [`Tokens`][forebay.writer.Tokens] column.

    One value per id: 0 where the id does not count in the loss (`Pipeline.tokens(loss_mask=True)` reads it)."""


ColumnType = Any
"""A NumPy dtype, `str`, `Category()`, `Text()`, `List(dtype)`, `Blob()`, `Tensor(dtype, shape)`, `Image()`,
`Video(fps)`, `Audio(rate)`, or (for `forebay.index.from_loader`) `Volume()`, `Tokens()` and `LossMask()`."""

#: Column types with layouts of their own (`forebay.index.from_loader` writes them, not `Writer`).
_LAYOUT_TYPES = (Volume, Tokens, LossMask)

#: The string column types: `str` is a category or text by how many of its values differ.
_STRING_TYPES = (Category, Text)

#: The column types stored in the media files.
_BLOB_TYPES = (Blob, Tensor, Image, Video, Audio)


def _array(name: str, v: Any) -> np.ndarray:
    """A value as a NumPy array (torch tensors are detached and moved to the host)."""
    if hasattr(v, "detach") and hasattr(v, "cpu"):
        v = v.detach().cpu().numpy()
    return np.asarray(v)


def _tensor_bytes(name: str, t: Tensor, v: Any) -> bytes:
    a = _array(name, v)
    dt = np.dtype(t.dtype.value if isinstance(t.dtype, DType) else t.dtype)
    if not np.can_cast(a.dtype, dt, casting="same_kind"):
        raise ValueError(f"writer: column {name!r} takes {dt} (Tensor), not {a.dtype}")
    if a.ndim != len(t.shape) or any(s is not None and s != d for s, d in zip(t.shape, a.shape)):
        raise ValueError(f"writer: column {name!r} takes arrays of shape {t.shape} (Tensor; None varies), not "
                         f"{a.shape}")
    a = np.ascontiguousarray(a, dt)
    if t.codec is Codec.FBZC:
        return encode_blob(a, BlobFilter.SHUFFLE if dt.itemsize > 1 else BlobFilter.NONE)
    return a.tobytes()


def _image_bytes(name: str, t: Image, v: Any) -> bytes:
    from forebay import _forebay

    a = _array(name, v)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 2, 3, 4) or a.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"writer: column {name!r} takes images (height, width[, channels <= 4]) of uint8 or uint16 "
                         f"(Image), not {a.dtype} {a.shape}: a CHW tensor needs .permute(1, 2, 0)")
    h, w, c = a.shape
    plain = t.short_side is None and t.max_side is None and t.geometry is None
    if t.codec is Codec.JPEG and (a.dtype != np.uint8 or c != 3):
        raise ValueError(f"writer: column {name!r} takes 8-bit RGB for JPEG (Image), not {a.dtype} {a.shape}")
    if t.codec is Codec.FBZC and (a.dtype != np.uint8 or c != 3):
        raise ValueError(f"writer: column {name!r} takes 8-bit RGB for FBZC (Image), not {a.dtype} {a.shape}")
    direct = t.codec in (Codec.PNG, Codec.JPEG) and plain
    png = bytes(_forebay.encode_image(np.ascontiguousarray(a).tobytes(), h, w, c, a.dtype.itemsize * 8,
                                      jpeg=direct and t.codec is Codec.JPEG, quality=int(t.quality)))
    if direct:
        return png
    # (FBZC, RAW and resizes go through the transcoder `forebay.prime` uses, from a lossless PNG)
    from forebay.priming import _image_job

    return _image_job(png, t, Role.IMAGE)[0]


# The keyframe interval, in seconds, of a `Writer`'s videos encoded with `Video(gop=Gop.AUTO)`.
_WRITER_GOP_S = 1.0


def _encoded_file(name: str, suffix: str, encode: Callable[[str], None]) -> bytes:
    """The bytes of the file that `encode(path)` writes, through a temporary directory.

    MP4 with `+faststart` moves its index to the front when the encode ends, so the encoders write a file; the
    writer indexes the bytes in memory (`_forebay.ingest_bytes`)."""
    with tempfile.TemporaryDirectory(prefix="forebay-encode-") as d:
        path = os.path.join(d, "media" + suffix)
        try:
            encode(path)
        except RuntimeError as e:
            raise ValueError(f"writer: column {name!r}: {e}") from None
        with open(path, "rb") as f:
            return f.read()


def _video_bytes(name: str, t: Video, v: Any) -> bytes:
    a = _array(name, v)
    if a.ndim != 4 or a.shape[3] != 3 or a.dtype != np.uint8 or a.shape[0] == 0:
        raise ValueError(f"writer: column {name!r} takes videos (frames, height, width, 3) of uint8 RGB (Video), "
                         f"not {a.dtype} {a.shape}")
    n, h, w, _ = a.shape
    if t.fps is None:
        raise ValueError(f"writer: column {name!r}: Video needs fps= to encode frames")
    if h % 2 or w % 2:
        raise ValueError(f"writer: column {name!r} takes frames with even sides (Video, yuv420p), not {h}x{w}")
    # (Gop.AUTO measures a pipeline's clips over encoded videos: frames being written have none, so one second)
    gop = _WRITER_GOP_S if t.gop is Gop.AUTO else t.gop
    if gop is not None and not isinstance(gop, (int, float)):
        raise ValueError(f"writer: column {name!r}: Video(gop=) is seconds, None or Gop.AUTO for frames, not {gop!r}")
    frames = np.ascontiguousarray(a).tobytes()
    return _encoded_file(name, ".mp4", lambda dst: _forebay.encode_frames(
        frames, w, h, float(t.fps or 0), dst, None if gop is None else float(gop), t.short_side, int(t.crf),
        t.encoder.value, t.preset.value, t.ffmpeg))


def _audio_bytes(name: str, t: Audio, v: Any) -> bytes:
    a = _array(name, v)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.dtype not in (np.int16, np.float32) or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"writer: column {name!r} takes audio (samples,) or (channels, samples) of int16 or "
                         f"float32 (Audio), not {a.dtype} {a.shape}")
    if a.dtype == np.float32:
        a = np.clip(np.rint(a * 32768.0), -32768, 32767).astype(np.int16)
    pcm = np.ascontiguousarray(a.T).astype("<i2", copy=False).tobytes()  # (interleaved)
    suffix = ".flac" if t.codec is Codec.FLAC else ".m4a"
    return _encoded_file(name, suffix, lambda dst: _forebay.encode_pcm(pcm, int(t.rate), a.shape[0], t.codec.value,
                                                                        dst, t.ffmpeg))


def _media_facts(data: bytes) -> tuple[bytes, dict[str, Any]]:
    """An encoded media value's index and summary, indexed in memory (`_forebay.ingest_bytes`)."""
    index, s = _forebay.ingest_bytes(data)
    return index, dict(s)


def _blob_value(name: str, t: Any, v: Any) -> bytes:
    """A blob column's value as bytes: a Tensor's raw bytes, an Image, Video or Audio encoded, a Blob as it is."""
    if v is None:
        return b""
    if isinstance(t, Tensor):
        return _tensor_bytes(name, t, v)
    if isinstance(t, Image):
        return _image_bytes(name, t, v)
    if isinstance(t, Video):
        return _video_bytes(name, t, v)
    if isinstance(t, Audio):
        return _audio_bytes(name, t, v)
    return bytes(v)


def _kind_of(name: str, t: Any) -> "Kind | None":
    """How a lane decodes a Tensor or Image column."""
    from forebay.kinds import Kind

    if isinstance(t, Tensor):
        dt = t.dtype if isinstance(t.dtype, DType) else DType(np.dtype(t.dtype).name)
        if None in t.shape[1:]:
            raise ValueError(f"writer: column {name!r}: Tensor shape {t.shape}: only the first axis may vary (None)")
        return Kind(t.codec, dtype=dt, shape=t.shape)
    if isinstance(t, Image):
        if t.codec is Codec.RAW:
            assert t.geometry is not None  # (checked in Image.__post_init__)
            return Kind(Codec.RAW, Role.IMAGE, DType.UINT8, (3, *t.geometry.out))
        return Kind(t.codec, Role.IMAGE)
    if isinstance(t, Video):
        return Kind(Codec.H264)
    if isinstance(t, Audio):
        return Kind(t.codec)
    return None


class Writer:
    """Write batches of rows to a dataset. Call `finish()` to publish its manifest, or use the writer as a context manager.

    Args:
        out: The dataset's directory or `s3://` prefix.
        schema: Column name to its type: `Blob()`, `List(dtype)`, a NumPy dtype, a string column, or an array
            column (`Tensor`, `Image`, `Video`, `Audio`). A number or bool column keeps its dtype. A missing value
            (None) is a null in an integer or bool column, so an int64 ID stays exact, and NaN in a float column.
            A string column is `Category()` (an attribute of the rows),
            `Text()` (free text), or `str`: a category when at most half its values differ, else text. A `Video` column gets a `<column>_index` blob, and the first one the `duration_s`, `fps`,
            `frames` and `video_codec` columns; the first `Audio` column gets `duration`. Each PNG, JPEG or FBZC
            `Image` column and each `Video` column records its images' or frames' sizes: in `width` and `height`
            when the schema has one such column, else in `<column>_width` and `<column>_height` for each. The
            lanes find a column's sizes by the same names. A size column the schema already has is not written.
        endpoint: The object-store endpoint for an `s3://` output.
        group_rows: Rows per record batch of the media files.
        file_mb: Target media file size in MiB. Forebay finishes the current row group before starting a new file.
        overwrite: Replace a dataset already at `out` (else that is an error).
        builder: Recorded in the manifest as the tool that wrote it.
        kinds: Blob column to its `forebay.kinds.Kind` (how lanes decode it), recorded in the manifest.

    Raises:
        FileExistsError: `out` holds a dataset and `overwrite` is false.
    """

    def __init__(self, out: str, schema: Mapping[str, ColumnType], endpoint: str | None = None,
                 group_rows: int = 64, file_mb: int = 1024, overwrite: bool = False,
                 builder: str = "forebay.writer", kinds: Mapping[str, Kind] | None = None) -> None:
        own = [c for c, t in schema.items() if isinstance(t, _LAYOUT_TYPES)]
        if own:
            raise ValueError(f"Writer: {own} are volume or token columns, written in layouts of their own: use "
                             "forebay.index.from_loader")
        out = location(out)
        self.out = out if "://" in out else os.path.abspath(out)
        self.endpoint, self.group_rows, self.file_bytes, self.builder = endpoint, group_rows, file_mb << 20, builder
        self._schema_blobs = [c for c, t in schema.items() if isinstance(t, _BLOB_TYPES)]
        derived = {c: k for c, t in schema.items() if (k := _kind_of(c, t)) is not None}
        self.kinds = {**derived, **dict(kinds or {})}
        self.schema = dict(schema)
        if not overwrite and _exists(self.out, endpoint):
            raise FileExistsError(f"{self.out} already holds a dataset (overwrite=True replaces it)")
        if "://" not in self.out:
            os.makedirs(os.path.join(self.out, "data"), exist_ok=True)
        self._pending: list[list[bytes]] = []  # per row: its blob values
        self._groups: list[list[tuple[list[bytes], bytes, bytes]]] = []  # (per column: the rows' values, offsets, valid)
        self._group_rows: list[int] = []
        self._size = 0
        self._objects: list[str] = []
        self._scalars: dict[str, list[Any]] = {c: [] for c, t in schema.items() if not isinstance(t, _BLOB_TYPES)}
        # A video column gets a media index (its `<column>_index` blob), the first one the planner's columns; an
        # audio column's first gets its duration: unless the schema has those columns itself.
        self._videos = [c for c in self._schema_blobs if (k := self.kinds.get(c)) is not None
                        and k.codec is Codec.H264 and f"{c}_index" not in schema]
        self._audios = [c for c in self._schema_blobs if (k := self.kinds.get(c)) is not None
                        and k.codec in (Codec.FLAC, Codec.AAC, Codec.WAV)]
        # Each image and video column's sizes (as forebay.index.files records them), so that its lane knows them
        # without reading the media: `width` / `height` for the one sized column, else `<column>_width` /
        # `<column>_height` for each (forebay_runtime::size_columns finds either).
        sized = [c for c in self._schema_blobs if c in self._videos or (
            (k := self.kinds.get(c)) is not None and k.role is Role.IMAGE
            and k.codec in (Codec.PNG, Codec.JPEG, Codec.FBZC))]
        names = {c: ("width", "height") if len(sized) == 1 else (f"{c}_width", f"{c}_height") for c in sized}
        self._sizes = {c: wh for c, wh in names.items() if not set(wh) & set(schema)}
        self._derived: dict[str, Any] = {}  # the columns the writer adds, with their types
        for w, h in self._sizes.values():
            self._derived.update({w: np.int32, h: np.int32})
        planner = dict(duration_s=np.float64, fps=np.float32, frames=np.int32, video_codec=str)
        self._planner = bool(self._videos) and not set(planner) & set(schema)
        if self._planner:
            self._derived.update(planner)
        self._timed = bool(self._audios) and "duration" not in schema
        if self._timed:
            self._derived["duration"] = np.float64
        self._scalars.update({c: [] for c in self._derived})
        # The columns whose values are indexed: a video's media index, sizes and planner columns, the audio duration
        self._indexed = set(self._videos) | ({self._audios[0]} if self._timed else set())
        self.blobs = self._schema_blobs + [f"{c}_index" for c in self._videos]
        self._loc: dict[str, list[list[int]]] = {c: [[], [], []] for c in self.blobs}
        self.rows = 0

    def write(self, batch: Mapping[str, Any]) -> None:
        """Append rows: column name to its values (every schema column, the same number of values each).

        Raises:
            ValueError: A column is missing, unknown, or has another number of values."""
        missing = set(self.schema) - set(batch)
        extra = set(batch) - set(self.schema)
        if missing or extra:
            raise ValueError(f"write: missing columns {sorted(missing)}, unknown {sorted(extra)}")
        n = {len(v) for v in batch.values()}
        if len(n) != 1:
            raise ValueError(f"write: columns of different lengths {sorted(n)}")
        k = n.pop()
        for c, t in self.schema.items():
            if not isinstance(t, _BLOB_TYPES):
                self._scalars[c].extend(_values(c, t, batch[c]))
        vals = {c: [_blob_value(c, self.schema[c], v) for v in batch[c]] for c in self._schema_blobs}
        facts = {c: [_media_facts(v) if v else (b"", {}) for v in vals[c]] for c in self._indexed}
        for c, (wn, hn) in self._sizes.items():  # (a video's from its index, an image's from its header)
            sizes = [(s.get("width", 0), s.get("height", 0)) for _, s in facts[c]] if c in facts else [
                _forebay.image_size(v) if v else (0, 0) for v in vals[c]]
            self._scalars[wn].extend(w for w, _ in sizes)
            self._scalars[hn].extend(h for _, h in sizes)
        cols = [vals[c] for c in self._schema_blobs] + [[ix for ix, _ in facts[c]] for c in self._videos]
        if self._planner:
            for _, s in facts[self._videos[0]]:
                for key, default in (("duration_s", 0.0), ("fps", 0.0), ("frames", 0), ("video_codec", "")):
                    self._scalars[key].append(s.get(key, default))
        if self._timed:
            for _, s in facts[self._audios[0]]:
                self._scalars["duration"].append(float(s.get("duration_s", 0.0)))
        for i in range(k):
            self._pending.append([col[i] for col in cols])
            if len(self._pending) == self.group_rows:
                self._group()
        self.rows += k

    def _group(self) -> None:
        if not self._pending:
            return
        group = []
        for ci in range(len(self.blobs)):
            vals = [r[ci] for r in self._pending]
            offs = np.zeros(len(vals) + 1, np.int64)
            np.cumsum([len(v) for v in vals], out=offs[1:])
            group.append((vals, offs.tobytes(), b""))
            self._size += int(offs[-1])
        self._groups.append(group)
        self._group_rows.append(len(self._pending))
        self._pending = []
        if self._size >= self.file_bytes:
            self._flush()

    def _flush(self) -> None:
        from forebay import _forebay

        if not self._groups:
            return
        if self.blobs:
            path = f"{self.out.rstrip('/')}/data/part-{len(self._objects):05d}.arrow"
            _, ranges = _forebay.media_write(self.blobs, self._groups, path, self.endpoint)  # (written in Rust)
            for ci, c in enumerate(self.blobs):
                offs = np.frombuffer(ranges[ci][0], np.uint64).astype(np.int64).tolist()
                lens = np.frombuffer(ranges[ci][1], np.uint64).astype(np.int64).tolist()
                self._loc[c][0].extend([len(self._objects)] * len(offs))
                self._loc[c][1].extend(offs)
                self._loc[c][2].extend(lens)
            self._objects.append(M.object_name(path))
        self._groups, self._group_rows, self._size = [], [], 0

    def finish(self) -> int:
        """Write the remaining media and the manifest.

        Returns:
            Rows written.

        Raises:
            ValueError: No rows were written."""
        if not self.rows:
            raise ValueError(f"{self.out}: no rows written")
        self._group()
        self._flush()
        blobs = {c: (v[0], v[1], v[2]) for c, v in self._loc.items()}
        types = {**self.schema, **self._derived}
        scalars = {c: (v if isinstance(types[c], (List, *_STRING_TYPES)) or types[c] is str else _numbers(v, types[c]))
                   for c, v in self._scalars.items()}
        M.write_manifest(self.out, blobs, scalars, self._objects, self.builder, None, self.endpoint,
                         self.kinds or None, group_rows=self.group_rows if self.blobs else None,
                         categories=[c for c, t in types.items() if isinstance(t, Category)],
                         texts=[c for c, t in types.items() if isinstance(t, Text)])
        return self.rows

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        if kind is None:
            self.finish()


def write(out: str, schema: Mapping[str, ColumnType], batches: Iterable[Mapping[str, Any]],
          endpoint: str | None = None, group_rows: int = 64, file_mb: int = 1024, overwrite: bool = False,
          builder: str = "forebay.writer", kinds: Mapping[str, Kind] | None = None) -> int:
    """Write a dataset from an iterable of batches (see `Writer`).

    Returns:
        Rows written."""
    w = Writer(out, schema, endpoint, group_rows, file_mb, overwrite, builder, kinds)
    for b in batches:
        w.write(b)
    return w.finish()


def _exists(out: str, endpoint: str | None) -> bool:
    try:
        M.read_meta(f"{out.rstrip('/')}/_forebay", endpoint)
    except (FileNotFoundError, ValueError):
        return False
    return True


def _numbers(vals: list[Any], t: ColumnType) -> Any:
    """A number column in its dtype; with missing values (None), masked there (integers and bools) or NaN (floats)."""
    dt = np.dtype(t)
    missing = [v is None for v in vals]
    if not any(missing):
        return np.asarray(vals, dt)
    if dt.kind == "f":
        return np.asarray([np.nan if v is None else v for v in vals], dt)
    return np.ma.MaskedArray(np.asarray([0 if v is None else v for v in vals], dt), mask=missing)


def _values(name: str, t: ColumnType, values: Any) -> list[Any]:
    """A batch of a non-blob column as manifest values."""
    if isinstance(t, List):
        return [np.asarray([] if v is None else v, t.dtype) for v in values]
    if t is str or isinstance(t, _STRING_TYPES):
        return [None if v is None else str(v) for v in values]
    vals: list[Any] = values.tolist() if isinstance(values, np.ndarray) else list(values)
    # (missing numbers stay None here: `finish` stores them as nulls, or NaN in a float column)
    return vals


__all__ = ["Audio", "Blob", "Category", "ColumnType", "Image", "List", "LossMask", "Tensor", "Text", "Tokens", "Video",
           "Volume", "Writer", "build_pack", "decode_blob", "encode_blob", "write"]


def build_pack(root: str, out: str, shuffle_seed: int | None = 0) -> int:
    """Pack an ImageFolder tree (one directory per class) into `out`: `images.pack` + `images.idx`.

    Args:
        root: The ImageFolder directory.
        out: Output directory.
        shuffle_seed: Seed of the random order the images are written in; `None`: not shuffled.

    Returns:
        The number of images packed."""
    return _forebay.build_pack(root, out, shuffle_seed)


def encode_blob(data: ArrayLike, filter: BlobFilter | None = None, chunk: int = 32 << 10, level: int = 3) -> bytes:
    """Encode an array as an FBZC blob: lossless, and chunked so that nvCOMP on the GPU, or the CPU, can decompress it.

    Args:
        data: The array.
        filter: The `forebay.BlobFilter`. `None` chooses from the data: `uint8 [H, W, 3]` images get `RGB8`, to be read
            with `.image(format=forebay.ImageFormat.FBZC)`; dtypes of more than one byte get `SHUFFLE` by element
            size, such as float32 optical flow stored as a clips extra with `codec=forebay.Codec.FBZC`; anything else
            gets `NONE`.
        chunk: The chunk size, in bytes.
        level: The zstd level. 3 encodes quickly; 19 is about 10% smaller for images and much slower to encode.

    Returns:
        The blob."""
    import numpy as np

    from forebay import _forebay

    a = np.ascontiguousarray(data)
    if filter is None:
        if a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3:
            filter = BlobFilter.RGB8
        elif a.dtype.itemsize > 1:
            filter = BlobFilter.SHUFFLE
        else:
            filter = BlobFilter.NONE
    filter = BlobFilter.of(filter, "encode_blob(filter=)")
    h, w = (a.shape[0], a.shape[1]) if filter is BlobFilter.RGB8 else (0, 0)
    return _forebay.encode_blob(a.tobytes(), filter.value, a.dtype.itemsize if filter is BlobFilter.SHUFFLE else 0,
                                w, h, chunk, level)


def decode_blob(blob: bytes) -> bytes:
    """Decode an FBZC blob on the CPU.

    Args:
        blob: A blob from [`encode_blob`][forebay.writer.encode_blob].

    Returns:
        The raw bytes; reshape with the dtype / shape you stored."""
    from forebay import _forebay

    return _forebay.decode_blob(blob)

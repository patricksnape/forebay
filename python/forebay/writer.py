"""Write a new dataset from values in memory, such as decoded frames, embeddings or generated data.

To use files that already exist, index them with `forebay.index` instead, which copies nothing.

```python
schema = {
    "image": forebay.writer.Blob(),  # encoded bytes, such as JPEG files
    "label": np.int64,
    "speaker": forebay.writer.Category(),
    "caption": forebay.writer.Text(),
    "boxes": forebay.writer.List(np.float32),
}
with forebay.writer.Writer("data/ds", schema) as writer:
    for batch in source:  # a dict with a list of values per column
        writer.write(batch)
ds = forebay.Dataset("data/ds")
```

Rows are stored in the order you write them. Columns of encoded or large data go into media files,
and the others into the manifest, where plans can filter and weight by them.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from forebay._checks import at_least, fields, not_negative, one_or_more, positive
from forebay import _forebay, _table
from forebay._output import Output
from forebay._paths import location, path_str
from forebay.options import BlobFilter, Codec, DType, Encoder, Gop, Role, X264Preset, check_option
from forebay import _manifest as M
from forebay._indexed import Indexed, version_before

if TYPE_CHECKING:
    from forebay import Pipeline
    from forebay.kinds import Kind
    from forebay.priming import Geometry


def _dtype(t: Any, where: str) -> None:
    """Raise TypeError unless `t` names a type of numbers."""
    try:
        d = np.dtype(t.value if isinstance(t, DType) else t)
    except TypeError:
        d = None
    if t is None or d is None or d.kind not in "biuf":
        raise TypeError(f"{where}: a forebay.DType or NumPy type of numbers, not {t!r}")


@dataclass(frozen=True)
class Blob:
    """A column of bytes, such as encoded images or videos that you already have."""


@dataclass(frozen=True)
class List:
    """A column with a list of numbers per row, of any length.

    Args:
        dtype: The type of the numbers.

    Raises:
        TypeError: `dtype` is not a type of numbers."""

    dtype: Any

    def __post_init__(self) -> None:
        _dtype(self.dtype, "forebay.writer.List(dtype=)")


@dataclass(frozen=True)
class Category:
    """A column of strings that name a group, such as a speaker or a split.

    You can filter, weight and group by it, and `Fields` delivers it as integer codes. With a plain
    `str` column, forebay decides for you: a category if at most half of the values differ, and text
    otherwise.

    Args:
        classes: The names in code order, for example another split's
            (`forebay.attributes(train).names["species"]`), so that the same name has the same code
            in both. A name outside them raises an error. `None` uses the sorted names of the rows.
    """

    classes: Sequence[str] | None = None


@dataclass(frozen=True)
class Text:
    """A column of free text, such as captions.

    Read it with [`forebay.Text`][forebay.Text]. It cannot be used in filters or weights; use
    [`Category`][forebay.writer.Category] for that."""


@dataclass(frozen=True)
class Tensor:
    """A column of arrays, such as embeddings. Read it with `Tensor`.

    ```python
    schema = {"latent": forebay.writer.Tensor(forebay.DType.FLOAT32, (4, 64, 64))}
    ```

    Args:
        dtype: The stored type. Arrays of another type are converted when no kind of number is lost,
            such as float64 to float32, and refused otherwise.
        shape: The shape of each array. Use `None` for a dimension that differs between rows, such
            as `(None, 16)` for any number of rows of 16, or `(16, None, None, None)` for latents
            whose frames and size vary. The column's [`Kind`][forebay.kinds.Kind] records the shape;
            when an axis past the first varies, each row's length on every varying axis is recorded
            too, in a column `forebay.keys.dim_of(column, axis)`, so a plan of samples of one shape
            per batch (a media plan's keys) can read them.
        codec: `Codec.RAW` stores the bytes as they are. `Codec.FBZC` compresses them without loss,
            which helps when the data is compressible or the storage is remote.

    Raises:
        TypeError: `codec` is not a `forebay.Codec`, or `dtype` is not a type of numbers.
        ValueError: `codec` is neither `RAW` nor `FBZC`, or a dimension of `shape` is below 1."""

    dtype: Any
    shape: tuple[int | None, ...] = ()
    _: KW_ONLY
    codec: Codec = Codec.RAW

    def __post_init__(self) -> None:
        """Check the arguments."""
        _dtype(self.dtype, "forebay.writer.Tensor(dtype=)")
        for n in self.shape:
            if n is not None:
                at_least(n, 1, "forebay.writer.Tensor(shape=)")
        object.__setattr__(
            self, "codec", Codec.of_any(self.codec, "Tensor(codec=)", (Codec.RAW, Codec.FBZC))
        )


@dataclass(frozen=True)
class Image:
    """A column of images, stored encoded.

    Use it as a column type of a [`Writer`][forebay.writer.Writer], to encode arrays, or as a
    `transcode` of [`forebay.prime`][forebay.prime], to re-encode images. Read the column with
    `Image`.

    ```python
    forebay.writer.Image()  # lossless PNG
    forebay.writer.Image(forebay.Codec.JPEG, short_side=320, quality=90)
    forebay.writer.Image(forebay.Codec.FBZC)  # lossless, decodable on the GPU
    ```

    A `Writer` takes uint8 or uint16 arrays of shape `(height, width)` or
    `(height, width, channels)`. Images larger than `short_side` or `max_side` are scaled down, by
    area averaging, or by nearest neighbour for masks. Images are never scaled up.

    Args:
        codec: `forebay.Codec.PNG` is lossless (a `Writer` takes 1 to 4 channels, 8 or 16 bits).
            `JPEG` is lossy (8-bit RGB). `FBZC` is lossless, decodable on the GPU, and takes 8-bit
            RGB. Masks support only `PNG`. `RAW` stores a deterministic engine's output tensor and
            needs `geometry`, which `prime_for` sets.
        quality: The JPEG quality. A transcoded JPEG keeps its source's chroma subsampling (other
            sources get 4:2:0).
        chunk_kb: For FBZC, the size of each independent zstd frame, in KiB. Smaller frames give a
            GPU decompressor (nvCOMP) more parallel work per image; larger frames compress slightly
            better.
        short_side: The largest short side, in pixels. `None` sets no limit.
        max_side: The largest long side, in pixels. `None` sets no limit.
        geometry: A deterministic image engine's resize, done here instead of at load time:
            `forebay.priming.Letterbox`, `ShortSide`, `Squash` or `Whole`.
            `forebay.priming.prime_for` sets it. Each image is stored at the size the engine would
            resize it to, with dimensions of the same parity as the output so that the engine's
            centring offsets are whole pixels, and the engine then copies pixels one to one.

    Raises:
        TypeError: `codec` is not a `forebay.Codec`, for example a string, or `geometry` is not one
            of the four geometries.
        ValueError: `codec` is `RAW` without `geometry`, or a number is out of its range.
    """

    codec: Codec = Codec.PNG
    _: KW_ONLY
    quality: int = 90
    chunk_kb: int = 8
    short_side: int | None = None
    max_side: int | None = None
    geometry: Geometry | None = None

    def __post_init__(self) -> None:
        from forebay.priming import GEOMETRIES

        at_least(self.quality, 1, "forebay.writer.Image(quality=)")
        if self.quality > 100:
            raise ValueError(f"forebay.writer.Image(quality=): from 1 to 100, not {self.quality}")
        fields(one_or_more, self, "chunk_kb short_side max_side", "forebay.writer.")
        object.__setattr__(
            self,
            "codec",
            Codec.of_any(
                self.codec,
                "forebay.writer.Image(codec=)",
                (Codec.JPEG, Codec.PNG, Codec.FBZC, Codec.RAW),
            ),
        )
        if self.geometry is not None and not isinstance(self.geometry, GEOMETRIES):
            raise TypeError(
                "forebay.writer.Image(geometry=): forebay.priming Letterbox, ShortSide, Squash or "
                f"Whole (got {self.geometry!r})"
            )
        if self.codec is Codec.RAW and not self.geometry:
            raise ValueError(
                "forebay.writer.Image(forebay.Codec.RAW) stores a deterministic engine's output: "
                "needs geometry (forebay.priming.prime_for sets it)"
            )

    @property
    def lossless(self) -> bool:
        """Whether the codec is lossless (anything but JPEG)."""
        return self.codec is not Codec.JPEG

    def label(self) -> str:
        """Describe the transcode in one line (codec, quality, geometry, size limits)."""
        s = (
            self.codec.value
            + (f" q{self.quality}" if self.codec is Codec.JPEG else "")
            + (f" as the engine resizes ({type(self.geometry).__name__})" if self.geometry else "")
            + (
                f" {self.chunk_kb} KiB frames"
                if self.codec is Codec.FBZC and self.chunk_kb != 8
                else ""
            )
        )
        return (
            s
            + (f" short side <= {self.short_side}" if self.short_side else "")
            + (f" long side <= {self.max_side}" if self.max_side else "")
        )


@dataclass(frozen=True)
class Video:
    """A column of videos, stored as H.264.

    Use it as a column type of a [`Writer`][forebay.writer.Writer], to encode frames, or as a
    `transcode` of [`forebay.prime`][forebay.prime], to re-encode videos at their own frame rate.
    Read the column with `Video`. A `Writer` takes uint8 RGB arrays of shape
    `(frames, height, width, 3)`, with an even height and width.

    The most important setting is `gop`, the time between keyframes. Decoding a clip starts at the
    keyframe before it, so frequent keyframes save decoding, and make the files larger.
    [`choose_gop`][forebay.gop.choose_gop] measures the best value for a pipeline.

    ```python
    forebay.writer.Video(fps=30, gop=1.0)  # frames written with a Writer
    # or gop=0.5 (seconds), short_side=320
    spec = forebay.writer.Video(gop=forebay.options.Gop.AUTO, pipeline=pipe)
    # re-encodes media, rebuilds its media index
    forebay.prime(source, dataset_dir, transcode={"media": spec})
    ```

    Args:
        fps: The frame rate of the arrays a `Writer` encodes. `prime` takes none.
        gop: The keyframe interval. A `Writer` takes seconds, `None` or `forebay.options.Gop.AUTO`
            (the default), which there is a keyframe every second: a `Writer` has no clips to
            measure. `prime` takes any of:

            - a number of seconds;
            - `forebay.options.Gop.AUTO`, one interval for the dataset, chosen by `choose_gop` for
              `pipeline`;
            - `forebay.options.Gop.PER_VIDEO`, one interval per video, chosen by `choose_per_video`
              within the same byte budget;
            - `{source row: seconds}`, an interval for each video;
            - `None`, the encoder's own keyframe placement.
        short_side: The encode's short side, at most this many pixels. A smaller video is not scaled
            up. `None` keeps the source size.
        crf: The constant rate factor; lower is better quality. With NVENC, its constant-quality
            level.
        preset: The libx264 speed and size preset, a `forebay.options.X264Preset`.
        encoder: `forebay.options.Encoder.X264` encodes on the CPU; `forebay.options.Encoder.NVENC`
            encodes in-process on an NVIDIA GPU.
        ffmpeg: The ffmpeg program that runs `forebay.options.Encoder.X264`. libx264 is
            GPL-licensed, so Forebay never links it and runs the encode in this program instead.
            NVENC needs no ffmpeg program: a `Writer` converts the RGB frames to YUV 4:2:0 and hands
            them to the GPU's encoder in-process.
        candidates: The intervals, in seconds, that `forebay.options.Gop.AUTO` and `PER_VIDEO`
            choose among.
        budget: The bytes the chosen interval may cost, as a multiple of the smallest candidate
            re-encode. With `PER_VIDEO`, a multiple of the longest interval's re-encode.
        sample: The number of videos re-encoded at every candidate interval to measure them.
        steps: The pipeline steps planned over each candidate to count decoded frames.
        min_starts_per_s: The fewest keyframes per second a candidate may give, measured on the
            encoded sample. This matters for pipelines with `align=forebay.Align.KEYFRAME`, whose
            clips start only on keyframes, so the interval also limits how many distinct starts
            there are. `None` means 1.0 for keyframe-aligned pipelines and no limit otherwise.
        pipeline: The pipeline whose clips the interval is chosen for. `None` uses the primed
            dataset's `order` pipeline.
        workers: The encode threads.

    Raises:
        TypeError: `encoder`, `preset` or `gop` has the wrong type, for example a string.
        ValueError: `fps`, `gop` or another number is out of its range.
    """

    fps: float | None = None
    _: KW_ONLY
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
        fields(one_or_more, self, "short_side sample steps workers", "forebay.writer.")
        fields(positive, self, "fps budget", "forebay.writer.")
        fields(not_negative, self, "min_starts_per_s", "forebay.writer.")
        at_least(self.crf, 0, "forebay.writer.Video(crf=)")
        if self.crf > 51:
            raise ValueError(f"forebay.writer.Video(crf=): from 0 to 51, not {self.crf}")
        for s in self.candidates:
            positive(s, "forebay.writer.Video(candidates=)")
        object.__setattr__(
            self, "encoder", Encoder.of(self.encoder, "forebay.writer.Video(encoder=)")
        )
        X264Preset.of(self.preset, "forebay.writer.Video(preset=)")
        check_option(self.gop, (Gop, int, float, dict, type(None)), "forebay.writer.Video(gop=)")
        if isinstance(self.gop, (int, float)):
            positive(self.gop, "forebay.writer.Video(gop=)")


@dataclass(frozen=True)
class Audio:
    """An audio column: PCM arrays encoded to a file by `Writer` (read with `Audio`).

    A value is an int16 or float32 array `(samples,)` or `(channels, samples)` at `rate` Hz. Floats
    are quantised to 16 bits (a value of 1.0 is full scale and clips). FLAC is lossless: an int16
    array decodes to the same samples. The encode runs in the `ffmpeg` program, and the row gets a
    `duration` column (seconds, on the first audio column).

    ```python
    forebay.writer.Audio(16000)                        # lossless FLAC
    forebay.writer.Audio(44100, codec=forebay.Codec.AAC)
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
    _: KW_ONLY
    codec: Codec = Codec.FLAC
    ffmpeg: str = "ffmpeg"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "codec",
            Codec.of_any(self.codec, "forebay.writer.Audio(codec=)", (Codec.FLAC, Codec.AAC)),
        )
        if int(self.rate) != self.rate or self.rate <= 0:
            raise ValueError(
                "forebay.writer.Audio(rate=): samples per second, a positive integer "
                f"(got {self.rate!r})"
            )


@dataclass(frozen=True)
class Volume:
    """A column of 3D volumes, for [`Patches`][forebay.Patches].

    Each value is an array `(D, H, W)` or `(C, D, H, W)`. A dataset needs two such columns, `image`
    and `label`:

    ```python
    schema = {
        "image": forebay.writer.Volume(),
        "label": forebay.writer.Volume(label=True),
    }
    ```

    Volumes are stored in chunks, so that a patch reads only the chunks it touches. Write them with
    [`forebay.ingest.from_loader`][forebay.ingest.from_loader], or from files with
    `forebay.ingest.volumes`.

    Args:
        label: Whether this column is the label map, with whole numbers from 0 to 255.
        chunk: The side of a chunk, in voxels.
        level: The zstd compression level.

    Raises:
        ValueError: `chunk` or `level` is below 1."""

    label: bool = False
    _: KW_ONLY
    chunk: int = 32
    level: int = 3

    def __post_init__(self) -> None:
        fields(one_or_more, self, "chunk level", "forebay.writer.")


@dataclass(frozen=True)
class Tokens:
    """A column with the token ids of each document, for [`Tokens`][forebay.Tokens].

    Write it with [`forebay.ingest.from_loader`][forebay.ingest.from_loader], which stores the
    documents in Megatron's
        format.

    Args:
        dtype: The stored type: `DType.UINT16`, for ids below 65,536, or `INT32`."""

    dtype: DType = DType.UINT16

    def __post_init__(self) -> None:
        if self.dtype not in (DType.UINT16, DType.INT32):
            raise ValueError("writer.Tokens(dtype=): forebay.DType.UINT16 or INT32 (Megatron's)")


@dataclass(frozen=True)
class LossMask:
    """A column that says which tokens count in the loss.

    It sits next to a [`Tokens`][forebay.writer.Tokens] column. Each document has one value per
    token: 0 where it does not count. Read it with `Tokens(loss_mask=True)`."""


ColumnType = Any
"""A NumPy dtype, `str`, `Category()`, `Text()`, `List(dtype)`, `Blob()`, `Tensor(dtype, shape)`,
`Image()`, `Video(fps)`, `Audio(rate)`, or (for `forebay.ingest.from_loader`) `Volume()`, `Tokens()`
and `LossMask()`."""

#: Column types with layouts of their own (`forebay.ingest.from_loader` writes them, not `Writer`).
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
    if (
        a.ndim != len(t.shape)
        or any(s is not None and s != d for s, d in zip(t.shape, a.shape))
        or (0 in a.shape and None in t.shape[1:])
    ):
        raise ValueError(
            f"writer: column {name!r} takes arrays of shape {t.shape} (Tensor; None varies), not "
            f"{a.shape}"
        )
    a = np.ascontiguousarray(a, dt)
    if t.codec is Codec.FBZC:
        return encode_blob(a, filter=BlobFilter.SHUFFLE if dt.itemsize > 1 else BlobFilter.NONE)
    return a.tobytes()


def _image_bytes(name: str, t: Image, v: Any) -> bytes:
    from forebay import _forebay

    a = _array(name, v)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 2, 3, 4) or a.dtype not in (np.uint8, np.uint16):
        raise ValueError(
            f"writer: column {name!r} takes images (height, width[, channels <= 4]) of uint8 or "
            f"uint16 (Image), not {a.dtype} {a.shape}: a CHW tensor needs .permute(1, 2, 0)"
        )
    h, w, c = a.shape
    plain = t.short_side is None and t.max_side is None and t.geometry is None
    if t.codec is Codec.JPEG and (a.dtype != np.uint8 or c != 3):
        raise ValueError(
            f"writer: column {name!r} takes 8-bit RGB for JPEG (Image), not {a.dtype} {a.shape}"
        )
    if t.codec is Codec.FBZC and (a.dtype != np.uint8 or c != 3):
        raise ValueError(
            f"writer: column {name!r} takes 8-bit RGB for FBZC (Image), not {a.dtype} {a.shape}"
        )
    direct = t.codec in (Codec.PNG, Codec.JPEG) and plain
    png = bytes(
        _forebay.encode_image(
            np.ascontiguousarray(a).tobytes(),
            h,
            w,
            c,
            a.dtype.itemsize * 8,
            jpeg=direct and t.codec is Codec.JPEG,
            quality=int(t.quality),
        )
    )
    if direct:
        return png
    # (FBZC, RAW and resizes go through the transcoder `forebay.prime` uses, from a lossless PNG)
    from forebay.priming import _image_job

    return _image_job(png, t, Role.IMAGE)[0]


# The keyframe interval, in seconds, of a `Writer`'s videos encoded with `Video(gop=Gop.AUTO)`.
_WRITER_GOP_S = 1.0


def _encoded_file(name: str, suffix: str, encode: Callable[[str], None]) -> bytes:
    """The bytes of the file that `encode(path)` writes, through a temporary directory.

    MP4 with `+faststart` moves its index to the front when the encode ends, so the encoders write a
    file; the writer indexes the bytes in memory (`_forebay.ingest_bytes`)."""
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
        raise ValueError(
            f"writer: column {name!r} takes videos (frames, height, width, 3) of uint8 RGB "
            f"(Video), not {a.dtype} {a.shape}"
        )
    n, h, w, _ = a.shape
    if t.fps is None:
        raise ValueError(f"writer: column {name!r}: Video needs fps= to encode frames")
    if h % 2 or w % 2:
        raise ValueError(
            f"writer: column {name!r} takes frames with even sides (Video, yuv420p), not {h}x{w}"
        )
    # Gop.AUTO measures clips of encoded videos; frames being written have none, so one second.
    gop = _WRITER_GOP_S if t.gop is Gop.AUTO else t.gop
    if gop is not None and not isinstance(gop, (int, float)):
        raise ValueError(
            f"writer: column {name!r}: Video(gop=) is seconds, None or Gop.AUTO for frames, "
            f"not {gop!r}"
        )
    frames = np.ascontiguousarray(a).tobytes()
    return _encoded_file(
        name,
        ".mp4",
        lambda dst: _forebay.encode_frames(
            frames,
            w,
            h,
            float(t.fps or 0),
            dst,
            None if gop is None else float(gop),
            t.short_side,
            int(t.crf),
            t.encoder.value,
            t.preset.value,
            t.ffmpeg,
        ),
    )


def _audio_bytes(name: str, t: Audio, v: Any) -> bytes:
    a = _array(name, v)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.dtype not in (np.int16, np.float32) or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(
            f"writer: column {name!r} takes audio (samples,) or (channels, samples) of int16 or "
            f"float32 (Audio), not {a.dtype} {a.shape}"
        )
    if a.dtype == np.float32:
        a = np.clip(np.rint(a * 32768.0), -32768, 32767).astype(np.int16)
    # Interleaved PCM.
    pcm = np.ascontiguousarray(a.T).astype("<i2", copy=False).tobytes()
    suffix = ".flac" if t.codec is Codec.FLAC else ".m4a"
    return _encoded_file(
        name,
        suffix,
        lambda dst: _forebay.encode_pcm(pcm, int(t.rate), a.shape[0], t.codec.value, dst, t.ffmpeg),
    )


def _media_facts(data: bytes) -> tuple[bytes, dict[str, Any]]:
    """An encoded media value's index and summary, indexed in memory (`_forebay.ingest_bytes`)."""
    index, s = _forebay.ingest_bytes(data)
    return index, dict(s)


def _blob_value(name: str, t: Any, v: Any) -> bytes:
    """A blob column's value as bytes.

    A Tensor's raw bytes, an Image, Video or Audio encoded, a Blob as it is."""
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
    """How an engine decodes a Tensor or Image column."""
    from forebay.kinds import Kind

    if isinstance(t, Tensor):
        dt = t.dtype if isinstance(t.dtype, DType) else DType(np.dtype(t.dtype).name)
        return Kind(t.codec, dtype=dt, shape=t.shape)
    if isinstance(t, Image):
        if t.codec is Codec.RAW:
            # Checked in Image.__post_init__.
            assert t.geometry is not None
            return Kind(Codec.RAW, DType.UINT8, (3, *t.geometry.out))
        return Kind(t.codec)
    if isinstance(t, Video):
        return Kind(Codec.H264)
    if isinstance(t, Audio):
        return Kind(t.codec)
    return None


class Writer:
    """Write a new dataset, a batch of rows at a time.

    ```python
    schema = {
        "image": forebay.writer.Image(forebay.Codec.JPEG),
        "label": np.int64,
        "camera": forebay.writer.Category(),
    }
    with forebay.writer.Writer("data/ds", schema) as writer:
        for images, labels, cameras in source:
            writer.write({"image": images, "label": labels, "camera": cameras})
    ```

    The dataset can be opened once the `with` block ends, or after `finish()`. forebay also stores
    what its engines need: the `width` and `height` of images and videos (`<column>_width` and
    `<column>_height` if there are several such columns), the duration and frame rate of the first
    video column, and the duration of the first audio column.

    Args:
        dataset_dir: The dataset's directory, or an `s3://` prefix.
        schema: The type of each column: a NumPy type, `str`, or a type from this module such as
            [`Image`][forebay.writer.Image], [`Tensor`][forebay.writer.Tensor] or
            [`Category`][forebay.writer.Category]. Missing values, given as `None`, are allowed in
            number and bool columns.
        endpoint: The URL of an S3-compatible service.
        group_rows: How many rows to store together. Rows of one group can be read in one request.
        file_mb: The target size of each media file, in MiB.
        overwrite: Replace a dataset that already exists at `dataset_dir`. Otherwise that is an
            error.
        builder: A name for the tool that wrote the dataset, kept in the manifest.
        kinds: How to decode each `Blob` column, as `{column: forebay.kinds.Kind}`.

    Raises:
        FileExistsError: `dataset_dir` already holds a dataset, and `overwrite` is false."""

    def __init__(
        self,
        dataset_dir: str | os.PathLike[str],
        schema: Mapping[str, ColumnType],
        *,
        endpoint: str | None = None,
        group_rows: int = 64,
        file_mb: int = 1024,
        overwrite: bool = False,
        builder: str = "forebay.writer",
        kinds: Mapping[str, Kind] | None = None,
    ) -> None:
        dataset_dir = path_str(dataset_dir)
        at_least(group_rows, 1, "forebay.writer.Writer(group_rows=)")
        at_least(file_mb, 0, "forebay.writer.Writer(file_mb=)")
        own = [c for c, t in schema.items() if isinstance(t, _LAYOUT_TYPES)]
        if own:
            raise ValueError(
                f"Writer: {own} are volume or token columns, written in layouts of their own: use "
                "forebay.ingest.from_loader"
            )
        out = location(dataset_dir)
        self.dataset_dir = out if "://" in out else os.path.abspath(out)
        self.endpoint, self.group_rows, self.file_bytes, self.builder = (
            endpoint,
            group_rows,
            file_mb << 20,
            builder,
        )
        self._schema_blobs = [c for c, t in schema.items() if isinstance(t, _BLOB_TYPES)]
        derived = {c: k for c, t in schema.items() if (k := _kind_of(c, t)) is not None}
        self.kinds = {**derived, **dict(kinds or {})}
        self.schema = dict(schema)
        #: Tables to add to the manifest, by name.
        self._extra: dict[str, bytes] = {}
        self._output = Output("forebay.writer", self.dataset_dir, overwrite, endpoint)
        # Per row: its blob values.
        self._pending: list[list[bytes]] = []
        # Per column: the rows' values, offsets, valid.
        self._groups: list[list[tuple[list[bytes], bytes, bytes]]] = []
        self._group_rows: list[int] = []
        self._size = 0
        self._objects: list[str] = []
        self._scalars: dict[str, list[Any]] = {
            c: [] for c, t in schema.items() if not isinstance(t, _BLOB_TYPES)
        }
        # Video columns get a media index (`<column>_index`), the first also the planner's columns;
        # the first audio column gets `duration`. Columns already in the schema are not added.
        self._videos = [
            c
            for c in self._schema_blobs
            if (k := self.kinds.get(c)) is not None
            and k.codec is Codec.H264
            and f"{c}_index" not in schema
        ]
        self._audios = [
            c
            for c in self._schema_blobs
            if (k := self.kinds.get(c)) is not None
            and k.codec in (Codec.FLAC, Codec.AAC, Codec.WAV)
        ]
        # Image and video sizes, as forebay.index.files records them, so lanes need not read media:
        # `width`/`height` for one sized column, else `<column>_width`/`<column>_height`.
        sized = [
            c
            for c in self._schema_blobs
            if c in self._videos
            or (
                (k := self.kinds.get(c)) is not None
                and k.codec in (Codec.PNG, Codec.JPEG, Codec.FBZC)
                and (isinstance(schema[c], Image) or k.dtype is None)
            )
        ]
        names = {
            c: ("width", "height") if len(sized) == 1 else (f"{c}_width", f"{c}_height")
            for c in sized
        }
        self._sizes = {c: wh for c, wh in names.items() if not set(wh) & set(schema)}
        # The columns the writer adds, with their types.
        self._derived: dict[str, Any] = {}
        # Tensors that vary past their first axis: each row's length per varying axis
        from forebay.keys import dim_of

        self._dims = {
            c: [(a, dim_of(c, a)) for a, n in enumerate(t.shape) if n is None]
            for c, t in schema.items()
            if isinstance(t, Tensor) and None in t.shape[1:]
        }
        for c, dims in self._dims.items():
            taken = [k for _, k in dims if k in schema]
            if taken:
                raise ValueError(
                    f"Writer: {taken[0]!r} is the column of {c!r}'s lengths: "
                    "name the column otherwise"
                )
            self._derived.update({k: np.int64 for _, k in dims})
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
        # Indexed columns: a video's media index, sizes and planner columns; the audio duration.
        self._indexed = set(self._videos) | ({self._audios[0]} if self._timed else set())
        self.blobs = self._schema_blobs + [f"{c}_index" for c in self._videos]
        self._loc: dict[str, list[list[int]]] = {c: [[], [], []] for c in self.blobs}
        self.rows = 0

    def write(self, batch: Mapping[str, Any]) -> None:
        """Add rows.

        Args:
            batch: The values of every column, all of the same length.

        Raises:
            ValueError: A column is missing, is not in the schema, or has another length."""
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
        for c, dims in self._dims.items():
            shapes = [(_array(c, v).shape if v is not None else None) for v in batch[c]]
            for a, key in dims:
                self._scalars[key].extend(0 if s is None else int(s[a]) for s in shapes)
        vals = {
            c: [_blob_value(c, self.schema[c], v) for v in batch[c]] for c in self._schema_blobs
        }
        facts = {c: [_media_facts(v) if v else (b"", {}) for v in vals[c]] for c in self._indexed}
        # A video's from its index, an image's from its header.
        for c, (
            wn,
            hn,
        ) in self._sizes.items():
            sizes = (
                [(s.get("width", 0), s.get("height", 0)) for _, s in facts[c]]
                if c in facts
                else [_forebay.image_size(v) if v else (0, 0) for v in vals[c]]
            )
            self._scalars[wn].extend(w for w, _ in sizes)
            self._scalars[hn].extend(h for _, h in sizes)
        cols = [vals[c] for c in self._schema_blobs] + [
            [ix for ix, _ in facts[c]] for c in self._videos
        ]
        if self._planner:
            for _, s in facts[self._videos[0]]:
                for key, default in (
                    ("duration_s", 0.0),
                    ("fps", 0.0),
                    ("frames", 0),
                    ("video_codec", ""),
                ):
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
            path = self._output.path("part", f"-{len(self._objects):05d}.arrow")
            _, ranges = _forebay.media_write(self.blobs, self._groups, path, self.endpoint)
            for ci, c in enumerate(self.blobs):
                offs = np.frombuffer(ranges[ci][0], np.uint64).astype(np.int64).tolist()
                lens = np.frombuffer(ranges[ci][1], np.uint64).astype(np.int64).tolist()
                self._loc[c][0].extend([len(self._objects)] * len(offs))
                self._loc[c][1].extend(offs)
                self._loc[c][2].extend(lens)
            self._objects.append(M.object_name(path))
        self._groups, self._group_rows, self._size = [], [], 0

    def finish(self) -> Indexed:
        """Write what remains, and the manifest. The dataset can be opened afterwards.

        Returns:
            An `Indexed`: the dataset as `.dataset`, ready for [`Plan`][forebay.Plan], its `.rows`
            and `.columns`, and the manifest version written as `.manifest_path`.

        Raises:
            ValueError: No rows were written."""
        if not self.rows:
            raise ValueError(f"{self.dataset_dir}: no rows written")
        self._group()
        self._flush()
        blobs = {c: (v[0], v[1], v[2]) for c, v in self._loc.items()}
        types = {**self.schema, **self._derived}
        scalars = {
            c: (
                v
                if isinstance(types[c], (List, *_STRING_TYPES)) or types[c] is str
                else _numbers(v, types[c])
            )
            for c, v in self._scalars.items()
        }
        self._output.before_publish()
        path = M.write_manifest(
            self.dataset_dir,
            blobs,
            scalars,
            self._objects,
            self.builder,
            None,
            self.endpoint,
            self.kinds or None,
            group_rows=self.group_rows if self.blobs else None,
            categories={c: t.classes for c, t in types.items() if isinstance(t, Category)},
            texts=[c for c, t in types.items() if isinstance(t, Text)],
            extra=self._extra,
        )
        replaced = version_before(path, self.endpoint)
        self._output.published(path)
        from forebay import Dataset

        return Indexed(
            Dataset(self.dataset_dir, endpoint=self.endpoint),
            path,
            self.rows,
            (*blobs, *scalars),
            replaced,
        )

    def _write_all(self, batches: Iterable[Mapping[str, Any]]) -> Indexed:
        """Write every batch and finish. The files written so far are deleted on an error."""
        with self._output:
            for b in batches:
                self.write(b)
            return self.finish()

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        if kind is not None:
            self._output.discard()
            return
        try:
            self.finish()
        except BaseException:
            self._output.discard()
            raise


def write(
    dataset_dir: str | os.PathLike[str],
    schema: Mapping[str, ColumnType],
    batches: Iterable[Mapping[str, Any]],
    *,
    endpoint: str | None = None,
    group_rows: int = 64,
    file_mb: int = 1024,
    overwrite: bool = False,
    builder: str = "forebay.writer",
    kinds: Mapping[str, Kind] | None = None,
) -> Indexed:
    """Write a new dataset from an iterable of batches.

    This is a short form of [`Writer`][forebay.writer.Writer], which describes the arguments:

    ```python
    batches = ({"latent": x, "label": y} for x, y in source)
    schema = {
        "latent": forebay.writer.Tensor(forebay.DType.FLOAT32, (4, 64, 64)),
        "label": np.int64,
    }
    written = forebay.writer.write("data/latents", schema, batches)
    plan = forebay.Plan(written.dataset, global_batch_size=256)
    ```

    Returns:
        An `Indexed`, as the functions of `forebay.index` return: the dataset as `.dataset`, its
        `.rows` and `.columns`, and the manifest version written as `.manifest_path`."""
    if isinstance(batches, Mapping):
        raise TypeError("write(batches=): an iterable of batches; for one batch, pass [batch]")
    w = Writer(
        dataset_dir,
        schema,
        endpoint=endpoint,
        group_rows=group_rows,
        file_mb=file_mb,
        overwrite=overwrite,
        builder=builder,
        kinds=kinds,
    )
    return w._write_all(batches)


def _numbers(vals: list[Any], t: ColumnType) -> Any:
    """A number column in its dtype.

    Missing values (None) are masked (integers and bools) or NaN (floats)."""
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


__all__ = [
    "Audio",
    "Blob",
    "Category",
    "ColumnType",
    "Image",
    "List",
    "LossMask",
    "Tensor",
    "Text",
    "Tokens",
    "Video",
    "Volume",
    "Writer",
    "build_pack",
    "decode_blob",
    "encode_blob",
    "write",
]


def build_pack(
    pack_dir: str | os.PathLike[str],
    images_dir: str | os.PathLike[str],
    *,
    shuffle_seed: int | None = 0,
) -> int:
    """Copy a folder of images, with one subfolder per class, into a single file with an index.

    Open the result with [`forebay.Pack`][forebay.Pack].

    Args:
        pack_dir: The directory to write `images.pack` and `images.idx` to.
        images_dir: The folder of images.
        shuffle_seed: The seed of the random order in which images are stored. `None` keeps them
            sorted by class.

    Returns:
        The number of images."""
    pack_dir = path_str(pack_dir)
    images_dir = path_str(images_dir)
    return _forebay.build_pack(images_dir, pack_dir, shuffle_seed)


def encode_blob(
    data: ArrayLike, *, filter: BlobFilter | None = None, chunk: int = 32 << 10, level: int = 3
) -> bytes:
    """Compress an array in forebay's lossless format, FBZC, which a GPU can decompress.

    Args:
        data: The array.
        filter: How to rearrange bytes so that they compress better. `None` chooses:
            `BlobFilter.RGB8` for uint8 images `(H, W, 3)`, `SHUFFLE` for types of more than one
            byte, and `NONE` otherwise.
        chunk: The size of each separately compressed chunk, in bytes.
        level: The zstd level. 3 is fast. 19 makes images about 10% smaller, and is much slower.

    Returns:
        The compressed bytes."""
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
    return _forebay.encode_blob(
        a.tobytes(),
        filter.value,
        a.dtype.itemsize if filter is BlobFilter.SHUFFLE else 0,
        w,
        h,
        chunk,
        level,
    )


def decode_blob(blob: bytes) -> bytes:
    """Decompress the result of [`encode_blob`][forebay.writer.encode_blob], on the CPU.

    Args:
        blob: The compressed bytes.

    Returns:
        The array's bytes. Use `np.frombuffer` with the original type and shape to get the array
        back."""
    from forebay import _forebay

    return _forebay.decode_blob(blob)

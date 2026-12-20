"""What a pipeline reads: its sources, given to `forebay.Pipeline(plan, *sources)`.

```python
pipe = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
pipe = forebay.Pipeline(plan, forebay.Image("img1"), forebay.Image("img2"),
                        forebay.Tensor("flow", role=forebay.Role.VECTOR_FIELD, belongs_to="img1"))
```

A source says what a column is (an image, a video, audio, tokens, an array) and how to decode the piece of each row
the plan names. Which samples exist and which piece of which row each one is belongs to the plan
(`Plan(units=)`); how the bytes decode is the column's format, recorded in the dataset when it was indexed or
written. When the pipeline is put together, each source checks that it can read the plan's unit, and every source
reads at the same address.

| Source | Reads | Units |
|---|---|---|
| [`Image`][forebay.Image] | images | `Rows`, `Clips` (frames stored as rows) |
| [`Video`][forebay.Video] | clips of videos, with their audio | `Clips` |
| [`Audio`][forebay.Audio] | audio | `Rows`, `Spans` |
| [`Tokens`][forebay.Tokens] | a token stream | `TokenWindows` |
| [`Tensor`][forebay.Tensor] | arrays: raw, compressed, `.npy`, volumes | `Rows`, `Clips`, `Spans`, `Boxes` |
| [`Fields`][forebay.Fields] | the dataset's scalar and list columns | any |
| [`Bytes`][forebay.Bytes] | a column's stored bytes | `Rows`, `Spans`, `Boxes` |
| [`Python`][forebay.Python] | your own per-sample function | `Rows` |
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

from forebay.options import (Blobs, Decompress, Documents, DType, FIM, ImageFormat, Jpeg, Jpeg2000, OnError, ResizeOn,
                             Role, Tiff, VideoDecode, check_option, dtype_of)
from forebay.units import RowOffsets

if TYPE_CHECKING:
    from forebay import Pixels
    from forebay._decode import Decoder
    from forebay.python_stage import Worker


def _role(role: Role, belongs_to: str | None, what: str, column: str) -> None:
    """Check a source's role and the image it belongs to.

    Raises:
        TypeError: `role` is not a `forebay.Role`.
        ValueError: A following role names no image, or an image names one."""
    from forebay._declare import FOLLOWING

    check_option(role, (Role,), f"{what}(role=)")
    if role in FOLLOWING and not belongs_to:
        raise ValueError(f"forebay.{what}({column!r}, role={role}): a following role names the image it belongs to: "
                         f"give belongs_to=")
    if role is Role.IMAGE and belongs_to is not None:
        raise ValueError(f"forebay.{what}({column!r}, role=forebay.Role.IMAGE): an image belongs to nothing")
    if belongs_to == column:
        raise ValueError(f"forebay.{what}({column!r}): a column cannot belong to itself")


@dataclass(frozen=True)
class Tiles:
    """Resize each of a row's images and split it into square tiles, for `Image(select=)`.

    This is how vision-language processors (Idefics3, SmolVLM) cut images: the tiles in row-major order, then the
    whole image resized to one tile. The column holds the containers `forebay.index.tokenize(column=
    forebay.index.Chat(images=))` writes. Tiling does not change the number of samples.

    Args:
        side: The tile's side, in pixels.

    Raises:
        ValueError: `side` is below 1."""

    side: int = 512

    def __post_init__(self) -> None:
        if int(self.side) < 1:
            raise ValueError(f"Tiles({self.side}): a positive side")


@dataclass(frozen=True)
class Image:
    """Read a column of images: `batch[column]`, uint8 RGB `(B, 3, H, W)`.

    ```python
    pipe = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label")).transform(
        forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()
    )
    ```

    The column's format (JPEG, PNG, WebP, AVIF, TIFF, JPEG 2000, FBZC) is detected per image. Images keep their
    stored size unless a [`transform`][forebay.Pipeline.transform] chain starts with a sizing transform such as
    `forebay.Resize` or `forebay.RandomResizedCrop`, which runs inside the decoder. Read a second image column, such
    as a mask, with another `Image`. Under `Plan(units=forebay.Clips(...))` the rows are frames, and each sample is a
    clip `(B, T, 3, H, W)`. The [Images guide](../guides/images.md) covers decoders, buckets, pairs and 16-bit
    images.

    Args:
        column: The image column, which is also its key in the batch.
        role: `Role.IMAGE`, or `Role.MASK` for label maps that follow another image (resized by nearest neighbour).
        belongs_to: With `Role.MASK`: the image it follows.
        format: `ImageFormat.AUTO` detects each image's format; `FBZC` reads images forebay stored losslessly.
        decompress: Where FBZC images are decompressed. `AUTO` uses the GPU when nvCOMP is installed.
        jpeg: The JPEG decoder. `Jpeg.CPU` uses the decode threads, `GPU` nvJPEG, and `HARDWARE` sends a share of
            each batch to the GPU's JPEG engine. JPEGs nvJPEG cannot decode go to the CPU.
        jpeg_share: With `Jpeg.HARDWARE`, the fraction of images sent to the JPEG engine.
        resize_on: Where images are resized. `ResizeOn.AUTO` uses the output device.
        dct_scaling: Let the CPU JPEG decoder shrink large images while decoding, which is faster.
        pixels: Other channels or data types than 8-bit RGB ([`Pixels`][forebay.Pixels]).
        jpeg2000: The JPEG 2000 decoder. `Jpeg2000.GPU` uses nvJPEG2000 and needs a CUDA output.
        tiff: The TIFF decoder. `Tiff.GPU` uses nvTIFF and needs a CUDA output.
        select: Cut each row's images into tiles ([`Tiles`][forebay.Tiles]): a vision-language model's images,
            delivered ragged over tiles.

    Raises:
        TypeError: An option has the wrong type.
        ValueError: `jpeg_share` is outside `[0, 1]`, or the role and `belongs_to` disagree."""

    column: str = "image"
    role: Role = Role.IMAGE
    belongs_to: str | None = None
    format: ImageFormat = ImageFormat.AUTO
    decompress: Decompress = Decompress.AUTO
    jpeg: Jpeg = Jpeg.CPU
    jpeg_share: float = 0.25
    resize_on: ResizeOn = ResizeOn.AUTO
    dct_scaling: bool = True
    pixels: Pixels | None = None
    jpeg2000: Jpeg2000 = Jpeg2000.CPU
    tiff: Tiff = Tiff.CPU
    select: Tiles | None = None

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "format", ImageFormat.of(self.format, "Image(format=)"))
        s(self, "decompress", Decompress.of(self.decompress, "Image(decompress=)"))
        s(self, "jpeg", Jpeg.of(self.jpeg, "Image(jpeg=)"))
        s(self, "resize_on", ResizeOn.of(self.resize_on, "Image(resize_on=)"))
        s(self, "jpeg2000", Jpeg2000.of(self.jpeg2000, "Image(jpeg2000=)"))
        s(self, "tiff", Tiff.of(self.tiff, "Image(tiff=)"))
        if not 0.0 <= self.jpeg_share <= 1.0:
            raise ValueError(f"forebay.Image(jpeg_share={self.jpeg_share}): a fraction in [0, 1]")
        gpu = [w for on, w in ((self.jpeg is not Jpeg.CPU, f"jpeg={self.jpeg!r}"),
                               (self.jpeg2000 is Jpeg2000.GPU, "jpeg2000=forebay.Jpeg2000.GPU"),
                               (self.tiff is Tiff.GPU, "tiff=forebay.Tiff.GPU")) if on]
        if gpu and self.resize_on is ResizeOn.CPU:
            raise ValueError(f"forebay.Image({gpu[0]}) needs resize_on=forebay.ResizeOn.GPU")
        _role(self.role, self.belongs_to, "Image", self.column)
        if self.role not in (Role.IMAGE, Role.MASK):
            raise ValueError(f"forebay.Image({self.column!r}, role={self.role}): an image column is an image or a mask")
        check_option(self.select, (Tiles, type(None)), "Image(select=)")


@dataclass(frozen=True)
class ClipAudio:
    """The audio of each clip, for `Video(audio=)`: `batch["audio"]`, float32 `(B, channels, samples)`.

    Args:
        rate: The sample rate to resample to.
        mono: Mix down to one channel.
        seconds: The length of audio per clip. `None`: the clip's span.

    Raises:
        ValueError: A value is not positive."""

    rate: int = 16000
    mono: bool = True
    seconds: float | None = None

    def __post_init__(self) -> None:
        if int(self.rate) < 1 or (self.seconds is not None and not self.seconds > 0):
            raise ValueError(f"ClipAudio(rate={self.rate}, seconds={self.seconds}): positive values")


@dataclass(frozen=True)
class Video:
    """Read the clips the plan names from a column of videos: `batch["video"]`, uint8 RGB `(B, T, 3, H, W)`.

    ```python
    plan = forebay.Plan(ds, global_batch_size=8, seed=0, units=forebay.Clips(frames=16, fps=8))
    pipe = forebay.Pipeline(plan, forebay.Video(audio=forebay.ClipAudio(rate=16000))).transform(
        forebay.Resize((224, 224))
    )
    ```

    Each clip's frames, start included, are the plan's (`Plan(units=forebay.Clips(...))`); the source decodes that
    span, seeking to the nearest keyframe. Frames keep their stored size unless a transform chain starts with
    `forebay.Resize`. Read a second camera with another `Video` of its column: every camera reads the same clips, and
    its frames arrive as `batch[forebay.keys.camera_key(column, "video")]`. The [Video guide](../guides/video.md)
    shows each way to sample frames.

    Args:
        column: The video column.
        decode: The decoder: `VideoDecode.AUTO` uses NVDEC and CPU workers together for a CUDA output and the CPU
            otherwise.
        audio: Also read each clip's audio ([`ClipAudio`][forebay.ClipAudio]).
        manifest: A manifest file of the videos' media indexes, when they are not stored with the dataset.

    Raises:
        TypeError: An option has the wrong type."""

    column: str = "media"
    decode: VideoDecode = VideoDecode.AUTO
    audio: ClipAudio | None = None
    manifest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "decode", VideoDecode.of(self.decode, "Video(decode=)"))
        check_option(self.audio, (ClipAudio, type(None)), "Video(audio=)")


@dataclass(frozen=True)
class Audio:
    """Read a column of audio: `batch["audio"]`, float32, and `batch["length"]`, each sample's length in samples.

    The audio is `(B, samples)`, or `(B, 2, samples)` in stereo.

    ```python
    plan = forebay.Plan(ds, global_batch_size=32, seed=0, units=forebay.Spans(seconds=4.0))
    pipe = forebay.Pipeline(plan, forebay.Audio(rate=16000))
    ```

    Under `Rows` each sample is a whole row (up to `Spans(max_seconds=)` of the default); under `Spans` the plan's
    span. The [Audio guide](../guides/audio.md) covers buckets and budgets.

    Args:
        column: The audio column.
        rate: The sample rate to resample to.
        mono: Mix down to one channel.

    Raises:
        ValueError: The rate is not positive."""

    column: str = "audio"
    rate: int = 16000
    mono: bool = True

    def __post_init__(self) -> None:
        if int(self.rate) < 1:
            raise ValueError(f"forebay.Audio(rate={self.rate}): a positive rate")


@dataclass(frozen=True)
class Tokens:
    """Read the windows of a token stream the plan names: `batch["tokens"]`, `(B, n + 1)` ids.

    ```python
    plan = forebay.Plan(ds, global_batch_size=8, seed=0, units=forebay.TokenWindows(1024))
    pipe = forebay.Pipeline(plan, forebay.Tokens(documents=forebay.Documents(position_ids=True)))
    ```

    Which documents go into each window, and where it is cut, is the plan (`TokenWindows`); what to deliver with the
    tokens is this source. The [Language models guide](../guides/language-models.md) has each layout.

    Args:
        dtype: `DType.INT64` or `DType.INT32`.
        documents: Deliver where documents start and end ([`Documents`][forebay.Documents]).
        fim: Rewrite documents for fill-in-the-middle training ([`FIM`][forebay.FIM]).
        loss_mask: Deliver `batch["loss_mask"]`: 0 on padding and, for chat datasets, on the prompt.

    Raises:
        ValueError: The dtype is not an integer id type, or options that exclude each other are combined."""

    dtype: DType = DType.INT64
    documents: Documents | None = None
    fim: FIM | None = None
    loss_mask: bool = False

    def __post_init__(self) -> None:
        dtype = dtype_of(self.dtype, "Tokens(dtype=)")
        if dtype not in (DType.INT64, DType.INT32):
            raise ValueError("forebay.Tokens(dtype=): forebay.DType.INT64 or forebay.DType.INT32")
        object.__setattr__(self, "dtype", dtype)
        d, f = self.documents, self.fim
        if d is not None and f is not None and None not in (d.eos, f.eos) and d.eos != f.eos:
            raise ValueError("forebay.Tokens: Documents(eos=) and FIM(eos=) differ")
        if self.loss_mask and f is not None:
            raise ValueError("forebay.Tokens: loss_mask and fim together: the rewrite moves the ids the mask covers")


@dataclass(frozen=True)
class Tensor:
    """Read a column of arrays: `batch[column]`.

    ```python
    forebay.Pipeline(plan, forebay.Tensor("emb"), forebay.Fields("label"))
    forebay.Pipeline(plan, forebay.Tensor("image", intensity=(-57, 164, 0, 1)),
                     forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"))   # under Plan(units=Boxes)
    ```

    The dtype and shape come from the column's [`Kind`][forebay.kinds.Kind], recorded when the dataset was indexed
    or written (raw tensors, FBZC-compressed ones, `.npy` files, a volume's chunked arrays). A column whose rows
    differ in length (`Kind` shape `(None, ...)`) arrives as values plus offsets: `batch[column]` holds every
    sample's rows end to end and `batch[forebay.keys.offsets_of(column)]` where each starts; `pad=n` delivers
    `(B, n, ...)` padded with zeros instead, with `batch[forebay.keys.length_of(column)]`. Under `Boxes` every tensor
    of a volume is cut by the plan's box; under `Clips` a tensor with a `rate` is cut to the clip's span.

    Args:
        column: The column, which is also its key in the batch.
        dtype: The element type. `None` takes the column's `Kind`; given, it must match it (or the column records
            none).
        shape: One item's shape. `None` takes the column's `Kind`. Under a media plan, `None` marks each axis that
            varies with the sample's key, sized by `sizes`.
        pad: Deliver a column of rows of different lengths padded to `pad` rows.
        decompress: Where FBZC-compressed items are decompressed.
        rate: Under `Clips`: the column's rows per second of the video; each clip reads the rows of its span.
        seconds: With `rate`, the span each clip reads, in seconds (`None`: the clip's).
        intensity: Under `Boxes`: map values linearly from `(a_min, a_max)` to `(b_min, b_max)`, with an optional
            fifth `clip` flag (MONAI's `ScaleIntensityRange`).
        pad_value: Under `Boxes`: the value outside the volume.
        sizes: Under a media plan: per `None` axis of `shape`, the column holding each row's length on that axis.
        decoder: A decoder of this build for a column whose format has no `Kind` codec, such as PLY point clouds
            ([`Decoder`][forebay.Decoder]).
        role: How the column follows its image's geometry: `Role.MASK`, `DEPTH`, `VECTOR_FIELD`, `POINTS`,
            `BOXES`, ..., or `Role.IMAGE` for an array that is an image (a CT volume).
        belongs_to: With a following role: the image it belongs to. With `Role.NONE`: a follower this column is a
            companion of (one element per element of it, such as the classes of the boxes).

    Raises:
        TypeError: An option has the wrong type.
        ValueError: The role and `belongs_to` disagree, or a size is below 1."""

    column: str
    dtype: DType | None = None
    shape: tuple[int | None, ...] | None = None
    pad: int | None = None
    decompress: Decompress = Decompress.AUTO
    rate: float | None = None
    seconds: float | None = None
    intensity: tuple[float, ...] | None = None
    pad_value: float = 0.0
    sizes: tuple[str, ...] = ()
    decoder: Decoder | None = None
    role: Role = Role.NONE
    belongs_to: str | None = None

    def __post_init__(self) -> None:
        s = object.__setattr__
        if self.dtype is not None:
            s(self, "dtype", dtype_of(self.dtype, "Tensor(dtype=)"))
        if self.shape is not None:
            s(self, "shape", tuple(None if d is None else int(d) for d in self.shape))
        s(self, "decompress", Decompress.of(self.decompress, "Tensor(decompress=)"))
        s(self, "sizes", tuple(self.sizes))
        if self.intensity is not None:
            s(self, "intensity", tuple(float(x) for x in self.intensity))
            if len(self.intensity) not in (4, 5):
                raise ValueError("Tensor(intensity=): (a_min, a_max, b_min, b_max[, clip])")
        if self.pad is not None and int(self.pad) < 1:
            raise ValueError(f"forebay.Tensor({self.column!r}, pad={self.pad}): at least 1 row")
        if self.rate is not None and not self.rate > 0:
            raise ValueError(f"forebay.Tensor({self.column!r}, rate={self.rate}): rows per second, positive")
        if self.seconds is not None and self.rate is None:
            raise ValueError(f"forebay.Tensor({self.column!r}, seconds=): a span of a rate= column")
        from forebay._decode import Decoder

        check_option(self.decoder, (Decoder, type(None)), "Tensor(decoder=)")
        _role(self.role, self.belongs_to, "Tensor", self.column)


@dataclass(frozen=True, init=False)
class Fields:
    """Deliver columns of the dataset, or of its annotations: one value per sample each.

    ```python
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label", "quality"))
    forebay.Pipeline(plan, forebay.Fields("price", "label"))                # tabular data: fields alone
    ```

    | column | in the batch | missing values |
    |---|---|---|
    | integer, bool | the stored type | 0, and True in `batch[forebay.keys.is_null_of(name)]` |
    | floating point | the stored type | NaN |
    | string | int64 codes, numbering the sorted values | -1 |
    | list of numbers | all samples' lists, end to end, and `batch[forebay.keys.offsets_of(name)]` | an empty list |

    int8, uint32 and uint64 columns are widened to int16, int64 and int64, and numbers from annotations are float64.
    To turn a code back into its string, use `forebay.attributes(ds).names[name][code]`.

    Args:
        *names: The columns.
        rows: Read each column at the sample's neighbour rows ([`RowOffsets`][forebay.RowOffsets]): `(B,
            len(deltas), ...)`, with the padding mask `batch[forebay.keys.is_pad_of(name)]`.

    Raises:
        ValueError: No column is named, or `rows=` names several."""

    names: tuple[str, ...]
    rows: RowOffsets | None

    def __init__(self, *names: str, rows: RowOffsets | None = None) -> None:
        if not names:
            raise ValueError("forebay.Fields: name at least one column")
        check_option(rows, (RowOffsets, type(None)), "Fields(rows=)")
        object.__setattr__(self, "names", tuple(names))
        object.__setattr__(self, "rows", rows)


@dataclass(frozen=True, init=False)
class Bytes:
    """Deliver the stored bytes of columns, one `bytes` object per sample, for a `.map` to parse.

    ```python
    forebay.Pipeline(plan, forebay.Bytes("note")).map(parse)
    ```

    Args:
        *columns: The blob columns.

    Raises:
        ValueError: No column is named."""

    columns: tuple[str, ...]

    def __init__(self, *columns: str) -> None:
        if not columns:
            raise ValueError("forebay.Bytes: name at least one blob column")
        object.__setattr__(self, "columns", tuple(columns))


@dataclass(frozen=True)
class Python:
    """Run your own per-sample function: an escape hatch for data no source decodes.

    ```python
    def load(sample: forebay.python_stage.Sample) -> dict:
        return {"x": parse(sample.blob("note"))}

    forebay.Pipeline(plan, forebay.Python(load, columns=["note"]))
    ```

    The function runs on threads under the GIL, once per sample. Its results are collated into batches.

    Args:
        fn: Called with each [`Sample`][forebay.python_stage.Sample]; returns a dict of arrays or numbers.
        columns: The blob columns to read for it. `None` reads none.
        collate: Combine a batch's results yourself, instead of stacking each key.
        device: The device the collated arrays go to.
        on_error: What happens when the function raises.
        blobs: How a sample's blobs are passed: views into the read buffers, or copies.
        worker_init: Called once per thread with a [`Worker`][forebay.python_stage.Worker], to set up state.

    Raises:
        TypeError: An option has the wrong type."""

    fn: Callable[..., Any]
    columns: Sequence[str] | None = None
    collate: Callable[[list[Any]], Any] | None = None
    device: Any = None
    on_error: OnError = OnError.RAISE
    blobs: Blobs = Blobs.VIEW
    worker_init: Callable[[Worker], Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "on_error", OnError.of(self.on_error, "Python(on_error=)"))
        object.__setattr__(self, "blobs", Blobs.of(self.blobs, "Python(blobs=)"))
        if self.columns is not None:
            object.__setattr__(self, "columns", tuple(self.columns))


#: A source of `forebay.Pipeline(plan, *sources)`.
Source: TypeAlias = "Image | Video | Audio | Tokens | Tensor | Fields | Bytes | Python"

#: Every source type, for checks.
SOURCES = (Image, Video, Audio, Tokens, Tensor, Fields, Bytes, Python)


def declared(sources: Sequence[Any]) -> list[Any]:
    """The `forebay._declare.Source` of each image, follower and companion among `sources`."""
    from forebay import _declare

    out = []
    for s in sources:
        if isinstance(s, (Image, Tensor)) and (s.role is not Role.NONE or s.belongs_to is not None):
            out.append(_declare.Source(s.column, s.role, s.belongs_to))
        elif isinstance(s, Video):
            out.append(_declare.Source(s.column, Role.IMAGE))
    return out


def roles(sources: Sequence[Any]) -> Mapping[str, Role]:
    """Each declared follower column's role (the images left out): the targets of the pipeline's transforms."""
    return {s.column: s.role for s in sources if isinstance(s, (Image, Tensor)) and s.role not in (Role.IMAGE, Role.NONE)}


__all__ = ["Image", "Video", "ClipAudio", "Audio", "Tokens", "Tensor", "Fields", "Bytes", "Python", "Tiles"]

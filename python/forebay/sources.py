"""What a pipeline reads: its sources, given to `forebay.Pipeline(plan, *sources)`.

```python
pipe = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
pipe = forebay.Pipeline(
    plan,
    forebay.Image("img1"),
    forebay.Image("img2"),
    forebay.Tensor("flow", role=forebay.Role.VECTOR_FIELD, belongs_to="img1"),
)
```

A source says what a column is (an image, a video, audio, tokens, an array) and how to decode the
piece of each row the plan names. Which samples exist and which piece of which row each one is
belongs to the plan (`Plan(units=)`); how the bytes decode is the column's format, recorded in the
dataset when it was indexed or written. When the pipeline is put together, each source checks that
it can read the plan's unit, and every source reads at the same address.

| Source | Reads | Units |
|---|---|---|
| [`Image`][forebay.Image] | images | `Rows`, `Clips` (frames stored as rows) |
| [`Video`][forebay.Video] | clips of videos, with their audio | `Clips` |
| [`Audio`][forebay.Audio] | audio | `Rows`, `Spans` |
| [`Tokens`][forebay.Tokens] | a token stream | `TokenWindows` |
| [`Text`][forebay.Text] | strings, tokens | `Rows`, video `Clips`, `Spans`, `Boxes`, `Grid` |
| [`Tensor`][forebay.Tensor] | raw/FBZC/`.npy` arrays, volumes | `Rows`, `Clips`, `Spans`, `Boxes` |
| [`Fields`][forebay.Fields] | the dataset's scalar and list columns | any |
| [`Bytes`][forebay.Bytes] | a column's stored bytes | `Rows`, `Spans`, `Boxes` |
| [`Python`][forebay.Python] | your own per-sample function | `Rows` |
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, fields
from typing import TYPE_CHECKING, Any, TypeAlias

from forebay.options import (
    Blobs,
    Decompress,
    Documents,
    DType,
    FIM,
    ImageFormat,
    Jpeg,
    Jpeg2000,
    OnError,
    ResizeOn,
    Role,
    Tiff,
    VideoDecode,
    check_option,
    dtype_of,
)
from forebay.units import RowAt, RowOffsets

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
    who = f"forebay.{what}({column!r}, " if column else f"forebay.{what}("
    if role in FOLLOWING and not belongs_to:
        raise ValueError(
            f"{who}role={role}): a following role names the image it belongs to: give belongs_to="
        )
    if role is Role.IMAGE and belongs_to is not None:
        raise ValueError(f"{who}role=forebay.Role.IMAGE): an image belongs to nothing")
    if column and belongs_to == column:
        raise ValueError(f"forebay.{what}({column!r}): a column cannot belong to itself")


def _name(name: str | None, what: str) -> None:
    """Check a source's `name=`.

    Raises:
        TypeError: `name` is not a string.
        ValueError: `name` is empty."""
    if name is not None and not isinstance(name, str):
        raise TypeError(
            f"forebay.{what}(name=): a string, the batch key (got {type(name).__name__})"
        )
    if name == "":
        raise ValueError(f"forebay.{what}(name=''): a batch key is not empty")


@dataclass(frozen=True)
class Tiles:
    """Resize each of a row's images and split it into square tiles, for `Image(select=)`.

    This is how vision-language processors (Idefics3, SmolVLM) cut images: the tiles in row-major
    order, then the whole image resized to one tile. The column holds the containers
    `forebay.ingest.tokenize(column=forebay.ingest.Chat(images=))` writes. Tiling does not change
    the number of samples.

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

    The column's format (JPEG, PNG, WebP, AVIF, TIFF, JPEG 2000, FBZC) is detected per image. Images
    keep their stored size unless a [`transform`][forebay.Pipeline.transform] chain starts with a
    sizing transform such as `forebay.Resize` or `forebay.RandomResizedCrop`, which runs inside the
    decoder. Read a second image column, such as a mask, with another `Image`. Several `Image`s may
    read one column, each with a `name` of its own: the image is read and decoded once. Under
    `Plan(units=forebay.Clips(...))` the rows are frames, and each sample is a clip
    `(B, T, 3, H, W)`. The [Images guide](../guides/images.md) covers decoders, buckets, pairs and
    16-bit images.

    Args:
        column: The image column.
        name: Its key in the batch. `None`: the column's name.
        role: `Role.IMAGE`, or `Role.MASK` for a mask of classes that follows another image. A mask
            is resized by nearest neighbour and delivered as `(B, 1, H, W)` in the type its files
            store: a palette PNG gives its indices, and a 16-bit PNG its 16-bit values.
        belongs_to: With `Role.MASK`: the image it follows, by its name.
        format: `ImageFormat.AUTO` detects each image's format; `FBZC` reads images forebay stored
            losslessly.
        decompress: Where FBZC images are decompressed. `AUTO` uses the GPU when nvCOMP is
            installed.
        jpeg: The JPEG decoder. `Jpeg.CPU` uses the decode threads, `GPU` nvJPEG, and `HARDWARE`
            sends a share of each batch to the GPU's JPEG engine. JPEGs nvJPEG cannot decode go to
            the CPU.
        jpeg_share: With `Jpeg.HARDWARE`, the fraction of images sent to the JPEG engine.
        resize_on: Where images are resized. `ResizeOn.AUTO` uses the output device.
        dct_scaling: Let the CPU JPEG decoder shrink large images while decoding, which is faster.
        pixels: Other channels or data types than 8-bit RGB ([`Pixels`][forebay.Pixels]). A mask
            whose classes are stored as colours needs `pixels=forebay.Pixels()`.
        jpeg2000: The JPEG 2000 decoder. `Jpeg2000.GPU` uses nvJPEG2000 and needs a CUDA output.
        tiff: The TIFF decoder. `Tiff.GPU` uses nvTIFF and needs a CUDA output.
        select: Cut each row's images into tiles ([`Tiles`][forebay.Tiles]): a vision-language
            model's images, delivered ragged over tiles.
        random_group: A label for the random choices of this image's transforms. Images with the
            same label get the same choices, and images with different labels get independent ones.
            `None`: the choices every unlabelled image of the sample shares. A mask uses the label
            of its image. See
            [Several crops of one image](../guides/images.md#several-crops-of-one-image).

    Raises:
        TypeError: An option has the wrong type.
        ValueError: `jpeg_share` is outside `[0, 1]`, `random_group` is empty, or the role and
            `belongs_to` disagree."""

    column: str = "image"
    _: KW_ONLY
    name: str | None = None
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
    random_group: str | None = None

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
        gpu = [
            w
            for on, w in (
                (self.jpeg is not Jpeg.CPU, f"jpeg={self.jpeg!r}"),
                (self.jpeg2000 is Jpeg2000.GPU, "jpeg2000=forebay.Jpeg2000.GPU"),
                (self.tiff is Tiff.GPU, "tiff=forebay.Tiff.GPU"),
            )
            if on
        ]
        if gpu and self.resize_on is ResizeOn.CPU:
            raise ValueError(f"forebay.Image({gpu[0]}) needs resize_on=forebay.ResizeOn.GPU")
        _name(self.name, "Image")
        _role(self.role, self.belongs_to, "Image", self.key)
        if self.role not in (Role.IMAGE, Role.MASK):
            raise ValueError(
                f"forebay.Image({self.column!r}, role={self.role}): "
                "an image column is an image or a mask"
            )
        check_option(self.select, (Tiles, type(None)), "Image(select=)")
        if self.random_group is not None and not isinstance(self.random_group, str):
            raise TypeError(
                "forebay.Image(random_group=): a string, the group's label (got "
                f"{type(self.random_group).__name__})"
            )
        if self.random_group == "":
            raise ValueError("forebay.Image(random_group=''): a label is not empty")
        if self.random_group is not None and self.select is not None:
            raise ValueError("forebay.Image(random_group=): tiles (select=) make no random choices")

    @property
    def key(self) -> str:
        """Its key in the batch: `name`, else the column."""
        return self.name or self.column


@dataclass(frozen=True)
class ClipAudio:
    """The audio of each clip, for `Video(audio=)`.

    It arrives as `batch["audio"]`, float32 `(B, channels, samples)`.

    Args:
        rate: The sample rate to resample to.
        mono: Mix down to one channel.
        seconds: The length of audio per clip. `None`: the clip's span.

    Raises:
        ValueError: A value is not positive."""

    rate: int = 16000
    _: KW_ONLY
    mono: bool = True
    seconds: float | None = None

    def __post_init__(self) -> None:
        if int(self.rate) < 1 or (self.seconds is not None and not self.seconds > 0):
            raise ValueError(
                f"ClipAudio(rate={self.rate}, seconds={self.seconds}): positive values"
            )


@dataclass(frozen=True)
class Video:
    """Read the clips the plan names from a column of videos.

    They arrive as `batch["video"]`, uint8 RGB `(B, T, 3, H, W)`.

    ```python
    plan = forebay.Plan(ds, global_batch_size=8, seed=0, units=forebay.Clips(frames=16, fps=8))
    pipe = forebay.Pipeline(plan, forebay.Video(audio=forebay.ClipAudio(rate=16000))).transform(
        forebay.Resize((224, 224))
    )
    ```

    Each clip's frames, start included, are the plan's (`Plan(units=forebay.Clips(...))`); the
    source decodes that span, seeking to the nearest keyframe. Frames keep their stored size unless
    a transform chain starts with `forebay.Resize`. Read a second camera with another `Video` of its
    column, each camera with a `name` of its own: every camera reads the same clips, its clip
    arriving as `batch[name]` and its own frames, crops and audio as
    `batch[forebay.keys.camera_key(name, key)]`. The [Video guide](../guides/video.md) shows each
    way to sample frames.

    Args:
        column: The video column.
        name: The clip's key in the batch. `None`: `"video"`.
        decode: The decoder: `VideoDecode.AUTO` uses NVDEC and CPU workers together for a CUDA
            output and the CPU otherwise.
        audio: Also read each clip's audio ([`ClipAudio`][forebay.ClipAudio]).
        manifest_path: A manifest file of the videos' media indexes, when they are not stored with
            the dataset.

    Raises:
        TypeError: An option has the wrong type."""

    column: str = "media"
    _: KW_ONLY
    name: str | None = None
    decode: VideoDecode = VideoDecode.AUTO
    audio: ClipAudio | None = None
    manifest_path: str | os.PathLike[str] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "decode", VideoDecode.of(self.decode, "Video(decode=)"))
        check_option(self.audio, (ClipAudio, type(None)), "Video(audio=)")
        _name(self.name, "Video")

    @property
    def key(self) -> str:
        """Its key in the batch: `name`, else `"video"`."""
        return self.name or "video"


@dataclass(frozen=True)
class Audio:
    """Read a column of audio: `batch["audio"]`, float32.

    The audio is `(B, samples)`, or `(B, 2, samples)` in stereo; `batch["length"]` holds each
    sample's length in samples. `batch["start"]` is where it starts in its row in seconds, as for
    video, and `batch["start_sample"]` the same position in samples.

    ```python
    plan = forebay.Plan(ds, global_batch_size=32, seed=0, units=forebay.Spans(seconds=4.0))
    pipe = forebay.Pipeline(plan, forebay.Audio(rate=16000))
    ```

    Under `Rows` each sample is a whole row (up to `Spans(max_seconds=)` of the default); under
    `Spans` the plan's span. The [Audio guide](../guides/audio.md) covers buckets and budgets.

    Args:
        column: The audio column.
        name: The audio's key in the batch. `None`: `"audio"`.
        rate: The sample rate to resample to.
        mono: Mix down to one channel.

    Raises:
        ValueError: The rate is not positive."""

    column: str = "audio"
    _: KW_ONLY
    name: str | None = None
    rate: int = 16000
    mono: bool = True

    def __post_init__(self) -> None:
        _name(self.name, "Audio")
        if int(self.rate) < 1:
            raise ValueError(f"forebay.Audio(rate={self.rate}): a positive rate")

    @property
    def key(self) -> str:
        """Its key in the batch: `name`, else `"audio"`."""
        return self.name or "audio"


@dataclass(frozen=True)
class Tokens:
    """Read the windows of a token stream the plan names: `batch["tokens"]`, `(B, n + 1)` ids.

    ```python
    plan = forebay.Plan(ds, global_batch_size=8, seed=0, units=forebay.TokenWindows(1024))
    pipe = forebay.Pipeline(plan, forebay.Tokens(documents=forebay.Documents(position_ids=True)))
    ```

    Which documents go into each window, and where it is cut, is the plan (`TokenWindows`); what to
    deliver with the tokens is this source. The
    [Language models guide](../guides/language-models.md) has each layout.

    Args:
        name: The tokens' key in the batch. `None`: `"tokens"`.
        dtype: `DType.INT64` or `DType.INT32`.
        documents: Deliver where documents start and end ([`Documents`][forebay.Documents]).
        fim: Rewrite documents for fill-in-the-middle training ([`FIM`][forebay.FIM]).
        loss_mask: Deliver `batch["loss_mask"]`: 0 on padding and, for chat datasets, on the prompt.

    Raises:
        ValueError: The dtype is not an integer id type, or options that exclude each other are
            combined."""

    name: str | None = None
    _: KW_ONLY
    dtype: DType = DType.INT64
    documents: Documents | None = None
    fim: FIM | None = None
    loss_mask: bool = False

    @property
    def key(self) -> str:
        """Its key in the batch: `name`, else `"tokens"`."""
        return self.name or "tokens"

    def __post_init__(self) -> None:
        _name(self.name, "Tokens")
        dtype = dtype_of(self.dtype, "Tokens(dtype=)")
        if dtype not in (DType.INT64, DType.INT32):
            raise ValueError("forebay.Tokens(dtype=): forebay.DType.INT64 or forebay.DType.INT32")
        object.__setattr__(self, "dtype", dtype)
        d, f = self.documents, self.fim
        if d is not None and f is not None and None not in (d.eos, f.eos) and d.eos != f.eos:
            raise ValueError("forebay.Tokens: Documents(eos=) and FIM(eos=) differ")
        if self.loss_mask and f is not None:
            raise ValueError(
                "forebay.Tokens: loss_mask and fim together: "
                "the rewrite moves the ids the mask covers"
            )


@dataclass(frozen=True)
class Tensor:
    """Read a column of arrays: `batch[column]`.

    ```python
    forebay.Pipeline(plan, forebay.Tensor("emb"), forebay.Fields("label"))
    # under Plan(units=Boxes)
    forebay.Pipeline(
        plan,
        forebay.Tensor("image", intensity=(-57, 164, 0, 1)),
        forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"),
    )
    ```

    The dtype and shape come from the column's [`Kind`][forebay.kinds.Kind], recorded when the
    dataset was indexed or written (raw tensors, FBZC-compressed ones, `.npy` files, a volume's
    chunked arrays). A column whose rows differ in length (`Kind` shape `(None, ...)`) arrives as
    values plus offsets: `batch[column]` holds every sample's rows end to end and
    `batch[forebay.keys.offsets_of(column)]` where each starts; `pad=n` delivers `(B, n, ...)`
    padded with zeros instead, with `batch[forebay.keys.length_of(column)]`. Padded boxes stay zero
    through the transforms; padded points move like the others, so use the lengths. Under `Boxes`
    every tensor of a volume is cut by the plan's box; under `Clips` a tensor with a `rate` is cut
    to the clip's span. A list column of the table, such as each row's boxes given to
    `forebay.index.table`, is read the same way.

    Args:
        column: The column.
        name: Its key in the batch. `None`: the column's name.
        dtype: The element type. `None` takes the column's `Kind`; given, it must match it (or the
            column records none).
        shape: One item's shape. `None` takes the column's `Kind`. Under a media plan, `None` marks
            each axis that varies with the sample's key, sized by `sizes`.
        pad: Deliver a column of rows of different lengths padded to `pad` rows. A sample with more
            rows raises [`ReadFailed`][forebay.errors.ReadFailed], or a `ValueError` when the
            pipeline is built if the table holds the lists.
        decompress: Where FBZC-compressed items are decompressed.
        rate: Under `Clips`: the column's rows per second of the video; each clip reads the rows of
            its span.
        seconds: With `rate`, the span each clip reads, in seconds (`None`: the clip's).
        intensity: Under `Boxes`: map values linearly from `(a_min, a_max)` to `(b_min, b_max)`,
            with an optional fifth `clip` flag (MONAI's `ScaleIntensityRange`).
        pad_value: Under `Boxes`: the value outside the volume.
        sizes: Under a media plan: per `None` axis of `shape`, the column holding each row's length
            on that axis.
        decoder: A decoder of this build for a column whose format has no `Kind` codec, such as PLY
            point clouds ([`Decoder`][forebay.Decoder]). It delivers what the decoder outputs, so
            it takes no other option but `name`.
        role: How the column follows its image's geometry: `Role.MASK`, `DEPTH`, `VECTOR_FIELD`,
            `POINTS`, `BOXES`, ..., or `Role.IMAGE` for an array that is an image (a CT volume).
        rows: Beside clips of frame rows (`Clips(group=)`): read the column at the row another
            column names ([`RowAt`][forebay.RowAt]), such as a pair's flow stored once on another
            pass's row.
        belongs_to: With a following role: the image it belongs to, by its name. With `Role.NONE`: a
            follower this column is a companion of (one element per element of it, such as the
            classes of the boxes).

    Raises:
        TypeError: An option has the wrong type.
        ValueError: The role and `belongs_to` disagree, a size is below 1, or `decoder` is given
            with another option than `name`."""

    column: str
    _: KW_ONLY
    name: str | None = None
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
    rows: RowAt | None = None

    def __post_init__(self) -> None:
        s = object.__setattr__
        check_option(self.rows, (RowAt, type(None)), "Tensor(rows=)")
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
            raise ValueError(
                f"forebay.Tensor({self.column!r}, rate={self.rate}): rows per second, positive"
            )
        if self.seconds is not None and self.rate is None:
            raise ValueError(f"forebay.Tensor({self.column!r}, seconds=): a span of a rate= column")
        from forebay._decode import Decoder

        check_option(self.decoder, (Decoder, type(None)), "Tensor(decoder=)")
        if self.decoder is not None:
            unused = [
                f.name
                for f in fields(self)
                if f.name not in ("column", "name", "decoder")
                and getattr(self, f.name) != f.default
            ]
            if unused:
                raise ValueError(
                    f"forebay.Tensor({self.column!r}, decoder=) delivers what the decoder outputs, "
                    f"and takes no {', '.join(f'{u}=' for u in unused)}: pass decoder options in "
                    "forebay.Decoder(name, options)"
                )
        _name(self.name, "Tensor")
        _role(self.role, self.belongs_to, "Tensor", self.key)

    @property
    def key(self) -> str:
        """Its key in the batch: `name`, else the column."""
        return self.name or self.column


@dataclass(frozen=True, init=False)
class Fields:
    """Deliver columns of the dataset, or of its annotations: one value per sample each.

    ```python
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label", "quality"))
    forebay.Pipeline(plan, forebay.Fields("price", "label"))  # tabular data: fields alone
    ```

    | column | in the batch | missing values |
    |---|---|---|
    | integer | the stored type | `missing`, and True in `batch[forebay.keys.is_null_of(name)]` |
    | bool | bool | False, and True in `batch[forebay.keys.is_null_of(name)]` |
    | floating point | the stored type | NaN |
    | string | int64 codes, numbering the sorted values | `missing` |
    | number list | the lists end to end, and `batch[forebay.keys.offsets_of(name)]` | empty list |

    int8, uint32 and uint64 columns are widened to int16, int64 and int64, and numbers from
    annotations are float64. To turn a code back into its string, use
    `forebay.attributes(ds).names[name][code]`.

    Args:
        *names: The columns, each its own key in the batch.
        rows: Read each column at the sample's neighbour rows ([`RowOffsets`][forebay.RowOffsets]):
            `(B, len(deltas), ...)`, with the padding mask `batch[forebay.keys.is_pad_of(name)]`.
        name: For one column: its key in the batch, when not the column's name.
        missing: The integer delivered for a missing integer or class. Set it to the class your loss
            ignores: -100 for PyTorch's `cross_entropy`. A pipeline raises if a value is missing
            and the column's type cannot hold this number, such as -1 in an unsigned column.

    Raises:
        ValueError: No column is named, or `name=` is given with several.
        TypeError: `missing` is not an integer."""

    names: tuple[str, ...]
    rows: RowOffsets | None
    name: str | None
    missing: int

    def __init__(
        self,
        *names: str,
        rows: RowOffsets | None = None,
        name: str | None = None,
        missing: int = -1,
    ) -> None:
        if not names:
            raise ValueError("forebay.Fields: name at least one column")
        if isinstance(missing, bool) or not isinstance(missing, int):
            raise TypeError(f"forebay.Fields(missing=) is an integer, not {missing!r}")
        check_option(rows, (RowOffsets, type(None)), "Fields(rows=)")
        _name(name, "Fields")
        if name is not None and len(names) > 1:
            raise ValueError(
                f"forebay.Fields{names}: name= is the key of one column; "
                "read the others with a Fields of their own"
            )
        object.__setattr__(self, "names", tuple(names))
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "missing", missing)

    @property
    def keys(self) -> tuple[str, ...]:
        """Each column's key in the batch."""
        return (self.name,) if self.name is not None else self.names


@dataclass(frozen=True, init=False)
class Bytes:
    """Deliver the stored bytes of columns, one `bytes` object per sample, for a `.map` to parse.

    ```python
    forebay.Pipeline(plan, forebay.Bytes("note")).map(parse)
    ```

    Args:
        *columns: The blob columns, each its own key in the batch.
        name: For one column: its key in the batch, when not the column's name.

    Raises:
        ValueError: No column is named, or `name=` is given with several."""

    columns: tuple[str, ...]
    name: str | None

    def __init__(self, *columns: str, name: str | None = None) -> None:
        if not columns:
            raise ValueError("forebay.Bytes: name at least one blob column")
        _name(name, "Bytes")
        if name is not None and len(columns) > 1:
            raise ValueError(
                f"forebay.Bytes{columns}: name= is the key of one column; "
                "read the others with a Bytes of their own"
            )
        object.__setattr__(self, "columns", tuple(columns))
        object.__setattr__(self, "name", name)

    @property
    def keys(self) -> tuple[str, ...]:
        """Each column's key in the batch."""
        return (self.name,) if self.name is not None else self.columns


@dataclass(frozen=True, init=False)
class Text:
    """Read a column of text, through text ops and an optional tokenizer.

    It arrives as `batch[name]`, a list of strings.

    ```python
    tokenizer = forebay.text.Tokenizer("bert-base-cased", max_length=77)
    pipe = forebay.Pipeline(
        plan,
        forebay.Image(),
        forebay.Text("caption", forebay.text.CaptionDropout(0.1), tokenizer=tokenizer),
    )
    for step, batch in pipe.epoch(0):
        captions, ids = batch["caption"], batch[forebay.keys.tokens_of("caption")]
    ```

    Each sample's text is its row's, after the ops, which draw from the sample's draw key: the same
    text for any rank layout, thread count or resume. A column of lists of strings (several captions
    per row) arrives as each row's items joined by newlines, the separator `forebay.text.Choice` and
    `Longest` split alternatives on. With a tokenizer, the tokens are
    `batch[forebay.keys.tokens_of(name)]`: a `forebay.text.Tokenizer` runs in Rust without holding
    Python's GIL and declares its output, int64 `(B, max_length)`; a tokenizer written in Python
    declares nothing (its output is unknown until it runs), and runs in worker processes with
    `forebay.Tuning(text={forebay.keys.tokens_of(name): forebay.tuning.Text(workers=4)})`. The
    [Text guide](../guides/text.md) has each op.

    Args:
        column: The string column.
        *ops: Text ops from `forebay.text`, such as `TagShuffle` or `CaptionDropout`, applied in
            order.
        tokenizer: A `forebay.text.Tokenizer`, or a function from a list of strings to an array.
            `None` delivers the strings alone.
        name: The text's key in the batch. `None`: the column's name.

    Raises:
        TypeError: An op is not a text op."""

    column: str
    ops: tuple[Any, ...]
    tokenizer: Any
    name: str | None

    def __init__(
        self, column: str, *ops: Any, tokenizer: Any = None, name: str | None = None
    ) -> None:
        from forebay.text import _OPS

        for o in ops:
            if not isinstance(o, _OPS):
                raise TypeError(
                    f"forebay.Text({column!r}): {o!r} is not a text op "
                    "(forebay.text.Choice, Longest, TagShuffle, TagDropout or CaptionDropout)"
                )
        _name(name, "Text")
        object.__setattr__(self, "column", column)
        object.__setattr__(self, "ops", tuple(ops))
        object.__setattr__(self, "tokenizer", tokenizer)
        object.__setattr__(self, "name", name)

    @property
    def key(self) -> str:
        """Its key in the batch: `name`, else the column."""
        return self.name or self.column


@dataclass(frozen=True)
class Python:
    """Run your own per-sample function: an escape hatch for data no source decodes.

    ```python
    def load(sample: forebay.python_stage.Sample) -> dict:
        return {"x": parse(sample["note"])}

    forebay.Pipeline(plan, forebay.Python(load, columns=["note"]))
    ```

    The function runs on threads under the GIL, once per sample. Its results are collated into
    batches.

    Args:
        fn: Called with each [`Sample`][forebay.python_stage.Sample], a dict; returns a dict of
            arrays or numbers.
        columns: The blob columns to read for it. `None` reads them all; `[]` reads none.
        collate: Combine a batch's results yourself, instead of stacking each key.
        device: The device the collated arrays go to.
        on_error: What happens when the function raises.
        blobs: How a sample's blobs are passed: views into the read buffers, or copies.
        worker_init: Called once per thread with a [`Worker`][forebay.python_stage.Worker], to set
            up state.

    Raises:
        TypeError: An option has the wrong type."""

    fn: Callable[..., Any]
    _: KW_ONLY
    columns: Sequence[str] | None = None
    collate: Callable[[list[Any]], Any] | None = None
    device: Any = None
    on_error: OnError = OnError.RAISE
    blobs: Blobs = Blobs.VIEW
    worker_init: Callable[[Worker], Any] | None = None

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(
                f"forebay.Python({self.fn!r}): takes a function of the sample, not "
                f"{type(self.fn).__name__}"
            )
        object.__setattr__(self, "on_error", OnError.of(self.on_error, "Python(on_error=)"))
        object.__setattr__(self, "blobs", Blobs.of(self.blobs, "Python(blobs=)"))
        if self.columns is not None:
            object.__setattr__(self, "columns", tuple(self.columns))


@dataclass(frozen=True)
class Target:
    """What a key a `.map` adds is, for `Pipeline.map(targets=)`.

    It gives the key's role and the image it belongs to.

    ```python
    pipe = forebay.Pipeline(plan, forebay.Image()).map(
        attach_boxes,
        targets={"boxes": forebay.Target(forebay.Role.BOXES, belongs_to="image"),
                 "cls": forebay.Target(belongs_to="boxes")},
    )
    ```

    The same pair a source declares with `role=` and `belongs_to=`: a follower moves with its
    image's transforms, and stages such as `Pipeline.mosaic` and `Pipeline.heatmaps` find it by its
    role.

    Args:
        role: How the key follows its image's geometry (`Role.MASK`, `BOXES`, `POINTS`, ...),
            `Role.IMAGE` for an image, or `Role.NONE` for a companion of a follower.
        belongs_to: With a following role: the image it belongs to. With `Role.NONE`: the follower
            it is a companion of (one element per element of it, such as the classes of the boxes).

    Raises:
        TypeError: `role` is not a `forebay.Role`.
        ValueError: The role and `belongs_to` disagree."""

    role: Role = Role.NONE
    _: KW_ONLY
    belongs_to: str | None = None

    def __post_init__(self) -> None:
        _role(self.role, self.belongs_to, "Target", "")
        if self.role is Role.NONE and self.belongs_to is None:
            raise ValueError(
                "forebay.Target(): a key of no role names the follower it belongs to (belongs_to=)"
            )


#: A source of `forebay.Pipeline(plan, *sources)`.
Source: TypeAlias = "Image | Video | Audio | Tokens | Text | Tensor | Fields | Bytes | Python"

#: Every source type, for checks.
SOURCES = (Image, Video, Audio, Tokens, Text, Tensor, Fields, Bytes, Python)


def keys(s: Any) -> tuple[str, ...]:
    """The batch keys source `s` names.

    Its `name` (or default) for a source of one column, each column's key for `Fields` and `Bytes`,
    the text and its tokens for `Text`, none for `Python` (its function's)."""
    from forebay.keys import tokens_of

    if isinstance(s, (Fields, Bytes)):
        return s.keys
    if isinstance(s, Text):
        return (s.key, tokens_of(s.key)) if s.tokenizer is not None else (s.key,)
    if isinstance(s, Python):
        return ()
    return (s.key,)


def declared(sources: Sequence[Any], by_key: bool = False) -> list[Any]:
    """The `forebay._declare.Source` of each image, follower and companion among `sources`.

    By dataset column (priming resizes columns), or by batch key with `by_key` (a pipeline's stages
    move keys); `belongs_to=` names a source by its batch key either way."""
    from forebay import _declare

    column = {s.key: s.column for s in sources if isinstance(s, (Image, Tensor, Video))}
    seen: set[Any] = set()

    def at(key: str | None) -> str | None:
        return key if by_key or key is None else column.get(key, key)

    out = []
    for s in sources:
        if isinstance(s, (Image, Tensor)) and (s.role is not Role.NONE or s.belongs_to is not None):
            made = _declare.Source(s.key if by_key else s.column, s.role, at(s.belongs_to))
            # (several images may read one column)
            if made not in seen:
                out.append(made)
            seen.add(made)
        elif isinstance(s, Video):
            out.append(_declare.Source(s.key if by_key else s.column, Role.IMAGE))
    return out


def random_groups(sources: Sequence[Any]) -> dict[str, str]:
    """The random group of each image that has one, and of what follows it, by batch key."""
    own = {
        s.key: s.random_group
        for s in sources
        if isinstance(s, Image) and s.random_group is not None
    }
    follow = {
        s.key: own[s.belongs_to]
        for s in sources
        if isinstance(s, (Image, Tensor)) and s.belongs_to in own
    }
    return {**own, **follow}


def draw_salt(group: str | None) -> int:
    """The 64-bit number that sets random group `group`'s draws apart (0: no group)."""
    if group is None:
        return 0
    return int.from_bytes(hashlib.blake2b(group.encode(), digest_size=8).digest(), "little")


__all__ = [
    "Image",
    "Video",
    "ClipAudio",
    "Audio",
    "Tokens",
    "Text",
    "Tensor",
    "Fields",
    "Bytes",
    "Python",
    "Tiles",
    "Target",
]

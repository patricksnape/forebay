"""forebay's option values: enums for fixed sets of choices, frozen specs for parameterised ones.

Every fixed set of choices is an enum here (re-exported as `fb.<Name>`), and parameterised choices are small
frozen specs (`forebay.Runs(64)`, `forebay.Blocks(8, 64)`).

```python
forebay.Pipeline(forebay.Plan(ds, shuffle=forebay.Runs(64))).image(jpeg=forebay.Jpeg.HARDWARE)
```

Strings are not accepted: `Plan(shuffle="global")` raises a `TypeError` naming `forebay.Shuffle.GLOBAL`. A member's
`.value` is its wire name: what the Rust lanes, manifests and saved JSON (Tuning, kinds.json) use.

Convention: an enum option's automatic choice is its `AUTO` member (`forebay.Decompress.AUTO`); a numeric or other
non-enum option's automatic choice is `None` (`prime_for(frames=None)`: measured).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Self, TypeAlias, TypeVar

_T = TypeVar("_T")


def frozen[T](spec: T) -> T:
    """Return `spec` with its list arguments as tuples, nested specs included, so that it can be hashed.

    Specs are frozen dataclasses; torchvision-style code passes lists (`Normalize([0.485, ...], [...])`)."""
    import copy
    import dataclasses

    if not dataclasses.is_dataclass(spec) or isinstance(spec, type):
        return spec

    def fix(v: Any) -> Any:
        if isinstance(v, (list, tuple)):
            return tuple(fix(x) for x in v)
        return frozen(v)

    out = copy.copy(spec)
    for f in dataclasses.fields(spec):
        v = getattr(spec, f.name)
        w = fix(v)
        if w is not v:
            object.__setattr__(out, f.name, w)
    return out


def public_name(t: type) -> str:
    """Return the spelling users write for a forebay type: `forebay.X` at the top level, else its module's path."""
    import forebay

    return f"forebay.{t.__name__}" if t.__name__ in forebay.__all__ else f"{t.__module__}.{t.__name__}"


class Option(Enum):
    """Base of forebay's option enums.

    Every fixed set of choices in forebay is a subclass. Parameters taking one accept only its members:
    a string raises a `TypeError` naming the member to pass (see [`of`][forebay.options.Option.of]). A member's
    `.value` is its wire name, what the Rust lanes, manifests and saved JSON use; `repr` is the
    spelling to write (`forebay.Crop.CENTER`).
    """

    def __repr__(self) -> str:
        return f"{public_name(type(self))}.{self.name}"

    __str__ = __repr__

    @classmethod
    def of(cls, v: object, where: str) -> Self:
        """Check that `v` is a member of this enum and return it.

        A string is never converted: it raises a `TypeError` whose message names the member to pass.

        Args:
            v: The value a caller passed.
            where: The parameter, for the message (e.g. `"Pipeline.image(jpeg=)"`).

        Returns:
            `v`, as a member of this enum.

        Raises:
            TypeError: `v` is a string (the message names the matching member) or not a member.
        """
        if isinstance(v, cls):
            return v
        if isinstance(v, str):
            m = next((x for x in cls if x.value == v or x.name.lower() == v.lower()), None)
            hint = repr(m) if m is not None else "one of " + ", ".join(repr(x) for x in cls)
            raise TypeError(f"{where}: strings are not accepted, pass {hint} (got {v!r})")
        raise TypeError(f"{where}: expected one of {', '.join(repr(x) for x in cls)} (got {v!r})")

    @classmethod
    def of_any(cls, v: object, where: str, allowed: Iterable[Self]) -> Self:
        """Check that `v` is one of `allowed`, a subset of this enum's members, and return it.

        As [`of`][forebay.options.Option.of], and `v` must also be in `allowed`.

        Args:
            v: The value a caller passed.
            where: The parameter, for the message (e.g. `"VideoDecoder(codec=)"`).
            allowed: The members this parameter accepts.

        Returns:
            `v`, as a member of this enum.

        Raises:
            TypeError: As `of`.
            ValueError: `v` is a member but not one of `allowed`.
        """
        m = cls.of(v, where)
        allowed = tuple(allowed)
        if m not in allowed:
            raise ValueError(f"{where}: one of {', '.join(repr(x) for x in allowed)} (got {m!r})")
        return m


def check_option(v: _T, types: tuple[type, ...], where: str) -> _T:
    """Check that `v` is an instance of one of `types` and return it.

    For parameters taking an enum or something else (`Plan.shuffle`: an enum, `forebay.Runs` or `forebay.Blocks`).
    A string raises a `TypeError` naming the enum member it would be.

    Args:
        v: The value a caller passed.
        types: The accepted classes (enums, specs, other classes; `type(None)` accepts None).
        where: The parameter, for the message (e.g. `"Plan(shuffle=)"`).

    Returns:
        `v`.

    Raises:
        TypeError: `v` is a string or not an instance of `types`.
    """
    if isinstance(v, types):
        return v
    enums = [t for t in types if issubclass(t, Option)]
    if isinstance(v, str):
        for e in enums:
            if any(x.value == v or x.name.lower() == v.lower() for x in e):
                e.of(v, where)   # (raises: the hint names the member)
    shown = {t: ", ".join(repr(x) for x in t) for t in enums}  # (an enum by its members, other types by name)
    names = ", ".join(shown.get(t, public_name(t)) for t in types if t is not type(None))
    pre = "strings are not accepted, " if isinstance(v, str) else ""
    raise TypeError(f"{where}: {pre}expected {names}{' or None' if type(None) in types else ''} (got {v!r})")


# --- plans


class Shuffle(Option):
    """How `Plan.shuffle` orders each epoch.

    Besides these members it takes a spec: [`forebay.Runs`][forebay.Runs] or [`forebay.Blocks`][forebay.Blocks].
    """
    GLOBAL = "global"
    """Every item anywhere in the dataset (a uniform permutation per epoch)."""
    NONE = "none"
    """Storage order every epoch (evaluation)."""


class Last(Option):
    """Choose how to finish an epoch when fewer than a full batch of samples remain."""
    WRAP = "wrap"
    """Fill the last batch with the first items of the next epoch. With a window plan, fill it by
    repeating recently read items from the current epoch."""
    DROP = "drop"
    """Drop the incomplete batch. This can omit up to `batch - 1` sample occurrences per epoch."""
    PARTIAL = "partial"
    """Deliver the remaining samples in a smaller batch. In a data-parallel plan, a rank can receive
    zero samples in this final step."""


@dataclass(frozen=True)
class Runs:
    """`Plan.shuffle` spec: each batch is `batch / k` runs of `k` storage-adjacent items.

    Adjacent ranges within one storage object can share a read.

    Args:
        k: Items per run; at least 1.

    Raises:
        ValueError: `k` is below 1.
    """
    k: int

    def __repr__(self) -> str:
        return f"forebay.Runs({self.k})"

    def __post_init__(self) -> None:
        if int(self.k) < 1:
            raise ValueError("Runs(k): k >= 1")

    @property
    def value(self) -> str:
        """The wire name, `"runs:<k>"`."""
        return f"runs:{int(self.k)}"


@dataclass(frozen=True)
class Blocks:
    """`Plan.shuffle` spec: blocks of storage-adjacent items, mixed in windows of blocks.

    Args:
        block: Items per block; at least 1.
        window: Blocks per mixing window; at least 1. `None`: the lane's default.

    Raises:
        ValueError: `block` or `window` is below 1.
    """
    block: int
    window: int | None = None

    def __repr__(self) -> str:
        return f"forebay.Blocks({self.block}" + ("" if self.window is None else f", {self.window}") + ")"

    def __post_init__(self) -> None:
        if int(self.block) < 1 or (self.window is not None and int(self.window) < 1):
            raise ValueError("Blocks(block, window): positive sizes")

    @property
    def value(self) -> str:
        """The wire name, `"block:<block>"` or `"block:<block>,<window>"`."""
        return f"block:{int(self.block)}" + ("" if self.window is None else f",{int(self.window)}")


@dataclass(frozen=True)
class Documents:
    """`Pipeline.tokens` spec: the document boundaries each batch carries, for attention within documents.

    Documents end at each file's end, at the ends a Megatron `.idx` or datatrove `.ds.index` records, and after
    every `eos` id when one is given. The boundaries cover the inputs, `tokens[:, :-1]`; each window also starts a
    new segment.

    Args:
        cu_seqlens: Deliver `batch["cu_seqlens"]`, the int32 segment offsets in the flattened `(B * seq_len)`
            inputs (0 first, `B * seq_len` last), and `batch["max_seqlen"]`, the longest segment: the arguments
            of FlashAttention's variable-length kernels.
        segment_ids: Deliver `batch["segment_ids"]`, int32 `(B, seq_len)`: each input's segment within its
            window, from 0.
        position_ids: Deliver `batch["position_ids"]`, int32 `(B, seq_len)`: each input's position within its
            segment, from 0.
        eos: The end-of-document id, if documents in the token stream end with one.

    Raises:
        ValueError: None of the outputs is asked for.
    """

    cu_seqlens: bool = False
    segment_ids: bool = False
    position_ids: bool = False
    eos: int | None = None

    def __post_init__(self) -> None:
        if not (self.cu_seqlens or self.segment_ids or self.position_ids):
            raise ValueError("Documents(): ask for cu_seqlens, segment_ids or position_ids")


@dataclass(frozen=True)
class FIM:
    """`Pipeline.tokens` spec: fill-in-the-middle (Bavarian et al., 2022), as Megatron applies it.

    Each document segment of a window is, with probability `rate`, cut at two uniform points into prefix, middle
    and suffix, and rewritten as `prefix_id prefix suffix_id suffix middle_id middle` (PSM). With probability
    `spm_rate` of those, it is rewritten as `prefix_id suffix_id suffix middle_id prefix middle` (SPM). A trailing
    end-of-document id (`Documents(eos=)` or `FIM(eos=)`) stays last. The rewritten window is cut back to
    `seq_len + 1` ids. The draws depend on the seed and the sample's position only.

    Args:
        rate: The probability that a segment is rewritten.
        prefix_id: The prefix sentinel's token id.
        middle_id: The middle sentinel's token id.
        suffix_id: The suffix sentinel's token id.
        spm_rate: The probability that a rewritten segment takes the SPM order.
        eos: The end-of-document id, to split segments at when no `Documents` gives one.

    Raises:
        ValueError: A rate is outside `[0, 1]`.
    """

    rate: float
    prefix_id: int
    middle_id: int
    suffix_id: int
    spm_rate: float = 0.0
    eos: int | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.rate <= 1.0 and 0.0 <= self.spm_rate <= 1.0):
            raise ValueError("FIM(rate=, spm_rate=): probabilities in [0, 1]")


class DocumentOrder(Option):
    """`Pipeline.tokens(document_order=)`: the order of a source's documents in the stream that windows are cut from."""
    STORAGE = "storage"
    """The documents as stored, the same stream every epoch: the plan's shuffle permutes its windows."""
    SHUFFLED = "shuffled"
    """A fresh order of the documents every epoch, from the seed, the source and the source's epoch, as Megatron-LM's
    GPT dataset shuffles them: the documents that share a window change from epoch to epoch. The plan's shuffle then
    permutes the windows of that stream."""


@dataclass(frozen=True)
class DocumentPacking:
    """`Pipeline.tokens` spec: whole documents packed into each sample, as supervised fine-tuning wants them.

    Each sample holds whole documents, packed into its `seq_len + 1` ids best fit and longest first, then padded
    with `pad_id`. A document longer than a sample fills one of its own and is cut to it. Every document is in one
    sample per epoch. The documents are those the dataset's document index records (Megatron `.idx`, datatrove
    `.ds.index`, `forebay.index.tokenize`), and each file ends one.

    The plan's shuffle sets which documents are packed together: `Shuffle.GLOBAL` packs a whole epoch at once and
    reads each document on its own, `Blocks(block, window)` packs the documents of `window` blocks of `block`
    consecutive documents and reads a block at once, and `Shuffle.NONE` packs the whole epoch in storage order.

    Args:
        pad_id: The id that pads each sample after its documents.
    """

    pad_id: int = 0


SHUFFLES = (Shuffle, Runs, Blocks)
ShuffleSpec: TypeAlias = "Shuffle | Runs | Blocks"
"""A `Plan.shuffle` value."""


def shuffle_of(v: object, where: str = "Plan(shuffle=)") -> ShuffleSpec:
    """Check that `v` is a `Plan.shuffle` value and return it.

    Args:
        v: The value a caller passed.
        where: The parameter, for the message.

    Returns:
        `v`: a [`Shuffle`][forebay.Shuffle] member, [`Runs`][forebay.Runs] or [`Blocks`][forebay.Blocks].

    Raises:
        TypeError: `v` is a string (the message names the spec to pass) or another type.
    """
    if isinstance(v, str):
        try:
            hint = shuffle_from_wire(v)
        except ValueError:
            hint = None
        if hint is not None:
            raise TypeError(f"{where}: strings are not accepted, pass {hint!r} (got {v!r})")
    if isinstance(v, bool):
        raise TypeError(f"{where}: pass forebay.Shuffle.GLOBAL or forebay.Shuffle.NONE, not {v!r}")
    v = check_option(v, SHUFFLES, where)
    assert isinstance(v, (Shuffle, Runs, Blocks))  # (check_option raised otherwise)
    return v


def shuffle_from_wire(s: str) -> ShuffleSpec:
    """Turn a saved or reported wire name back into its option (plan views, saved candidates).

    Args:
        s: A wire name: a `Shuffle` value, `"runs:<k>"` or `"block:<block>[,<window>]"`.

    Returns:
        The matching `Shuffle` member, `Runs` or `Blocks`.

    Raises:
        ValueError: `s` is not a wire name.
    """
    if s.startswith("runs:"):
        return Runs(int(s[5:]))
    if s.startswith("block:"):
        b, _, w = s[6:].partition(",")
        return Blocks(int(b), int(w) if w else None)
    return Shuffle(s)


class RulePolicy(Option):
    """Choose how to handle a sample occurrence that would break a window plan's batch rule.

    Passed as `policy=` to a rule ([`forebay.Distinct`][forebay.Distinct] and the others).
    """
    CARRY = "carry"
    """Defer the sample occurrence to a later batch."""
    RELAX = "relax"
    """Allow the batch to break the rule to include the pending sample."""
    STRICT = "strict"
    """Omit sample occurrences that cannot satisfy the rule."""


class Multi(Option):
    """How `forebay.Balance` weighs a sample over tags (several groups per sample)."""
    RAREST = "rarest"
    """The sample's rarest tag decides its weight."""
    SUM = "sum"
    """Summed over the sample's tags (mmdet3d CBGSDataset)."""


class SourceKind(Option):
    """What a data source is (`Dataset.kind`, `Pack.kind`)."""
    MANIFEST = "manifest"
    """A dataset with a forebay manifest: indexed in place, written, primed or a Lance dataset (`Dataset.kind`)."""
    FOLDER = "folder"
    """A plain folder of videos, local or `s3://`, with no ingest step (`Dataset.kind`)."""
    PACK = "pack"
    """An image pack (`Pack.kind`)."""


# --- image lane


class Crop(Option):
    """How the image decoder crops each image.

    The mode an opening run of sizing transforms compiles to (`forebay.sizing`). Not an argument of any API: the
    transforms choose it."""
    RANDOM_RESIZED = "random_resized"
    """`RandomResizedCrop`: a random area and aspect ratio."""
    CENTER = "center"
    """`Resize` then `CenterCrop`, or `CenterCrop` alone."""
    COVER = "cover"
    """`Resize((h, w), fit=Fit.COVER)`: scaled to cover the output, then a centre crop (kohya's buckets)."""
    NONE = "none"
    """`Resize((h, w))`: the whole image stretched, or with `fit=Fit.CONTAIN` fitted inside with black bars."""
    SHORT_EDGE = "short_edge"
    """`ResizeShortestEdge`: the short side resized, the long side capped, placed top-left on a padded batch
    canvas (detectron2 ResizeShortestEdge + ImageList)."""


class ResizeOn(Option):
    """Where the image decoder resamples (`Pipeline.image(resize_on=)`)."""
    AUTO = "auto"
    """`GPU` when the pipeline delivers to a CUDA device, `CPU` on the CPU (`to_numpy()`, `to_torch("cpu")`)."""
    GPU = "gpu"
    """A kernel resizes on the lane stream; the decode threads only decode the crop."""
    CPU = "cpu"
    """The decode threads also resize, flip and lay out; the GPU only receives a copy."""


class ImageFormat(Option):
    """How the images read by `Pipeline.image` are stored (`format=`)."""
    AUTO = "auto"
    """Each image is JPEG or PNG, detected per image."""
    FBZC = "fbzc"
    """Every image is an FBZC blob (written with `forebay.writer.encode_blob`): exact like PNG, smaller, decodable on the GPU."""


class Decompress(Option):
    """Where FBZC images, volume chunks and compressed tensor items decompress."""
    AUTO = "auto"
    """GPU when nvCOMP is installed, else CPU."""
    GPU = "gpu"
    """nvCOMP: the decode threads only copy compressed chunks, so PCIe carries compressed bytes."""
    CPU = "cpu"
    """The decode threads decompress."""


class Jpeg(Option):
    """Where `Pipeline.image` decodes JPEGs (`jpeg=`)."""
    CPU = "cpu"
    """The decode threads decode only the crop's region, DCT-scaled toward the output size."""
    GPU = "gpu"
    """nvJPEG per image: the decode threads run the Huffman decode, the GPU the IDCT and colour conversion."""
    HARDWARE = "hardware"
    """Batched nvJPEG (the GPU's JPEG engine where there is one) for a fixed `jpeg_share` of the items, the CPU
    for the rest."""


class Jpeg2000(Option):
    """Where `Pipeline.image` decodes JPEG 2000 images (`jpeg2000=`)."""
    CPU = "cpu"
    """The decode threads decode the whole image (openjp2)."""
    GPU = "gpu"
    """nvJPEG2000 per image, straight into the lane's sample layout and only a random resized crop's region; images
    it cannot write in that layout are decoded on the CPU."""


class Tiff(Option):
    """Where `Pipeline.image` decodes TIFF images (`tiff=`)."""
    CPU = "cpu"
    """The decode threads decode the whole image (the tiff crate)."""
    GPU = "gpu"
    """nvTIFF per image (LZW, deflate, PackBits or uncompressed strips and tiles), straight into the lane's sample
    layout and only a random resized crop's region; images it cannot write in that layout are decoded on the
    CPU."""


class Interpolation(Option):
    """The resampling filter of the sizing transforms (`forebay.Resize(interpolation=)` and the others)."""
    BILINEAR = "bilinear"
    """forebay's footprint-averaged bilinear."""
    BICUBIC = "bicubic"
    """PIL / torchvision antialiased bicubic (OpenCLIP's and torchvision's default)."""
    AREA = "area"
    """Area averaging (OpenCV's INTER_AREA): every source pixel under the output pixel, weighted by its overlap.
    The resize forebay.prime uses, and albumentations' and many OpenCV pipelines' downscale."""
    NEAREST = "nearest"
    """The source pixel under the output pixel's centre (PIL's NEAREST, torch's `nearest-exact`): values never blend,
    so masks and label maps keep their labels. A sizing transform uses it for image columns that are masks."""


# --- video lane


class Align(Option):
    """Where `Pipeline.video` starts a clip (`align=`)."""
    RANDOM = "random"
    """Anywhere in the video."""
    KEYFRAME = "keyframe"
    """On a keyframe."""


class Short(Option):
    """What `Pipeline.video` does with a video shorter than the clip (`short=`)."""
    PAD = "pad"
    """Pad it with its last frame."""
    SKIP = "skip"
    """Skip it."""


class VideoDecode(Option):
    """Which decoder `Pipeline.video` uses (`decode=`)."""
    AUTO = "auto"
    """`HYBRID` when the pipeline delivers to a CUDA device, `CPU` on the CPU (`to_numpy()`, `to_torch("cpu")`)."""
    NVDEC = "nvdec"
    """The GPU's NVDEC engine."""
    CPU = "cpu"
    """libavcodec on the CPU threads."""
    HYBRID = "hybrid"
    """NVDEC and the CPU threads both, taking clips from one queue."""


class Fit(Option):
    """How a frame or image is fitted to an output size: `Pipeline.video(fit=)` and `forebay.Resize(fit=)`."""
    SQUASH = "squash"
    """Stretched to the size."""
    CONTAIN = "contain"
    """Aspect kept, padded: black bars for `Resize`, `pad=` for `Pipeline.video`."""
    COVER = "cover"
    """Aspect kept, scaled to cover the size, the overflow cropped at the centre (`Resize` only)."""


class VideoCrop(Option):
    """The enum value of `Pipeline.video(crop=)`; otherwise it takes `None` or a box per video."""
    UNITS = "units"
    """Crop each clip to its unit's box (the UnitTable's boxes)."""


class VideoOutput(Option):
    """The frame layout `forebay.VideoDecoder` outputs (`output=`)."""
    RGB = "rgb"
    """Interleaved RGB, `[H, W, 3]`."""
    RGB_PLANAR = "rgb_planar"
    """Planar RGB, `[3, H, W]`."""
    NV12 = "nv12"
    """The decoder's native NV12 (a luma plane and interleaved chroma), no colour conversion."""


# --- python / tensor stages


class OnError(Option):
    """What `Pipeline.python` does when the function fails on a sample (`on_error=`)."""
    RAISE = "raise"
    """Raise the error."""
    REPLACE = "replace"
    """Replace the failing sample with another of its batch (counted in `batch["failures"]`; the slot's `row` and
    `position` are the sample it holds)."""


class FailedStep(Option):
    """What a step whose every real sample failed to read or decode does (`to_torch(failed_step=)`).

    A failed sample is replaced, whole, by another sample of its batch; a step with no sample left to copy follows
    this setting. Either way the step keeps its number, so every rank delivers the same steps, and resume is
    unchanged.
    """
    RAISE = "raise"
    """Raise a `RuntimeError` at that step."""
    DELIVER = "deliver"
    """Deliver the step: every output keeps its shape, each failed sample's payload is zeros (ragged and list
    outputs: empty; patches: the pad value; audio: length 0), its slot keeps the identity of its planned sample
    (`row`, `position`, `epoch`, `draw`, `label` and fields), and `batch["failures"]` counts it. The failure
    limits (`max_failures`, `max_failure_rate`) still apply."""


class Blobs(Option):
    """How `Pipeline.python` hands blob columns to the function (`blobs=`)."""
    VIEW = "view"
    """Zero-copy read-only views."""
    BYTES = "bytes"
    """Copies, as `bytes`."""


class DType(Option):
    """Element types (tensor columns, kernel outputs and variants).

    Parameters taking a dtype also accept NumPy / torch / JAX dtypes.
    """
    BOOL = "bool"
    """Boolean, one byte per element."""
    UINT8 = "uint8"
    """Unsigned 8-bit integer."""
    INT8 = "int8"
    """Signed 8-bit integer."""
    UINT16 = "uint16"
    """Unsigned 16-bit integer."""
    INT16 = "int16"
    """Signed 16-bit integer."""
    UINT32 = "uint32"
    """Unsigned 32-bit integer."""
    INT32 = "int32"
    """Signed 32-bit integer."""
    UINT64 = "uint64"
    """Unsigned 64-bit integer."""
    INT64 = "int64"
    """Signed 64-bit integer."""
    FLOAT16 = "float16"
    """IEEE half-precision float."""
    BFLOAT16 = "bfloat16"
    """bfloat16: float32's exponent range with a 7-bit mantissa."""
    FLOAT32 = "float32"
    """IEEE single-precision float."""
    FLOAT64 = "float64"
    """IEEE double-precision float."""


DTypeArg: TypeAlias = Any
"""A dtype argument: a `forebay.DType`, or a NumPy / torch / JAX / ml_dtypes dtype (`Any`: forebay never imports the
array libraries to type them; `dtype_of` checks it at run time)."""


def dtype_of(d: DTypeArg, where: str) -> DType:
    """Convert a forebay `DType`, or a NumPy / torch / JAX / ml_dtypes dtype, to a `DType`.

    Args:
        d: The dtype a caller passed.
        where: The parameter, for the message.

    Returns:
        The matching `DType` member.

    Raises:
        TypeError: `d` is a string (the message names the member to pass) or a dtype forebay does not support.
    """
    if isinstance(d, DType):
        return d
    if isinstance(d, str):
        return DType.of(d, where)
    import numpy as np

    from forebay.arrays import dtype_name

    if isinstance(d, type) and issubclass(d, np.generic):  # (NumPy scalar types: np.float32)
        d = np.dtype(d)
    try:
        return DType(dtype_name(d))
    except ValueError:
        raise TypeError(f"{where}: unsupported dtype {d!r}") from None


class BlobFilter(Option):
    """The pre-compression filter of `forebay.writer.encode_blob(filter=)`."""
    RGB8 = "rgb8"
    """For `uint8 [H, W, 3]` images."""
    SHUFFLE = "shuffle"
    """Bytes grouped by element byte position, for multi-byte dtypes."""
    NONE = "none"
    """No filter."""


# --- augmentation


class Dist(Option):
    """The distribution an augmentation draws its parameters from, for `RandomAffine(dist=)` and `RandomNoise(dist=)`."""
    UNIFORM = "uniform"
    """Uniform over the op's ranges."""
    NORMAL = "normal"
    """Normal, centred on the identity (angle N(0, degrees), scale N(1, scale), ...; see the op)."""


class EraseMode(Option):
    """What `forebay.RandomErasing(mode=)` fills the erased box with."""
    CONST = "const"
    """The constant `value` (a number, or one per channel)."""
    RAND = "rand"
    """One N(0, 1) colour per box (timm `rand`)."""
    PIXEL = "pixel"
    """N(0, 1) noise per pixel and channel (timm `pixel`)."""


class MixupMode(Option):
    """How often `forebay.Mixup(mode=)` draws its mixing parameters (timm's Mixup modes)."""
    BATCH = "batch"
    """One draw per batch: the batch is mixed with its flip."""
    PAIR = "pair"
    """One draw per mirrored pair (sample `i` with `B - 1 - i`)."""
    ELEM = "elem"
    """One draw per sample (partner `B - 1 - i`)."""


class Coords(Option):
    """The pixel-coordinate convention of points, for `forebay.Heatmaps(coords=)` and `crop_points(coords=)`."""
    INDEX = "index"
    """Pixel indices: an integer is a pixel centre (300W, WFLW, STAR, COCO keypoints)."""
    CONTINUOUS = "continuous"
    """Continuous: pixel centres at +0.5 (boxes, polygons)."""


# --- column kinds


class Codec(Option):
    """How a column's bytes decode (`forebay.kinds.Kind.codec`, the codecs of `forebay.writer.Image`, `forebay.VideoDecoder`)."""
    OPAQUE = "opaque"
    """Unknown data: bytes for `.python()`."""
    AUTO = "auto"
    """Image bytes whose format is detected per image (JPEG, PNG, WebP, AVIF, TIFF or JPEG 2000)."""
    JPEG = "jpeg"
    """JPEG image."""
    PNG = "png"
    """PNG image."""
    WEBP = "webp"
    """WebP image."""
    AVIF = "avif"
    """AVIF image."""
    TIFF = "tiff"
    """TIFF image (the first image of the file)."""
    JPEG2000 = "jpeg2000"
    """JPEG 2000 image: a JP2 file or a raw J2K codestream."""
    FBZC = "fbzc"
    """forebay's compressed blob (`forebay.writer.encode_blob`): exact like PNG, decodable on the GPU."""
    RAW = "raw"
    """Raw tensor bytes; the `Kind`'s `dtype` and `shape` give the layout."""
    NPY = "npy"
    """A NumPy `.npy` file, header included. `forebay.index.files` and `forebay.index.table` index whole `.npy`
    files as `RAW` rows instead, reading each header once."""
    H264 = "h264"
    """H.264 video."""
    HEVC = "hevc"
    """HEVC (H.265) video."""
    FLAC = "flac"
    """FLAC audio."""
    WAV = "wav"
    """WAV audio."""
    AAC = "aac"
    """AAC audio."""
    UTF8 = "utf8"
    """UTF-8 text."""
    SHUFFLE_ZSTD = "shuffle-zstd"
    """Byte-shuffled zstd (image-clip extras: e.g. float32 optical flow)."""


class Role(Option):
    """How a column behaves under joint geometric transforms (`forebay.kinds.Kind.role`; `forebay.geometric` targets)."""
    IMAGE = "image"
    """Resampled."""
    MASK = "mask"
    """Resampled with nearest neighbour."""
    VECTOR_FIELD = "vector_field"
    """Resampled; values scale with the resize and negate on a flip (optical flow, normals)."""
    DEPTH = "depth"
    """Resampled, values kept."""
    POINTS = "points"
    """Coordinates mapped; continuous coordinates (pixel centres at +0.5)."""
    POINTS_INDEX = "points_index"
    """Coordinates mapped; pixel-index coordinates (an integer is a pixel centre)."""
    BOXES = "boxes"
    """Box coordinates mapped: the four corners are transformed and their enclosing box is taken."""
    INTRINSICS = "intrinsics"
    """Camera matrices `[B, 3, 3]` (OpenCV convention), updated to follow the image."""
    NONE = "none"
    """Untouched (labels, embeddings, text)."""


# --- primes


class PrimeOrder(Option):
    """A row order for `forebay.prime(order=)`. `order` also accepts a `Pipeline`, whose read order is used."""
    STORAGE = "storage"
    """The dataset's storage order."""
    PLAN = "plan"
    """The plan's read order."""


class PrimeStore(Option):
    """What `forebay.priming.prime_for(store=)` stores."""
    COMPACT = "compact"
    """FBZC / JPEG at the lane's sizes."""
    OUTPUT = "output"
    """The deterministic lanes' outputs."""


class Reads(Option):
    """How a primed pipeline reads the primed dataset (`primed_pipeline(reads=)`)."""
    AUTO = "auto"
    """Object storage: blocks. Local: whichever measures faster here."""
    ITEMS = "items"
    """Item by item."""
    BLOCKS = "blocks"
    """Whole blocks (a window plan, reuse 1)."""


class EpochLength(Option):
    """What `len()` of a `forebay.Epochs` counts after `load_state_dict` (`Epochs(length=)`)."""
    WHOLE = "whole"
    """The whole epoch's steps, as a torch `DataLoader`'s length: for trainers that count the steps they already ran
    in the epoch they resume (PyTorch Lightning)."""
    LEFT = "left"
    """The steps left from the saved one: for trainers that run `len()` more steps of the epoch they resume (the
    Transformers `Trainer`)."""


class Draws(Option):
    """What a sample's random draws are keyed on (`Plan(draws=)`), and so which uses of a row look the same.

    The draws are the crop, flip, augmentation parameters and clip start of every built-in stage and lane."""
    PER_USE = "per-use"
    """Every use draws afresh: each repeat within an epoch, and each epoch, is augmented anew."""
    PER_EPOCH = "per-epoch"
    """A row's uses within an epoch draw the same, so its repeats are exact; each epoch draws anew."""
    PER_ROW = "per-row"
    """A row's uses draw the same in every epoch: a fixed augmentation per row, as an augmented copy of the dataset
    made once would give, without storing one."""


class CacheStore(Option):
    """Where the cache of a remote dataset's reads keeps them (`forebay.tuning.IO(cache_store=)`)."""
    DISK = "disk"
    """Files on local disk, under `cache_dir`. Later runs find them again."""
    RAM = "ram"
    """The host memory of the process, kept until the process ends: later pipelines over the dataset in the same
    process find it, later runs do not. It counts against the process's RAM."""
    GPU_DIRECT = "gpu-direct"
    """Files on local disk, as `DISK`, which the tensor lane on a GPU reads straight into the batch with GPUDirect
    Storage (NVIDIA's cuFile). Where the machine has no direct path (no `nvidia-fs` driver, or a file system it does
    not support), cuFile reads through host memory. Without the cuFile library, and in the other lanes, the
    files are read as `DISK`."""


class Gop(Option):
    """How `forebay.writer.Video(gop=)` chooses the keyframe interval; it also takes seconds or `{source row: seconds}`."""
    AUTO = "auto"
    """One GOP for the dataset (`forebay.gop.choose_gop`)."""
    PER_VIDEO = "per-video"
    """One per video (`choose_per_video`, under the same byte budget)."""


class Encoder(Option):
    """The H.264 encoder of `forebay.writer.Video(encoder=)`."""
    X264 = "x264"
    """libx264, on the CPU (in an ffmpeg program: `forebay.writer.Video(ffmpeg=)`)."""
    NVENC = "nvenc"
    """NVENC, on the GPU (in-process; an NVIDIA GPU)."""


class X264Preset(Option):
    """libx264's trade between encoding speed and file size, for `forebay.writer.Video(preset=)`, from fastest and largest to slowest and smallest."""
    ULTRAFAST = "ultrafast"
    """libx264 preset `ultrafast`."""
    SUPERFAST = "superfast"
    """libx264 preset `superfast`."""
    VERYFAST = "veryfast"
    """libx264 preset `veryfast`."""
    FASTER = "faster"
    """libx264 preset `faster`."""
    FAST = "fast"
    """libx264 preset `fast`."""
    MEDIUM = "medium"
    """libx264 preset `medium` (libx264's own default)."""
    SLOW = "slow"
    """libx264 preset `slow`."""
    SLOWER = "slower"
    """libx264 preset `slower`."""
    VERYSLOW = "veryslow"
    """libx264 preset `veryslow`."""


# --- annotations


class AttrKind(Option):
    """The kind of an attribute, as reported in `Attributes.kinds`.

    Annotations declare it with `forebay.annotations.Category()`, `forebay.annotations.Numeric()` or `forebay.annotations.Tags()`.
    """
    CATEGORY = "category"
    """Int codes with names."""
    NUMERIC = "numeric"
    """float64; NaN is missing."""
    TAGS = "tags"
    """Several category codes per row."""


class Match(Option):
    """How `Annotator.from_table(match=)` joins table values to dataset rows."""
    EXACT = "exact"
    """Equal to the row key."""
    BASENAME = "basename"
    """Equal file names (the key's basename)."""


# --- reports


class Lane(Option):
    """What a plan view describes (`PlanView.kind`): the pipeline's lane."""
    IMAGE = "image"
    """The image lane (`Pipeline.image`)."""
    VIDEO = "video"
    """The video lane (`Pipeline.video`)."""
    AUDIO = "audio"
    """The audio lane (`Pipeline.audio`)."""
    TENSOR = "tensor"
    """The tensor lane (`Pipeline.tensor`)."""
    PATCHES = "patch"
    """The patch lane (`Pipeline.patches`)."""
    TOKENS = "tokens"
    """The token lane (`Pipeline.tokens`)."""
    ROWS = "rows"
    """The Python stage over rows (`Pipeline.python`)."""


class FindingKind(Option):
    """The category of an `explain()` finding."""
    SPEED = "speed"
    """Loader throughput."""
    COST = "cost"
    """CPU, bytes or setup time."""
    QUALITY = "quality"
    """What the pipeline delivers rather than how fast (e.g. random-start video clips)."""


class Severity(Option):
    """How serious a `check()` issue is."""
    ERROR = "error"
    """The spec cannot do what it says."""
    WARNING = "warning"
    """Costly or degraded."""
    INFO = "info"
    """Informational."""


__all__ = ["Option", "Shuffle", "Last", "Runs", "Blocks", "Documents", "DocumentPacking", "FIM", "RulePolicy", "Multi", "SourceKind", "Crop", "ResizeOn",
           "ImageFormat", "Decompress", "Jpeg", "Interpolation", "Align", "Short", "VideoDecode", "Fit", "VideoCrop",
           "VideoOutput", "OnError", "FailedStep", "Blobs", "DType", "BlobFilter", "Dist", "EraseMode", "MixupMode", "Coords", "Codec", "Role",
           "PrimeOrder", "PrimeStore", "Reads", "Gop", "Encoder", "X264Preset", "AttrKind", "Match", "Lane", "FindingKind", "Severity"]

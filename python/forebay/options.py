"""forebay's option values: enums for fixed sets of choices, frozen specs for parameterised ones.

Every fixed set of choices is an enum here (re-exported as `fb.<Name>`), and parameterised choices
are small frozen specs (`forebay.Runs(64)`, `forebay.Blocks(8, 64)`).

```python
forebay.Pipeline(
    forebay.Plan(ds, shuffle=forebay.Runs(64)), forebay.Image(jpeg=forebay.Jpeg.HARDWARE)
)
```

Strings are not accepted: `Plan(shuffle="global")` raises a `TypeError` naming
`forebay.Shuffle.GLOBAL`. A member's `.value` is its wire name: what the Rust engines, manifests and
saved JSON (Tuning, kinds.json) use.

Convention: an enum option's automatic choice is its `AUTO` member (`forebay.Decompress.AUTO`); a
numeric or other non-enum option's automatic choice is `None` (`prime_for(frames=None)`: measured).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Self, TypeAlias, TypeVar, cast

if TYPE_CHECKING:
    from forebay import StorageWindow

_T = TypeVar("_T")


def frozen[T](spec: T) -> T:
    """Return `spec` with its list arguments as tuples, nested specs included, so it can be hashed.

    Specs are frozen dataclasses; torchvision-style code passes lists
    (`Normalize([0.485, ...], [...])`)."""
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
    """Return the name users write for a forebay type: `forebay.X` if top-level, else `module.X`."""
    import forebay

    return (
        f"forebay.{t.__name__}" if t.__name__ in forebay.__all__ else f"{t.__module__}.{t.__name__}"
    )


class Option(Enum):
    """The base class of forebay's options.

    Options are enum members, never strings: write `jpeg=forebay.Jpeg.GPU`, not `jpeg="gpu"`.
    Passing a string raises a `TypeError` that names the member to use. To read an option from a
    configuration file, call the class with the member's value:

    ```python
    jpeg = forebay.Jpeg(config["jpeg"])  # "gpu" becomes forebay.Jpeg.GPU
    ```"""

    def __repr__(self) -> str:
        return f"{public_name(type(self))}.{self.name}"

    __str__ = __repr__

    @classmethod
    def of(cls, v: object, where: str) -> Self:
        """Check that `v` is a member of this enum and return it.

        A string is never converted: it raises a `TypeError` whose message names the member to pass.

        Args:
            v: The value a caller passed.
            where: The parameter, for the message (e.g. `"Image(jpeg=)"`).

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

    For parameters taking an enum or something else (`Plan.shuffle`: an enum, `forebay.Runs` or
    `forebay.Blocks`). A string raises a `TypeError` naming the enum member it would be.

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
                # Raises: the hint names the member.
                e.of(v, where)
    # An enum by its members, other types by name.
    shown = {t: ", ".join(repr(x) for x in t) for t in enums}
    names = ", ".join(shown.get(t, public_name(t)) for t in types if t is not type(None))
    pre = "strings are not accepted, " if isinstance(v, str) else ""
    raise TypeError(
        f"{where}: {pre}expected {names}{' or None' if type(None) in types else ''} (got {v!r})"
    )


# --- plans


class Shuffle(Option):
    """Choose how each epoch is ordered, for `Plan(shuffle=)`.

    `Plan(shuffle=)` also accepts [`Runs`][forebay.Runs] and [`Blocks`][forebay.Blocks], which keep
    neighbouring rows together to make reads larger."""

    GLOBAL = "global"
    """A new random permutation of all rows every epoch."""
    NONE = "none"
    """The stored order, the same every epoch. Use it for evaluation."""


class Last(Option):
    """Choose what happens when an epoch's samples do not fill its last batch, for `Plan(last=)`.

    Use `WRAP` for training and `PARTIAL` for evaluation."""

    WRAP = "wrap"
    """Fill the batch with the first samples of the next epoch. A window plan repeats recently read
    samples of the current epoch instead."""
    DROP = "drop"
    """Skip the incomplete batch, so up to `global_batch_size - 1` samples are left out of each
    epoch."""
    PARTIAL = "partial"
    """Deliver a smaller batch with the samples that remain. With several ranks, some may get an
    empty batch."""


@dataclass(frozen=True)
class Runs:
    """Shuffle runs of neighbouring rows, instead of single rows, for `Plan(shuffle=)`.

    Each batch is made of several runs of `k` rows that are stored next to each other. A run takes
    one read instead of `k`.

    ```python
    # 256 samples per batch, in 4 reads of 64 neighbouring rows.
    plan = forebay.Plan(ds, global_batch_size=256, shuffle=forebay.Runs(64))
    ```

    Rows of one run always share a batch. If the dataset is stored by class or by video, they are
    similar, and [`Blocks`][forebay.Blocks] mixes better.
    [Shuffling and IO cost](../concepts/shuffle.md) compares the two.

    Args:
        k: The number of rows in a run.

    Raises:
        ValueError: `k` is below 1."""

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
    """Read blocks of neighbouring rows, and mix the rows of several blocks, for `Plan(shuffle=)`.

    Blocks are visited in random order. The rows of `mix` blocks are shuffled together, so each
    batch holds rows from many blocks, while each block still takes few reads.

    ```python
    # Blocks of 64 rows; batches mix rows from 16 blocks at a time.
    plan = forebay.Plan(
        ds, global_batch_size=256, shuffle=forebay.Blocks(64, mix=16)
    )
    ```

    Larger blocks need fewer reads. Mixing more blocks shuffles better and uses more memory.

    Args:
        block: The number of rows in a block.
        mix: The number of blocks to mix. `None` uses the engine's default.

    Raises:
        ValueError: `block` or `mix` is below 1."""

    block: int
    mix: int | None = None

    def __repr__(self) -> str:
        return f"forebay.Blocks({self.block}" + ("" if self.mix is None else f", {self.mix}") + ")"

    def __post_init__(self) -> None:
        if int(self.block) < 1 or (self.mix is not None and int(self.mix) < 1):
            raise ValueError("Blocks(block, mix): positive sizes")

    @property
    def value(self) -> str:
        """The wire name, `"block:<block>"` or `"block:<block>,<mix>"`."""
        return f"block:{int(self.block)}" + ("" if self.mix is None else f",{int(self.mix)}")


@dataclass(frozen=True)
class Documents:
    """Deliver where documents start and end in each window of tokens, for `Tokens(documents=)`.

    Attention can then stay within a document. Choose the form your model takes:

    ```python
    plan = forebay.Plan(ds, global_batch_size=8, units=forebay.TokenWindows(1024))
    pipe = forebay.Pipeline(
        plan, forebay.Tokens(documents=forebay.Documents(position_ids=True, eos=50256))
    )
    for step, batch in pipe.steps():
        logits = model(batch["tokens"][:, :-1], position_ids=batch["position_ids"])
    ```

    A document ends at the end of its file, where the dataset's document index says so (Megatron
    `.idx` or datatrove `.ds.index`), and after every `eos` token if you give one. A new window
    always starts a new segment. The outputs describe the inputs, `tokens[:, :-1]`.

    Args:
        cu_seqlens: Deliver `batch["cu_seqlens"]`, the int32 start of each segment in the flattened
            batch followed by its total length, and `batch["max_seqlen"]`, the length of the
            longest. FlashAttention takes these.
        segment_ids: Deliver `batch["segment_ids"]`, int32 `(B, seq_len)`: the number of each
            token's segment within its sample.
        position_ids: Deliver `batch["position_ids"]`, int32 `(B, seq_len)`: each token's position,
            counted from the start of its segment.
        eos: The token that ends a document. `None` uses only the files and the document index.

    Raises:
        ValueError: None of the three outputs is chosen."""

    cu_seqlens: bool = False
    segment_ids: bool = False
    position_ids: bool = False
    eos: int | None = None

    def __post_init__(self) -> None:
        if not (self.cu_seqlens or self.segment_ids or self.position_ids):
            raise ValueError("Documents(): ask for cu_seqlens, segment_ids or position_ids")


@dataclass(frozen=True)
class FIM:
    """`Tokens` spec: fill-in-the-middle (Bavarian et al., 2022), as Megatron applies it.

    Each document segment of a window is, with probability `rate`, cut at two uniform points into
    prefix, middle and suffix, and rewritten as `prefix_id prefix suffix_id suffix middle_id middle`
    (PSM). With probability `spm_rate` of those, it is rewritten as
    `prefix_id suffix_id suffix middle_id prefix middle` (SPM). A trailing end-of-document id
    (`Documents(eos=)` or `FIM(eos=)`) stays last. The rewritten window is cut back to `seq_len + 1`
    ids. The draws depend on the seed and the sample's position only.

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
    """Choose the order of documents before they are cut into windows (`TokenWindows(order=)`)."""

    STORAGE = "storage"
    """Keep the stored order. Documents that share a window share it in every epoch."""
    SHUFFLED = "shuffled"
    """Shuffle the documents every epoch, as Megatron-LM does, so that different documents share a
    window each time. Each document then takes a read of its own."""


@dataclass(frozen=True)
class DocumentPacking:
    """Fill each sample with whole documents and pad the rest, for `TokenWindows(packing=)`.

    This is the usual layout for supervised fine-tuning, where each document is a prompt and its
    response.

    ```python
    plan = forebay.Plan(ds, global_batch_size=8,
                        units=forebay.TokenWindows(2048, packing=forebay.DocumentPacking(pad_id=0)))
    pipe = forebay.Pipeline(
        plan, forebay.Tokens(documents=forebay.Documents(cu_seqlens=True), loss_mask=True)
    )
    ```

    Documents are packed longest first, each where it leaves the least space. Every document appears
    once per epoch. A document longer than a sample is cut to fit;
    [`Pipeline.check`][forebay.Pipeline.check] counts these.

    The plan's shuffle decides which documents can share a sample. `Shuffle.GLOBAL` packs the whole
    epoch together and reads each document separately. `Blocks(block, mix)` packs `mix` blocks
    at a time and reads each block at once, which is faster on slow storage. The dataset needs a
    document index, which [`forebay.ingest.tokenize`][forebay.ingest.tokenize] writes.

    Args:
        pad_id: The token that fills the rest of a sample."""

    pad_id: int = 0


ShuffleSpec: TypeAlias = "Shuffle | Runs | Blocks | StorageWindow"
"""A `Plan.shuffle` value."""


def shuffle_of(v: object, where: str = "Plan(shuffle=)") -> ShuffleSpec:
    """Check that `v` is a `Plan.shuffle` value and return it.

    Args:
        v: The value a caller passed.
        where: The parameter, for the message.

    Returns:
        `v`: a [`Shuffle`][forebay.Shuffle] member, [`Runs`][forebay.Runs],
        [`Blocks`][forebay.Blocks] or [`StorageWindow`][forebay.StorageWindow].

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
    from forebay import StorageWindow

    v = check_option(v, (Shuffle, Runs, Blocks, StorageWindow), where)
    # check_option raised otherwise.
    return cast("ShuffleSpec", v)


def shuffle_from_wire(s: str) -> ShuffleSpec:
    """Turn a saved or reported wire name back into its option (plan views, saved candidates).

    Args:
        s: A wire name: a `Shuffle` value, `"runs:<k>"` or `"block:<block>[,<mix>]"`.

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
    """Choose what happens to a sample that would break a batch rule, for `policy=` of the rules.

    The rules are [`Distinct`][forebay.Distinct], [`Homogeneous`][forebay.Homogeneous] and
    [`PerBatch`][forebay.PerBatch]."""

    CARRY = "carry"
    """Keep the sample for a later batch."""
    RELAX = "relax"
    """Put the sample in a batch even though it breaks the rule."""
    STRICT = "strict"
    """Leave the sample out of the epoch."""


class Multi(Option):
    """Choose how `Balance(multi=)` weighs a sample that has several tags."""

    RAREST = "rarest"
    """Use the weight of the sample's rarest tag."""
    SUM = "sum"
    """Add up the weights of all the sample's tags, as mmdet3d's `CBGSDataset` does."""


class SourceKind(Option):
    """Choose how forebay opens a dataset, for `Dataset(kind=)`."""

    MANIFEST = "manifest"
    """A dataset with a forebay manifest. This covers all datasets made with `forebay.index`,
    `forebay.writer`, `forebay.prime` or `forebay.index.lance`."""
    FOLDER = "folder"
    """A plain folder of videos, local or on S3, that has not been indexed."""
    PACK = "pack"
    """An image pack. [`Pack`][forebay.Pack] sets this itself."""


# --- image lane


class Crop(Option):
    """How the image decoder crops each image.

    The mode an opening run of sizing transforms compiles to (`forebay.sizing`). Not an argument of
    any API: the transforms choose it."""

    RANDOM_RESIZED = "random_resized"
    """`RandomResizedCrop`: a random area and aspect ratio."""
    RANDOM_SHAPED = "random_shaped"
    """`RandomResizedCrop(ratio=None)`: a random area, of the output's shape."""
    CENTER = "center"
    """`Resize` then `CenterCrop`, or `CenterCrop` alone."""
    COVER = "cover"
    """`Resize((h, w), fit=Fit.COVER)`: scaled to cover the output, then a centre crop (kohya's
    buckets)."""
    NONE = "none"
    """`Resize((h, w))`: the whole image stretched, or with `fit=Fit.CONTAIN` fitted inside with
    black bars."""
    PATCH = "patch"
    """`Plan(units=Patches(size))`: the output's size at a random place, never resized."""
    GRID = "grid"
    """`Plan(units=Patches(size, at=Grid()))`: a sample's patch of the grid, never resized."""
    SHORT_EDGE = "short_edge"
    """`ResizeShortestEdge`: the short side resized, the long side capped, placed top-left on a
    padded batch canvas (detectron2 ResizeShortestEdge + ImageList)."""


class ResizeOn(Option):
    """Choose where images are resized, for `Image(resize_on=)`."""

    AUTO = "auto"
    """Resize on the output device: `GPU` for a CUDA output, otherwise `CPU`."""
    GPU = "gpu"
    """Resize on the GPU. The CPU threads only decode the crop."""
    CPU = "cpu"
    """Resize on the CPU threads, before the batch is copied to the GPU."""


class ImageFormat(Option):
    """Say how images are stored, for `Image(format=)`."""

    AUTO = "auto"
    """Detect the format of each image: JPEG, PNG, WebP, AVIF, TIFF or JPEG 2000."""
    FBZC = "fbzc"
    """forebay's own lossless format, written by `forebay.writer`. Smaller than PNG, and decodable
    on the GPU."""


class Decompress(Option):
    """Choose where data forebay compressed is decompressed: FBZC images, volumes and tensors."""

    AUTO = "auto"
    """Use the GPU when nvCOMP is installed, otherwise the CPU."""
    GPU = "gpu"
    """Decompress on the GPU with nvCOMP. Only compressed bytes cross PCIe."""
    CPU = "cpu"
    """Decompress on the CPU threads."""


class Jpeg(Option):
    """Choose the JPEG decoder, for `Image(jpeg=)`."""

    CPU = "cpu"
    """Decode on the CPU threads, reading only the crop's region at close to the output
    resolution."""
    GPU = "gpu"
    """Share each image between the two: CPU threads do the entropy decoding, and the GPU the rest,
    with nvJPEG."""
    HARDWARE = "hardware"
    """Send a fraction `jpeg_share` of the images to the GPU's JPEG engine, through nvJPEG, and
    decode the rest on the CPU."""


class Jpeg2000(Option):
    """Choose the JPEG 2000 decoder, for `Image(jpeg2000=)`.

    `GPU` needs `pip install nvidia-nvjpeg2k-cu13`."""

    CPU = "cpu"
    """Decode whole images on the CPU threads."""
    GPU = "gpu"
    """Decode on the GPU with nvJPEG2000. For a random resized crop, only the crop's region is
    decoded. Images it does not support are decoded on the CPU."""


class Tiff(Option):
    """Choose the TIFF decoder, for `Image(tiff=)`.

    `GPU` needs `pip install nvidia-nvtiff-cu13 nvidia-libnvcomp-cu13`."""

    CPU = "cpu"
    """Decode whole images on the CPU threads."""
    GPU = "gpu"
    """Decode on the GPU with nvTIFF, for LZW, deflate, PackBits and uncompressed images. For a
    random resized crop, only the crop's region is decoded. Images it does not support are decoded
    on the CPU."""


class Interpolation(Option):
    """Choose a sizing transform's resampling filter, such as `forebay.Resize(interpolation=)`."""

    BILINEAR = "bilinear"
    """Antialiased bilinear, as in PIL and torchvision."""
    BICUBIC = "bicubic"
    """Antialiased bicubic, as in PIL and torchvision. OpenCLIP uses it."""
    LANCZOS = "lanczos"
    """Antialiased Lanczos with three lobes, as in PIL. SmolVLM and Idefics3 use it."""
    AREA = "area"
    """Area averaging, as OpenCV's `INTER_AREA`. `forebay.prime` resizes with it."""
    NEAREST = "nearest"
    """The nearest source pixel, as torch's `nearest-exact`. Values never blend, so masks keep their
    labels. Mask columns always use it."""


# --- video lane


class Align(Option):
    """Choose where clips start, for `Clips(align=)`."""

    RANDOM = "random"
    """Clips start anywhere in the row or span."""
    KEYFRAME = "keyframe"
    """Clips start only on keyframes, which needs less decoding but gives fewer distinct clips."""
    EVEN = "even"
    """`Clips(per_row=)` clips at the centres of equal parts of each row or span, leaving room for
    the clip (test-time evaluation, as mmaction2's `SampleFrames(test_mode=True)`)."""


class Short(Option):
    """Choose what to do with videos shorter than the clip, for `Clips(short=)`."""

    PAD = "pad"
    """Repeat the last frame to fill the clip."""
    SKIP = "skip"
    """Leave the video out, and fill the batch with the next sample."""


class VideoDecode(Option):
    """Choose the video decoder, for `Video(decode=)`."""

    AUTO = "auto"
    """`HYBRID` for a CUDA output, otherwise `CPU`."""
    NVDEC = "nvdec"
    """The GPU's video decoder, NVDEC."""
    CPU = "cpu"
    """FFmpeg's decoders, on CPU threads."""
    HYBRID = "hybrid"
    """NVDEC and CPU threads at the same time, taking clips from one queue."""


class Fit(Option):
    """How `forebay.Resize(fit=)` fits an image or a video frame to the output size."""

    SQUASH = "squash"
    """Stretch to the output size, without keeping the aspect ratio."""
    CONTAIN = "contain"
    """Keep the aspect ratio and pad the rest. Images are padded with black, video frames with
    `Resize(fill=)`."""
    COVER = "cover"
    """Keep the aspect ratio, scale to cover the output, and crop the overflow at the centre. Images
    only."""


class VideoCrop(Option):
    """Choose where crop boxes come from, for `Clips(crop=)`.

    The argument also accepts one box per video, or `None` for the whole frame."""

    UNITS = "units"
    """Crop each clip to its unit's box, from the plan's crop boxes (`Clips(crop=)`, `views=`)."""


class VideoOutput(Option):
    """Choose the frame layout that `forebay.VideoDecoder` returns, for `output=`."""

    RGB = "rgb"
    """Interleaved RGB, `[H, W, 3]`."""
    RGB_PLANAR = "rgb_planar"
    """Planar RGB, `[3, H, W]`."""
    NV12 = "nv12"
    """The decoder's native NV12 (a luma plane and interleaved chroma), no colour conversion."""


# --- python / tensor stages


class OnError(Option):
    """Choose what happens when your function raises, for `Python(on_error=)`."""

    RAISE = "raise"
    """Stop the run with the function's error."""
    REPLACE = "replace"
    """Put another sample of the batch in its place, and count the failure in
    `batch["failures"]`."""


class OnFailure(Option):
    """Choose what a sample that cannot be read or decoded becomes, for `to_torch(on_failure=)`.

    A failed sample keeps its place whichever you choose, so the other samples, later steps and
    other ranks are not affected. It counts towards `batch["failures"]`, `max_failures` and
    `max_failure_rate`, and `pipe.failed_samples()` says why it failed.

    With `REPLACE_OR_ZERO` and `ZERO`, every batch has `batch["valid"]`
    ([`Meta.VALID`][forebay.keys.Meta.VALID]): one bool per sample, on the output device like the
    label, False for each sample set to zero. Mask the loss or the metric with it."""

    REPLACE = "replace"
    """Put another sample of the batch in its place, with that sample's label and metadata. This
    suits training. A step whose every sample failed takes the batch of a step nearby, and raises
    [`StepFailed`][forebay.errors.StepFailed] when those failed as well."""
    REPLACE_OR_ZERO = "replace_or_zero"
    """As `REPLACE`, but a step whose every sample failed is delivered with all of them set to
    zero, as `ZERO` does."""
    ZERO = "zero"
    """Set its data to zero, in every source. Patches hold the pad value, and lists are empty.
    `row`, `label` and the other columns keep the sample's own values. This suits evaluation, where
    a replacement would count another sample twice."""


class Blobs(Option):
    """Choose how your function receives a column's bytes, for `Python(blobs=)`."""

    VIEW = "view"
    """Read-only views, without a copy. They are valid only while your function handles the
    sample."""
    BYTES = "bytes"
    """Copies, as `bytes`."""


class DType(Option):
    """A data type, for tensor columns and kernel outputs.

    Arguments that take a `DType` also accept the types of NumPy, PyTorch and JAX, such as
    `np.float32`."""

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
"""A dtype argument: a `forebay.DType`, or a NumPy / torch / JAX / ml_dtypes dtype (`Any`: forebay
never imports the array libraries to type them; `dtype_of` checks it at run time)."""


def dtype_of(d: DTypeArg, where: str) -> DType:
    """Convert a forebay `DType`, or a NumPy / torch / JAX / ml_dtypes dtype, to a `DType`.

    Args:
        d: The dtype a caller passed.
        where: The parameter, for the message.

    Returns:
        The matching `DType` member.

    Raises:
        TypeError: `d` is a string (the message names the member to pass) or a dtype forebay does
            not support.
    """
    if isinstance(d, DType):
        return d
    if isinstance(d, str):
        return DType.of(d, where)
    import numpy as np

    from forebay._arrays import dtype_name

    if isinstance(d, type) and issubclass(d, np.generic):
        d = np.dtype(d)
    try:
        return DType(dtype_name(d))
    except ValueError:
        raise TypeError(f"{where}: unsupported dtype {d!r}") from None


class BlobFilter(Option):
    """Choose how bytes are rearranged before compression: `forebay.writer.encode_blob(filter=)`."""

    RGB8 = "rgb8"
    """For `uint8 [H, W, 3]` images."""
    SHUFFLE = "shuffle"
    """Bytes grouped by element byte position, for multi-byte dtypes."""
    NONE = "none"
    """No filter."""


# --- augmentation


class Dist(Option):
    """Choose random parameters' distribution, for `RandomAffine(dist=)`, `RandomNoise(dist=)`."""

    UNIFORM = "uniform"
    """Uniform over the op's ranges."""
    NORMAL = "normal"
    """Normal, centred on the identity (angle N(0, degrees), scale N(1, scale), ...; see the op)."""


class EraseMode(Option):
    """Choose what fills an erased box, for `RandomErasing(mode=)`."""

    CONST = "const"
    """The constant `value` (a number, or one per channel)."""
    RAND = "rand"
    """One N(0, 1) colour per box (timm `rand`)."""
    PIXEL = "pixel"
    """N(0, 1) noise per pixel and channel (timm `pixel`)."""


class MixupMode(Option):
    """Choose how often mixing parameters are drawn, for `Mixup(mode=)`.

    The modes are timm's. In each, sample `i` is mixed with sample `B - 1 - i`."""

    BATCH = "batch"
    """One draw per batch: the batch is mixed with its flip."""
    PAIR = "pair"
    """One draw per mirrored pair (sample `i` with `B - 1 - i`)."""
    ELEM = "elem"
    """One draw per sample (partner `B - 1 - i`)."""


class Coords(Option):
    """Say where a pixel's centre is, for `forebay.heatmap.apply(coords=)`, `crop_points(coords=)`.

    A pipeline's heatmaps take it from the points' role."""

    INDEX = "index"
    """Pixel indices: an integer is a pixel centre (300W, WFLW, STAR, COCO keypoints)."""
    CONTINUOUS = "continuous"
    """Continuous: pixel centres at +0.5 (boxes, polygons)."""


# --- column kinds


class Codec(Option):
    """The format that a column's bytes are stored in."""

    OPAQUE = "opaque"
    """Unknown data: bytes for `forebay.Bytes` or `forebay.Python`."""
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
    """forebay's compressed blob (`forebay.writer.encode_blob`): exact like PNG, decodable on the
    GPU."""
    RAW = "raw"
    """Raw tensor bytes; the `Kind`'s `dtype` and `shape` give the layout."""
    NPY = "npy"
    """A NumPy `.npy` file, header included. `forebay.index.files` and `forebay.index.table` index
    whole `.npy` files as `RAW` rows instead, reading each header once."""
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
    VOLUME = "volume"
    """One array of a volume dataset (`forebay.ingest.volumes`): 3-D chunks compressed one by
    one, located by the row's chunk index. It is read patch by patch (`Patches`), never whole."""
    IMAGES = "images"
    """The images of one conversation, with the sizes a vision-language model's processor resizes
    each to (`forebay.ingest.tokenize`). `Image` reads them, as patches (`select=`) or whole."""
    ZARR = "zarr"
    """A Zarr v3 array indexed in place (`forebay.index.zarr`): read window by window
    (`forebay.Tensor(<array>)`), never whole."""


class Role(Option):
    """Say how a column follows the image's crops, flips and other geometric transforms.

    Declare a role on the source
    (`forebay.Tensor("mask", role=forebay.Role.MASK, belongs_to="image")`), or on the `.map` that
    adds the key
    (`map(fn, targets={"mask": forebay.Target(forebay.Role.MASK, belongs_to="image")})`)."""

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


#: The roles of images that hold values, not colours: never blended, scaled or stored lossily.
VALUES = (Role.MASK, Role.DEPTH)


# --- primes


class PrimeStore(Option):
    """Choose what `forebay.priming.prime_for(store=)` writes."""

    COMPACT = "compact"
    """FBZC / JPEG at the engine's sizes."""
    OUTPUT = "output"
    """The deterministic engines' outputs."""


class Reads(Option):
    """Choose how a pipeline reads its primed dataset."""

    AUTO = "auto"
    """Object storage: blocks. Local: whichever measures faster here."""
    ITEMS = "items"
    """Item by item."""
    BLOCKS = "blocks"
    """Whole blocks (a window plan, reuse 1)."""


class EpochLength(Option):
    """Choose what `len()` returns after resuming mid-epoch, for `Epochs(length=)`."""

    WHOLE = "whole"
    """The whole epoch's steps, as a torch `DataLoader`'s length: for trainers that count the steps
    they already ran in the epoch they resume (PyTorch Lightning)."""
    LEFT = "left"
    """The steps left from the saved one: for trainers that run `len()` more steps of the epoch they
    resume (the Transformers `Trainer`)."""


class Draws(Option):
    """Choose which uses of a row look the same, for `Plan(draws=)`.

    This covers every built-in random choice: crops, flips, augmentation parameters and the starts
    of clips. See [Randomness](../concepts/randomness.md#which-uses-look-the-same)."""

    PER_USE = "per-use"
    """Every use draws afresh: each repeat within an epoch, and each epoch, is augmented anew."""
    PER_EPOCH = "per-epoch"
    """A row's uses within an epoch draw the same, so its repeats are exact; each epoch draws
    anew."""
    PER_ROW = "per-row"
    """A row's uses draw the same in every epoch: a fixed augmentation per row, as an augmented copy
    of the dataset made once would give, without storing one."""


class Placement(Option):
    """Choose the CPU cores a pipeline's threads run on (`forebay.tuning.Loader(placement=)`)."""

    ANYWHERE = "anywhere"
    """Any core the process may use. The operating system places the threads."""
    LOOP_CACHE = "loop-cache"
    """The cores that share a last-level cache with the training loop's thread when the loop
    starts. Many AMD processors have several such groups of cores, and moving small batches between
    them costs time."""


class Spread(Option):
    """Choose where a mixture's groups fall within the stream of samples (`Mixture(spread=)`).

    Either way each block of 4,096 samples holds each group's share exactly."""

    EVEN = "even"
    """As evenly as each share allows, so every batch holds each group's share to within a sample
    or two: 16 of a batch of 64 for a quarter. A small group is in every batch."""
    RANDOM = "random"
    """At random places in each block, so batches differ around the share, as with PyTorch's
    `WeightedRandomSampler`."""


class CacheStore(Option):
    """Choose where a remote dataset's local cache is kept (`forebay.tuning.IO(cache_store=)`)."""

    DISK = "disk"
    """Files on local disk, under `cache_dir`. Later runs find them again."""
    RAM = "ram"
    """The host memory of the process, kept until the process ends: later pipelines over the dataset
    in the same process find it, later runs do not. It counts against the process's RAM."""
    GPU_DIRECT = "gpu-direct"
    """Files on local disk, as `DISK`, which the tensor engine on a GPU reads straight into the
    batch with GPUDirect Storage (NVIDIA's cuFile). Where the machine has no direct path (no
    `nvidia-fs` driver, or a file system it does not support), cuFile reads through host memory.
    Without the cuFile library, and in the other engines, the files are read as `DISK`."""


class Gop(Option):
    """Let forebay choose re-encoded videos' keyframe interval, for `forebay.writer.Video(gop=)`.

    The argument also accepts a number of seconds, or `{source row: seconds}`."""

    AUTO = "auto"
    """One GOP for the dataset (`forebay.gop.choose_gop`)."""
    PER_VIDEO = "per-video"
    """One per video (`choose_per_video`, under the same byte budget)."""


class Encoder(Option):
    """Choose the H.264 encoder, for `forebay.writer.Video(encoder=)`."""

    X264 = "x264"
    """libx264, on the CPU (in an ffmpeg program: `forebay.writer.Video(ffmpeg=)`)."""
    NVENC = "nvenc"
    """NVENC, on the GPU (in-process; an NVIDIA GPU)."""


class X264Preset(Option):
    """Choose between encoding speed and file size, for `forebay.writer.Video(preset=)`.

    The presets are libx264's, from the fastest, with the largest files, to the slowest, with the
    smallest."""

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
    """An attribute's kind, as [`Attributes.kinds`][forebay.annotations.Attributes] reports it."""

    CATEGORY = "category"
    """Int codes with names."""
    NUMERIC = "numeric"
    """float64; NaN is missing."""
    TAGS = "tags"
    """Several category codes per row."""


class Match(Option):
    """Choose how a table's rows match the dataset's, for `Annotator.from_table(match=)`."""

    EXACT = "exact"
    """Equal to the row key."""
    BASENAME = "basename"
    """Equal file names (the key's basename)."""


# --- reports


class ViewKind(Option):
    """The kind of data that a [`PlanView`][forebay.plan_view.PlanView] describes."""

    IMAGE = "image"
    """Rows of images (`forebay.Image`)."""
    VIDEO = "video"
    """Clips of videos (`forebay.Clips`)."""
    AUDIO = "audio"
    """Audio (`forebay.Spans`)."""
    TENSOR = "tensor"
    """Rows of tensors (`forebay.Tensor`)."""
    PATCHES = "patch"
    """Patches of volumes and arrays (`forebay.Patches`)."""
    TOKENS = "tokens"
    """Token windows (`forebay.TokenWindows`)."""
    ROWS = "rows"
    """Rows (`forebay.Rows`)."""
    MEDIA = "media"
    """Joint image and video rows (`Clips(frames=(...))` with `Buckets(batch=)`)."""


class FindingKind(Option):
    """What a finding of [`Pipeline.explain`][forebay.Pipeline.explain] would improve."""

    SPEED = "speed"
    """Loader throughput."""
    COST = "cost"
    """CPU, bytes or setup time."""
    QUALITY = "quality"
    """What the pipeline delivers rather than how fast (e.g. random-start video clips)."""


class Severity(Option):
    """How serious an issue found by [`Pipeline.check`][forebay.Pipeline.check] is."""

    ERROR = "error"
    """The spec cannot do what it says."""
    WARNING = "warning"
    """Costly or degraded."""
    INFO = "info"
    """Informational."""


class Verdict(Option):
    """How a property measured by [`Plan.quality`][forebay.Plan.quality] compares with a shuffle."""

    OK = "ok"
    """As good as a true shuffle's."""
    NOTE = "note"
    """Different from a true shuffle's, for a reason the plan gives or that only you can judge."""
    POOR = "poor"
    """Worse than a true shuffle's."""


__all__ = [
    "Option",
    "Shuffle",
    "Last",
    "Runs",
    "Blocks",
    "Documents",
    "DocumentPacking",
    "FIM",
    "RulePolicy",
    "Multi",
    "SourceKind",
    "ResizeOn",
    "ImageFormat",
    "Decompress",
    "Jpeg",
    "Interpolation",
    "Align",
    "Short",
    "VideoDecode",
    "Fit",
    "VideoCrop",
    "VideoOutput",
    "OnError",
    "OnFailure",
    "Blobs",
    "DType",
    "BlobFilter",
    "Dist",
    "EraseMode",
    "MixupMode",
    "Coords",
    "Codec",
    "Role",
    "PrimeStore",
    "Reads",
    "Gop",
    "Encoder",
    "X264Preset",
    "AttrKind",
    "Match",
    "ViewKind",
    "FindingKind",
    "Severity",
    "Verdict",
    "Spread",
    "DocumentOrder",
    "Draws",
    "Placement",
    "CacheStore",
    "EpochLength",
    "Jpeg2000",
    "Tiff",
]

"""forebay's option values: every fixed set of choices is an enum here (re-exported as fb.<Name>), and
parameterised choices are small frozen specs (fb.Runs(64), fb.Blocks(8, 64)).

    fb.Pipeline(fb.Plan(ds, shuffle=fb.Runs(64))).image(crop=fb.Crop.CENTER, jpeg=fb.Jpeg.HARDWARE)

Strings are not accepted: Plan(shuffle="global") raises a TypeError naming fb.Shuffle.GLOBAL. A member's
`.value` is its wire name: what the Rust lanes, manifests and saved JSON (Tuning, kinds.json) use.

Convention: an enum option's automatic choice is its AUTO member (fb.Decompress.AUTO); a numeric or other
non-enum option's automatic choice is None (bake_for(frames=None): measured)."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Self, TypeAlias, TypeVar

_T = TypeVar("_T")


class Option(Enum):
    """Base of forebay's option enums."""

    def __repr__(self) -> str:
        return f"fb.{type(self).__name__}.{self.name}"

    __str__ = __repr__

    @classmethod
    def of(cls, v: object, where: str) -> Self:
        """`v` as a member of this enum; a string (or anything else) raises a TypeError naming the member to
        pass. `where`: the parameter, for the message (e.g. "Pipeline.image(crop=)")."""
        if isinstance(v, cls):
            return v
        if isinstance(v, str):
            m = next((x for x in cls if x.value == v or x.name.lower() == v.lower()), None)
            hint = repr(m) if m is not None else "one of " + ", ".join(repr(x) for x in cls)
            raise TypeError(f"{where}: strings are not accepted, pass {hint} (got {v!r})")
        raise TypeError(f"{where}: expected one of {', '.join(repr(x) for x in cls)} (got {v!r})")

    @classmethod
    def of_any(cls, v: object, where: str, allowed: Iterable[Self]) -> Self:
        """As of(), and `v` must be one of `allowed` (a subset of the members)."""
        m = cls.of(v, where)
        allowed = tuple(allowed)
        if m not in allowed:
            raise ValueError(f"{where}: one of {', '.join(repr(x) for x in allowed)} (got {m!r})")
        return m


def check_option(v: _T, types: tuple[type, ...], where: str) -> _T:
    """`v` if it is an instance of one of `types` (enums, specs, other classes); a string raises a TypeError
    naming the enum member it would be. For parameters taking an enum OR something else (Plan.shuffle)."""
    if isinstance(v, types):
        return v
    enums = [t for t in types if issubclass(t, Option)]
    if isinstance(v, str):
        for e in enums:
            if any(x.value == v or x.name.lower() == v.lower() for x in e):
                e.of(v, where)   # (raises: the hint names the member)
    names = ", ".join(", ".join(repr(x) for x in t) if t in enums else f"fb.{t.__name__}"
                      for t in types if t is not type(None))
    pre = "strings are not accepted, " if isinstance(v, str) else ""
    raise TypeError(f"{where}: {pre}expected {names}{' or None' if type(None) in types else ''} (got {v!r})")


# --- plans


class Shuffle(Option):
    """Plan.shuffle: GLOBAL (every item anywhere), NONE (storage order every epoch: evaluation); or a
    spec, fb.Runs(k) / fb.Blocks(block, window)."""
    GLOBAL = "global"
    NONE = "none"


@dataclass(frozen=True)
class Runs:
    """Plan.shuffle: each batch is batch / k runs of k storage-adjacent items (one read per run: object
    stores)."""
    k: int

    def __repr__(self) -> str:
        return f"fb.Runs({self.k})"

    def __post_init__(self) -> None:
        if int(self.k) < 1:
            raise ValueError("Runs(k): k >= 1")

    @property
    def value(self) -> str:
        return f"runs:{int(self.k)}"


@dataclass(frozen=True)
class Blocks:
    """Plan.shuffle: blocks of `block` storage-adjacent items, mixed in windows of `window` blocks (None: the
    lane's default)."""
    block: int
    window: int | None = None

    def __repr__(self) -> str:
        return f"fb.Blocks({self.block}" + ("" if self.window is None else f", {self.window}") + ")"

    def __post_init__(self) -> None:
        if int(self.block) < 1 or (self.window is not None and int(self.window) < 1):
            raise ValueError("Blocks(block, window): positive sizes")

    @property
    def value(self) -> str:
        return f"block:{int(self.block)}" + ("" if self.window is None else f",{int(self.window)}")


SHUFFLES = (Shuffle, Runs, Blocks)
#: A Plan.shuffle value.
ShuffleSpec: TypeAlias = "Shuffle | Runs | Blocks"


def shuffle_of(v: object, where: str = "Plan(shuffle=)") -> ShuffleSpec:
    if isinstance(v, str):
        try:
            hint = shuffle_from_wire(v)
        except ValueError:
            hint = None
        if hint is not None:
            raise TypeError(f"{where}: strings are not accepted, pass {hint!r} (got {v!r})")
    v = check_option(v, SHUFFLES, where)
    assert isinstance(v, (Shuffle, Runs, Blocks))  # (check_option raised otherwise)
    return v


def shuffle_from_wire(s: str) -> ShuffleSpec:
    """A saved / reported wire name back to its option (plan views, saved candidates)."""
    if s.startswith("runs:"):
        return Runs(int(s[5:]))
    if s.startswith("block:"):
        b, _, w = s[6:].partition(",")
        return Blocks(int(b), int(w) if w else None)
    return Shuffle(s)


class RulePolicy(Option):
    """What a batch rule does with uses a window cannot place: CARRY them to later batches, RELAX the rule
    for them, or STRICT (drop them)."""
    CARRY = "carry"
    RELAX = "relax"
    STRICT = "strict"


class Multi(Option):
    """Balance over tags (several groups per sample): RAREST (the sample's rarest tag) or SUM (summed over
    its tags: mmdet3d CBGS)."""
    RAREST = "rarest"
    SUM = "sum"


class SourceKind(Option):
    """Dataset.kind: LANCE (an ingested Lance dataset), FOLDER (a plain folder of videos); Pack: PACK."""
    LANCE = "lance"
    FOLDER = "folder"
    PACK = "pack"


# --- image lane


class Crop(Option):
    """Pipeline.image(crop=): see Pipeline.image."""
    RANDOM_RESIZED = "random_resized"
    CENTER = "center"
    COVER = "cover"
    NONE = "none"
    SHORT_EDGE = "short_edge"


class Resize(Option):
    """Pipeline.image(resize=): GPU (a kernel resizes on the lane stream) or CPU (decode threads resize)."""
    GPU = "gpu"
    CPU = "cpu"


class ImageFormat(Option):
    """Pipeline.image(format=): AUTO (JPEG or PNG per image) or FBZC (every image an FBZC blob)."""
    AUTO = "auto"
    FBZC = "fbzc"


class Decompress(Option):
    """Where FBZC images / volume chunks decompress: GPU (nvCOMP), CPU, or AUTO (GPU when nvCOMP is
    installed)."""
    AUTO = "auto"
    GPU = "gpu"
    CPU = "cpu"


class Jpeg(Option):
    """Pipeline.image(jpeg=): CPU, GPU (nvJPEG per image) or HARDWARE (batched nvJPEG: the GPU's JPEG engine
    for a fixed jpeg_share of the items)."""
    CPU = "cpu"
    GPU = "gpu"
    HARDWARE = "hardware"


class Interpolation(Option):
    """BILINEAR (forebay's footprint-averaged bilinear) or BICUBIC (PIL / torchvision antialiased)."""
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"


# --- video lane


class Align(Option):
    """Pipeline.video(align=): RANDOM (start anywhere) or KEYFRAME (start on a keyframe)."""
    RANDOM = "random"
    KEYFRAME = "keyframe"


class Short(Option):
    """Pipeline.video(short=): videos shorter than the clip are PADded with their last frame or SKIPped."""
    PAD = "pad"
    SKIP = "skip"


class VideoDecode(Option):
    """Pipeline.video(decode=): NVDEC, CPU (libavcodec) or HYBRID (both take clips from one queue)."""
    NVDEC = "nvdec"
    CPU = "cpu"
    HYBRID = "hybrid"


class Fit(Option):
    """Pipeline.video(fit=): SQUASH (stretched) or CONTAIN (aspect kept, padded)."""
    SQUASH = "squash"
    CONTAIN = "contain"


class VideoCrop(Option):
    """Pipeline.video(crop=): UNITS (the UnitTable's boxes); else None or a box per video."""
    UNITS = "units"


class VideoOutput(Option):
    """VideoDecoder(output=): RGB (H, W, 3), RGB_PLANAR (3, H, W) or NV12."""
    RGB = "rgb"
    RGB_PLANAR = "rgb_planar"
    NV12 = "nv12"


# --- python / tensor stages


class OnError(Option):
    """Pipeline.python(on_error=): RAISE, or REPLACE a failing sample with another of its batch."""
    RAISE = "raise"
    REPLACE = "replace"


class Blobs(Option):
    """Pipeline.python(blobs=): VIEW (zero-copy read-only views) or BYTES (copies)."""
    VIEW = "view"
    BYTES = "bytes"


class DType(Option):
    """Element types (tensor columns, kernel outputs and variants). Parameters taking a dtype also accept
    NumPy / torch / JAX dtypes."""
    BOOL = "bool"
    UINT8 = "uint8"
    INT8 = "int8"
    UINT16 = "uint16"
    INT16 = "int16"
    UINT32 = "uint32"
    INT32 = "int32"
    UINT64 = "uint64"
    INT64 = "int64"
    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"
    FLOAT32 = "float32"
    FLOAT64 = "float64"


#: A dtype argument: a fb.DType, or a NumPy / torch / JAX / ml_dtypes dtype (Any: forebay never imports the
#: array libraries to type them; dtype_of checks it at run time).
DTypeArg: TypeAlias = Any


def dtype_of(d: DTypeArg, where: str) -> DType:
    """A forebay DType, or a NumPy / torch / JAX / ml_dtypes dtype, as a DType (strings raise)."""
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
    """encode_blob(filter=): RGB8 (uint8 [H, W, 3] images), SHUFFLE (bytes grouped by element: multi-byte
    dtypes) or NONE."""
    RGB8 = "rgb8"
    SHUFFLE = "shuffle"
    NONE = "none"


# --- augmentation


class Dist(Option):
    """How an augment draws its parameters: UNIFORM or NORMAL."""
    UNIFORM = "uniform"
    NORMAL = "normal"


class EraseMode(Option):
    """RandomErasing(mode=): CONST (`value`), RAND (one N(0, 1) colour per box) or PIXEL (N(0, 1) per pixel)."""
    CONST = "const"
    RAND = "rand"
    PIXEL = "pixel"


class MixupMode(Option):
    """Mixup(mode=): BATCH (one draw per batch), PAIR (per mirrored pair) or ELEM (per sample)."""
    BATCH = "batch"
    PAIR = "pair"
    ELEM = "elem"


class Coords(Option):
    """Point coordinates: INDEX (an integer is a pixel centre) or CONTINUOUS (pixel centres at +0.5)."""
    INDEX = "index"
    CONTINUOUS = "continuous"


# --- column kinds


class Codec(Option):
    """How a column's bytes decode (fb.Kind.codec; fb.bake.Image codecs; VideoDecoder)."""
    OPAQUE = "opaque"
    #: Image bytes whose format is detected per image (JPEG or PNG).
    AUTO = "auto"
    JPEG = "jpeg"
    PNG = "png"
    WEBP = "webp"
    AVIF = "avif"
    FBZC = "fbzc"
    RAW = "raw"
    NPY = "npy"
    H264 = "h264"
    HEVC = "hevc"
    FLAC = "flac"
    WAV = "wav"
    AAC = "aac"
    UTF8 = "utf8"
    #: Byte-shuffled zstd (image-clip extras: e.g. float32 optical flow).
    SHUFFLE_ZSTD = "shuffle-zstd"


class Role(Option):
    """How a column behaves under joint geometric transforms (fb.Kind.role; geometric targets)."""
    IMAGE = "image"
    MASK = "mask"
    VECTOR_FIELD = "vector_field"
    DEPTH = "depth"
    POINTS = "points"
    POINTS_INDEX = "points_index"
    BOXES = "boxes"
    INTRINSICS = "intrinsics"
    NONE = "none"


# --- bakes


class BakeOrder(Option):
    """fb.bake(order=): STORAGE or PLAN order (or a Pipeline: its read order)."""
    STORAGE = "storage"
    PLAN = "plan"


class BakeStore(Option):
    """bake_for(store=): COMPACT (FBZC / JPEG at the lane's sizes) or OUTPUT (deterministic lanes' outputs)."""
    COMPACT = "compact"
    OUTPUT = "output"


class Reads(Option):
    """baked_pipeline(reads=): ITEMS, whole BLOCKS (a window plan, reuse 1), or AUTO (object storage: blocks;
    local: whichever measures faster here)."""
    AUTO = "auto"
    ITEMS = "items"
    BLOCKS = "blocks"


class Gop(Option):
    """fb.Video(gop=): AUTO (one GOP for the dataset: choose_gop) or PER_VIDEO (choose_per_video); else seconds
    or {source row: seconds}."""
    AUTO = "auto"
    PER_VIDEO = "per-video"


class Encoder(Option):
    """fb.Video(encoder=): X264 (libx264, CPU) or NVENC (GPU)."""
    X264 = "x264"
    NVENC = "nvenc"


class X264Preset(Option):
    """fb.Video(preset=): libx264's speed / size trade-off, fastest (largest) to slowest (smallest)."""
    ULTRAFAST = "ultrafast"
    SUPERFAST = "superfast"
    VERYFAST = "veryfast"
    FASTER = "faster"
    FAST = "fast"
    MEDIUM = "medium"
    SLOW = "slow"
    SLOWER = "slower"
    VERYSLOW = "veryslow"


# --- annotations


class AttrKind(Option):
    """An attribute's kind (Attributes.kinds): CATEGORY (int codes with names), NUMERIC (float64) or TAGS
    (several category codes per row). Annotations declare one with fb.Category() / Numeric() / Tags()."""
    CATEGORY = "category"
    NUMERIC = "numeric"
    TAGS = "tags"


class Match(Option):
    """Annotations.from_table(match=): EXACT row keys or BASENAME (file names)."""
    EXACT = "exact"
    BASENAME = "basename"


# --- reports


class Lane(Option):
    """What a plan view describes (PlanView.kind): the pipeline's lane."""
    IMAGE = "image"
    VIDEO = "video"
    AUDIO = "audio"
    TENSOR = "tensor"
    PATCHES = "patch"
    ROWS = "rows"


class FindingKind(Option):
    """explain() findings: SPEED (loader throughput), COST (CPU / bytes / setup time) or QUALITY."""
    SPEED = "speed"
    COST = "cost"
    QUALITY = "quality"


class Severity(Option):
    """check() issues: ERROR (the spec cannot do what it says), WARNING (costly or degraded) or INFO."""
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


__all__ = ["Option", "Shuffle", "Runs", "Blocks", "RulePolicy", "Multi", "SourceKind", "Crop", "Resize",
           "ImageFormat", "Decompress", "Jpeg", "Interpolation", "Align", "Short", "VideoDecode", "Fit", "VideoCrop",
           "VideoOutput", "OnError", "Blobs", "DType", "BlobFilter", "Dist", "EraseMode", "MixupMode", "Coords", "Codec", "Role",
           "BakeOrder", "BakeStore", "Reads", "Gop", "Encoder", "X264Preset", "AttrKind", "Match", "Lane", "FindingKind", "Severity"]

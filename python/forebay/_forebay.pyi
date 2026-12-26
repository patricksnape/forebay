"""Type stub for forebay's native extension module.

The module is built from python/src/*.rs and crates/forebay-plan (feature "python"). Types follow
the Rust signatures: Vec<T> arguments accept any sequence (Sequence[T]) and come back as list[T];
Rust tuples are Python tuples (arguments must be real tuples); [T; N] arrays accept sequences and
come back as lists. Classes are PyO3 classes: not subclassable, frozen ones read-only."""

import os
from collections.abc import Buffer, Callable, Sequence
from typing import Any, ClassVar, Literal, Self, TypeAlias, TypedDict, final

from typing_extensions import CapsuleType, disjoint_base

from forebay._typing import DLPack, NDArray

# ---------------------------------------------------------------------------------------------
# Shared shapes.

_Path: TypeAlias = str | os.PathLike[str]
#: A host array as (little-endian bytes, numpy dtype string, shape):
#: np.frombuffer(b, dtype).reshape(shape).
_Arr: TypeAlias = tuple[bytes, str, list[int]]
#: Per-batch values the executors read through the buffer protocol (a NumPy array), or a sequence.
_Ints: TypeAlias = NDArray | Sequence[int]
#: float32 [m, 4], int64 [m], and boxes per image.
_PackedBoxes: TypeAlias = tuple[bytearray, bytearray, list[int]]
_Floats: TypeAlias = NDArray | Sequence[float]
#: A lane's `fields=` column: (name, values as uint8, dtype name, and for a list column
#: (int64 offsets, offsets key, lengths key)).
_FieldArg: TypeAlias = tuple[
    str, NDArray, str, tuple[NDArray, str, str, tuple[int, ...], int | None] | None
]
#: forebay.Tuning.as_kw(): field -> value (None: the default). Must be a dict.
_TuningKw: TypeAlias = dict[str, int | None]
#: A planner's table: column name -> one list per column (element type by column).
_Columns: TypeAlias = dict[str, list[int] | list[float] | list[bool]]
#: PatchPlanner's sample table: as _Columns, plus centre / start as [3] lists per sample.
_PatchColumns: TypeAlias = dict[str, list[int] | list[float] | list[bool] | list[list[int]]]
#: ingest's summary: format / *_codec str; size, width, height, frames, audio_* int; duration_s,
#: fps float; keyframe_times list[float]; audio_decodable bool. Video and audio keys only when the
#: file has those streams.
_IngestValue: TypeAlias = str | int | float | bool | list[float]
#: augment_draws' values: arrays, plus ch / cw (int), fill (r, g, b) and affine (bool).
_DrawValue: TypeAlias = _Arr | int | bool | tuple[float, float, float]

class _VideoFacts(TypedDict):
    source: Literal["manifest", "folder"]
    videos: int
    units: int
    objects: int
    media_bytes: int
    classes: list[str]
    shapes: list[tuple[int, int, int]]
    bucket_videos: list[int]
    remote: bool

# ---------------------------------------------------------------------------------------------
# Module attributes.

__version__: str
HAS_CUDA: bool
#: Registration order (python/src/lib.rs); a build without CUDA lacks the cuda.rs / engine.rs names.
__all__ = [
    "__version__",
    "HAS_CUDA",
    "ingest",
    "audio_seconds",
    "ingest_bytes",
    "prime_blob_table",
    "mosaic_draws",
    "mosaic_tables",
    "DrawOp",
    "MixupMode",
    "MixupSpec",
    "BlockMaskSpec",
    "block_masks",
    "ExprKind",
    "ExprOp",
    "ShapeItem",
    "BindKind",
    "Binding",
    "OutputSpec",
    "Launch",
    "KernelSpec",
    "BoxBlur",
    "Noise",
    "NoiseDist",
    "MosaicSpec",
    "mixup_draws",
    "GeoOp",
    "WarpFlag",
    "Role",
    "Gray",
    "Jitter",
    "Gamma",
    "Blur",
    "Erase",
    "Occlude",
    "Normalize",
    "AugSpec",
    "RaSpec",
    "EraseMode",
    "AugFlag",
    "RaKind",
    "LutOp",
    "RaOp",
    "randaugment_draws",
    "augment_draws",
    "Tokenizer",
    "TextOp",
    "TextOps",
    "OffsetsExec",
    "VideoDecoder",
    "Frame",
    "cuda_compute_capability",
    "cuda_synchronize",
    "cuda_driver_present",
    "cuda_device_count",
    "cuda_probe",
    "nvdec_load_error",
    "store_get",
    "store_put",
    "store_list",
    "store_list_stat",
    "store_size",
    "store_stat",
    "store_delete",
    "store_get_range",
    "penstock_encode",
    "penstock_index",
    "store_list_modified",
    "arrow_decode",
    "arrow_stream",
    "arrow_encode",
    "media_write",
    "sql_query",
    "arrow_text_files",
    "encode_video",
    "encode_frames",
    "encode_pcm",
    "transcode_audio",
    "host_memory",
    "decode_video_frames",
    "draw_keys",
    "substitutes",
    "image_size",
    "npy_header_len",
    "npy_header",
    "size_columns",
    "image_info",
    "CpuPixelNormalize",
    "transcode_image",
    "prime_chat_images",
    "chat_image_differences",
    "encode_image",
    "decode_image",
    "register_triton_kernel",
    "triton_kernel_source",
    "nvtx_enabled",
    "nvtx_push",
    "nvtx_pop",
    "trace_dump",
    "trace_events",
    "trace_start",
    "trace_record",
    "encode_blob",
    "manifest_open",
    "manifest_blob_bytes",
    "manifest_kinds",
    "video_folder_labels",
    "decode_blob",
    "png_to_fbzc",
    "decode_lossless",
    "GpuTensor",
    "HostTensor",
    "EpochOrders",
    "DeviceView",
    "ImageLane",
    "ImagePlanner",
    "AudioPlanner",
    "VideoPlanner",
    "TensorPlanner",
    "TokenLane",
    "TokenPlanner",
    "TokenShardWriter",
    "VideoLane",
    "TensorLane",
    "LoopTimes",
    "log_set_level",
    "log_to_stderr",
    "log_to_file",
    "log_to_python",
    "log_to_nothing",
    "log_report_crashes",
    "log_enabled",
    "log_message",
    "log_flush",
    "log_recent",
    "log_at_exit",
    "log_before_fork",
    "log_after_fork",
    "AudioLane",
    "BoxLane",
    "AugmentExec",
    "DeliveryStage",
    "GeometricExec",
    "KernelExec",
    "CpuAugmentExec",
    "CpuGeometricExec",
    "CpuPool",
    "CpuMixupExec",
    "CpuMosaicExec",
    "CpuHeatmapExec",
    "quiesce",
    "set_debug",
    "FailureLog",
    "StepLost",
    "ReadStopped",
    "cache_domain_cpus",
    "inject_failures",
    "PatchPlanner",
    "RowSource",
    "Blob",
    "FieldGather",
    "JoinFeed",
    "Join",
    "WindowPlan",
    "TokenPlan",
    "MediaPlanner",
    "MediaFeed",
    "SetPlanner",
    "build_pack",
    "decoders",
    "decoder_outputs",
    "Column",
    "DecodeLane",
    "Solarize",
]

# ---------------------------------------------------------------------------------------------
# Media indexing (index.rs).

def ingest(path: _Path) -> tuple[bytes, dict[str, _IngestValue]]: ...
def audio_seconds(path: _Path) -> float: ...
def ingest_bytes(data: bytes) -> tuple[bytes, dict[str, _IngestValue]]: ...

# ---------------------------------------------------------------------------------------------
# Tokenizer (text.rs).

@final
class Tokenizer:
    """A tokenizer.json tokenizer with fixed-length output: `int64 [texts, max_length]`.

    Texts are truncated keeping the post-processor's special tokens, and padded with `pad_id`."""

    def __new__(
        cls, json: str, *, max_length: int, pad_id: int = ..., threads: int = ...
    ) -> Self: ...
    def encode(self, texts: Sequence[str]) -> _Arr: ...

@final
class OffsetsExec:
    """Fields(rows=)' gather (in place over the values) and, for GPU batches, its upload."""

    def __new__(
        cls,
        values: NDArray,
        row: Sequence[int],
        row_bytes: int,
        dtype: str | None,
        deltas: Sequence[int],
        start: NDArray,
        end: NDArray,
    ) -> Self: ...
    def host(self, anchors: NDArray) -> tuple[bytearray, bytearray]: ...
    def device(self, anchors: NDArray, device: int) -> tuple[GpuTensor, GpuTensor]: ...

@disjoint_base
class TextOp:
    """A text op (forebay_plan::text), one class per variant."""

    @final
    class Choice(TextOp):
        __match_args__ = ("sep",)
        def __new__(cls, sep: str) -> Self: ...
        @property
        def sep(self) -> str: ...

    @final
    class Longest(TextOp):
        __match_args__ = ("sep",)
        def __new__(cls, sep: str) -> Self: ...
        @property
        def sep(self) -> str: ...

    @final
    class TagShuffle(TextOp):
        __match_args__ = ("sep", "keep")
        def __new__(cls, sep: str, keep: int) -> Self: ...
        @property
        def sep(self) -> str: ...
        @property
        def keep(self) -> int: ...

    @final
    class TagDropout(TextOp):
        __match_args__ = ("p", "sep", "keep")
        def __new__(cls, p: float, sep: str, keep: int) -> Self: ...
        @property
        def p(self) -> float: ...
        @property
        def sep(self) -> str: ...
        @property
        def keep(self) -> int: ...

    @final
    class CaptionDropout(TextOp):
        __match_args__ = ("p", "replacement")
        def __new__(cls, p: float, replacement: str) -> Self: ...
        @property
        def p(self) -> float: ...
        @property
        def replacement(self) -> str: ...

@final
class TextOps:
    """The text stage's ops, applied to a string column's rows in Rust."""

    def __new__(cls, ops: Sequence[TextOp]) -> Self: ...
    def apply(self, text: str, draw: int) -> str: ...
    def take(
        self, offsets: NDArray, data: NDArray, valid: NDArray | None, rows: NDArray, draws: NDArray
    ) -> list[str]: ...

# ---------------------------------------------------------------------------------------------
# Simple enums (forebay-plan): class attributes per variant; int(v) is the discriminant and
# v == int works.

@final
class DrawOp:
    ScaleCrop: ClassVar[DrawOp]
    HFlip: ClassVar[DrawOp]
    VFlip: ClassVar[DrawOp]
    Crop: ClassVar[DrawOp]
    Affine: ClassVar[DrawOp]
    ColorJitter: ClassVar[DrawOp]
    Grayscale: ClassVar[DrawOp]
    Gamma: ClassVar[DrawOp]
    Blur: ClassVar[DrawOp]
    Erase: ClassVar[DrawOp]
    Occlude: ClassVar[DrawOp]
    BoxBlur: ClassVar[DrawOp]
    Noise: ClassVar[DrawOp]
    Solarize: ClassVar[DrawOp]
    Shared: ClassVar[DrawOp]
    BlockMask: ClassVar[DrawOp]
    RandAugment: ClassVar[DrawOp]
    Mixup: ClassVar[DrawOp]
    MixupBeta: ClassVar[DrawOp]
    Mosaic: ClassVar[DrawOp]
    Span: ClassVar[DrawOp]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class EraseMode:
    Const: ClassVar[EraseMode]
    Rand: ClassVar[EraseMode]
    Pixel: ClassVar[EraseMode]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class AugFlag:
    Geom: ClassVar[AugFlag]
    Affine: ClassVar[AugFlag]
    Cj: ClassVar[AugFlag]
    Gray: ClassVar[AugFlag]
    Gamma: ClassVar[AugFlag]
    Norm: ClassVar[AugFlag]
    Erase: ClassVar[AugFlag]
    Epix: ClassVar[AugFlag]
    Noise: ClassVar[AugFlag]
    Bgr: ClassVar[AugFlag]
    Mono: ClassVar[AugFlag]
    Solarize: ClassVar[AugFlag]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class WarpFlag:
    Nearest: ClassVar[WarpFlag]
    Vector: ClassVar[WarpFlag]
    Affine: ClassVar[WarpFlag]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class Role:
    Image: ClassVar[Role]
    Mask: ClassVar[Role]
    Depth: ClassVar[Role]
    VectorField: ClassVar[Role]
    Points: ClassVar[Role]
    PointsIndex: ClassVar[Role]
    Boxes: ClassVar[Role]
    Intrinsics: ClassVar[Role]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class RaKind:
    Skip: ClassVar[RaKind]
    Brightness: ClassVar[RaKind]
    Color: ClassVar[RaKind]
    Contrast: ClassVar[RaKind]
    Sharpness: ClassVar[RaKind]
    Lut: ClassVar[RaKind]
    Geo: ClassVar[RaKind]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class LutOp:
    Identity: ClassVar[LutOp]
    Invert: ClassVar[LutOp]
    Posterize: ClassVar[LutOp]
    Solarize: ClassVar[LutOp]
    SolarizeAdd: ClassVar[LutOp]
    AutoContrast: ClassVar[LutOp]
    Equalize: ClassVar[LutOp]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class RaOp:
    AutoContrast: ClassVar[RaOp]
    Equalize: ClassVar[RaOp]
    Invert: ClassVar[RaOp]
    Rotate: ClassVar[RaOp]
    PosterizeIncreasing: ClassVar[RaOp]
    SolarizeIncreasing: ClassVar[RaOp]
    SolarizeAdd: ClassVar[RaOp]
    ColorIncreasing: ClassVar[RaOp]
    ContrastIncreasing: ClassVar[RaOp]
    BrightnessIncreasing: ClassVar[RaOp]
    SharpnessIncreasing: ClassVar[RaOp]
    ShearX: ClassVar[RaOp]
    ShearY: ClassVar[RaOp]
    TranslateXRel: ClassVar[RaOp]
    TranslateYRel: ClassVar[RaOp]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class NoiseDist:
    Uniform: ClassVar[NoiseDist]
    Normal: ClassVar[NoiseDist]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class MixupMode:
    Batch: ClassVar[MixupMode]
    Pair: ClassVar[MixupMode]
    Elem: ClassVar[MixupMode]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class ExprKind:
    Const: ClassVar[ExprKind]
    Dim: ClassVar[ExprKind]
    Numel: ClassVar[ExprKind]
    Samples: ClassVar[ExprKind]
    Add: ClassVar[ExprKind]
    Sub: ClassVar[ExprKind]
    Mul: ClassVar[ExprKind]
    Div: ClassVar[ExprKind]
    Cdiv: ClassVar[ExprKind]
    Min: ClassVar[ExprKind]
    Max: ClassVar[ExprKind]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

@final
class BindKind:
    Input: ClassVar[BindKind]
    InputRaw: ClassVar[BindKind]
    Output: ClassVar[BindKind]
    Table: ClassVar[BindKind]
    Int32: ClassVar[BindKind]
    Int64: ClassVar[BindKind]
    Float32: ClassVar[BindKind]
    Seed: ClassVar[BindKind]
    Positions: ClassVar[BindKind]
    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    def __int__(self) -> int: ...

# ---------------------------------------------------------------------------------------------
# Geometric ops (forebay-plan GeoOp, a PyO3 complex enum: one subclass per variant).

@disjoint_base
class GeoOp:
    @final
    class ScaleCrop(GeoOp):
        __match_args__ = ("size", "scale", "stretch", "stretch_p", "p", "margin")
        def __new__(
            cls,
            size: tuple[int, int],
            scale: tuple[float, float],
            stretch: float,
            stretch_p: float,
            p: float,
            margin: float,
        ) -> Self: ...
        @property
        def size(self) -> tuple[int, int]: ...
        @property
        def scale(self) -> tuple[float, float]: ...
        @property
        def stretch(self) -> float: ...
        @property
        def stretch_p(self) -> float: ...
        @property
        def p(self) -> float: ...
        @property
        def margin(self) -> float: ...

    @final
    class HFlip(GeoOp):
        __match_args__ = ("p", "pairs")
        def __new__(cls, p: float, pairs: Sequence[tuple[int, int]]) -> Self: ...
        @property
        def p(self) -> float: ...
        @property
        def pairs(self) -> list[tuple[int, int]]: ...

    @final
    class VFlip(GeoOp):
        __match_args__ = ("p",)
        def __new__(cls, p: float) -> Self: ...
        @property
        def p(self) -> float: ...

    @final
    class Affine(GeoOp):
        __match_args__ = (
            "normal",
            "degrees",
            "translate",
            "scale",
            "shear_x",
            "shear_y",
            "fill",
            "p",
        )
        def __new__(
            cls,
            normal: bool,
            degrees: tuple[float, float],
            translate: tuple[float, float],
            scale: tuple[float, float],
            shear_x: tuple[float, float],
            shear_y: tuple[float, float],
            fill: Sequence[float],
            p: float,
        ) -> Self: ...
        @property
        def normal(self) -> bool: ...
        @property
        def degrees(self) -> tuple[float, float]: ...
        @property
        def translate(self) -> tuple[float, float]: ...
        @property
        def scale(self) -> tuple[float, float]: ...
        @property
        def shear_x(self) -> tuple[float, float]: ...
        @property
        def shear_y(self) -> tuple[float, float]: ...
        @property
        def fill(self) -> list[float]: ...
        @property
        def p(self) -> float: ...

    @final
    class RandAugment(GeoOp):
        __match_args__ = ("spec",)
        def __new__(cls, spec: RaSpec) -> Self: ...
        @property
        def spec(self) -> RaSpec: ...

# ---------------------------------------------------------------------------------------------
# Spec structs (forebay-plan spec!): frozen, keyword-only constructor, read-only fields.

@final
class Jitter:
    def __new__(
        cls,
        *,
        brightness: float,
        contrast: float,
        saturation: float,
        hue: float,
        p: float,
        random_order: bool,
        asymmetric: float,
        same_in_sample: float,
    ) -> Self: ...
    @property
    def brightness(self) -> float: ...
    @property
    def contrast(self) -> float: ...
    @property
    def saturation(self) -> float: ...
    @property
    def hue(self) -> float: ...
    @property
    def p(self) -> float: ...
    @property
    def random_order(self) -> bool: ...
    @property
    def asymmetric(self) -> float: ...
    @property
    def same_in_sample(self) -> float: ...

@final
class Gray:
    def __new__(cls, *, p: float, same_in_sample: float) -> Self: ...
    @property
    def p(self) -> float: ...
    @property
    def same_in_sample(self) -> float: ...

@final
class Gamma:
    def __new__(cls, *, gamma: Sequence[tuple[float, float]], p: float) -> Self: ...
    @property
    def gamma(self) -> list[tuple[float, float]]: ...
    @property
    def p(self) -> float: ...

@final
class BoxBlur:
    def __new__(cls, *, size: tuple[float, float], p: float) -> Self: ...
    @property
    def size(self) -> tuple[float, float]: ...
    @property
    def p(self) -> float: ...

@final
class Noise:
    def __new__(cls, *, alpha: tuple[float, float], p: float, dist: NoiseDist) -> Self: ...
    @property
    def alpha(self) -> tuple[float, float]: ...
    @property
    def p(self) -> float: ...
    @property
    def dist(self) -> NoiseDist: ...

@final
class Solarize:
    def __new__(cls, *, threshold: float, p: float) -> Self: ...
    @property
    def threshold(self) -> float: ...
    @property
    def p(self) -> float: ...

@final
class Blur:
    def __new__(cls, *, sigma: tuple[float, float], p: float, kernel_size: int) -> Self: ...
    @property
    def sigma(self) -> tuple[float, float]: ...
    @property
    def p(self) -> float: ...
    @property
    def kernel_size(self) -> int: ...

@final
class Erase:
    def __new__(
        cls,
        *,
        p: float,
        scale: tuple[float, float],
        ratio: tuple[float, float],
        mode: EraseMode,
        value: Sequence[float],
    ) -> Self: ...
    @property
    def p(self) -> float: ...
    @property
    def scale(self) -> tuple[float, float]: ...
    @property
    def ratio(self) -> tuple[float, float]: ...
    @property
    def mode(self) -> EraseMode: ...
    @property
    def value(self) -> list[float]: ...

@final
class Occlude:
    def __new__(
        cls,
        *,
        p: float,
        count: tuple[int, int],
        size: tuple[float, float],
        relative: bool,
        aspect_jitter: float | None,
        centred: bool,
        fill: Sequence[float] | None,
    ) -> Self: ...
    @property
    def p(self) -> float: ...
    @property
    def count(self) -> tuple[int, int]: ...
    @property
    def size(self) -> tuple[float, float]: ...
    @property
    def relative(self) -> bool: ...
    @property
    def aspect_jitter(self) -> float | None: ...
    @property
    def centred(self) -> bool: ...
    @property
    def fill(self) -> list[float] | None: ...

@final
class Normalize:
    def __new__(cls, *, mean: Sequence[float], std: Sequence[float], bgr: bool) -> Self: ...
    @property
    def mean(self) -> list[float]: ...
    @property
    def std(self) -> list[float]: ...
    @property
    def bgr(self) -> bool: ...

@final
class AugSpec:
    def __new__(
        cls,
        *,
        jitter: Jitter | None = ...,
        gray: Gray | None = ...,
        gamma: Gamma | None = ...,
        blur: Blur | None = ...,
        box_blur: BoxBlur | None = ...,
        solarize: Solarize | None = ...,
        noise: Noise | None = ...,
        erase: Erase | None = ...,
        occlude: Occlude | None = ...,
        normalize: Normalize | None = ...,
        mono: bool = ...,
    ) -> Self: ...
    @property
    def jitter(self) -> Jitter | None: ...
    @property
    def gray(self) -> Gray | None: ...
    @property
    def gamma(self) -> Gamma | None: ...
    @property
    def blur(self) -> Blur | None: ...
    @property
    def box_blur(self) -> BoxBlur | None: ...
    @property
    def solarize(self) -> Solarize | None: ...
    @property
    def noise(self) -> Noise | None: ...
    @property
    def erase(self) -> Erase | None: ...
    @property
    def occlude(self) -> Occlude | None: ...
    @property
    def normalize(self) -> Normalize | None: ...
    @property
    def mono(self) -> bool: ...

@final
class RaSpec:
    def __new__(
        cls,
        *,
        ops: Sequence[RaOp],
        n: int,
        m: float,
        mstd: float,
        p: float,
        mmax: float,
        fill: Sequence[int],
        translate_pct: float,
    ) -> Self: ...
    @property
    def ops(self) -> list[RaOp]: ...
    @property
    def n(self) -> int: ...
    @property
    def m(self) -> float: ...
    @property
    def mstd(self) -> float: ...
    @property
    def p(self) -> float: ...
    @property
    def mmax(self) -> float: ...
    @property
    def fill(self) -> list[int]: ...
    @property
    def translate_pct(self) -> float: ...

@final
class BlockMaskSpec:
    def __new__(
        cls,
        *,
        grid: tuple[int, int],
        ratio: tuple[float, float],
        p: float,
        min_patches: int,
        aspect: float,
    ) -> Self: ...
    @property
    def grid(self) -> tuple[int, int]: ...
    @property
    def ratio(self) -> tuple[float, float]: ...
    @property
    def p(self) -> float: ...
    @property
    def min_patches(self) -> int: ...
    @property
    def aspect(self) -> float: ...

@final
class MixupSpec:
    def __new__(
        cls,
        *,
        mixup_alpha: float,
        cutmix_alpha: float,
        cutmix_minmax: tuple[float, float] | None,
        prob: float,
        switch_prob: float,
        mode: MixupMode,
        correct_lam: bool,
        label_smoothing: float,
        num_classes: int,
    ) -> Self: ...
    @property
    def mixup_alpha(self) -> float: ...
    @property
    def cutmix_alpha(self) -> float: ...
    @property
    def cutmix_minmax(self) -> tuple[float, float] | None: ...
    @property
    def prob(self) -> float: ...
    @property
    def switch_prob(self) -> float: ...
    @property
    def mode(self) -> MixupMode: ...
    @property
    def correct_lam(self) -> bool: ...
    @property
    def label_smoothing(self) -> float: ...
    @property
    def num_classes(self) -> int: ...

@final
class MosaicSpec:
    def __new__(
        cls,
        *,
        imgsz: int,
        p: float,
        degrees: float,
        translate: float,
        scale: float,
        shear: float,
        fill: int,
        hsv: tuple[float, float, float] | None,
        fliplr: float,
    ) -> Self: ...
    @property
    def imgsz(self) -> int: ...
    @property
    def p(self) -> float: ...
    @property
    def degrees(self) -> float: ...
    @property
    def translate(self) -> float: ...
    @property
    def scale(self) -> float: ...
    @property
    def shear(self) -> float: ...
    @property
    def fill(self) -> int: ...
    @property
    def hsv(self) -> tuple[float, float, float] | None: ...
    @property
    def fliplr(self) -> float: ...

# Declarative kernel launches (forebay-plan kernel.rs; forebay.kernel.Kernel).

@final
class ExprOp:
    def __new__(cls, *, kind: ExprKind, input: int, axis: int, value: int) -> Self: ...
    @property
    def kind(self) -> ExprKind: ...
    @property
    def input(self) -> int: ...
    @property
    def axis(self) -> int: ...
    @property
    def value(self) -> int: ...

@final
class ShapeItem:
    def __new__(cls, *, expr: Sequence[ExprOp], splat: tuple[int, int, int] | None) -> Self: ...
    @property
    def expr(self) -> list[ExprOp]: ...
    @property
    def splat(self) -> tuple[int, int, int] | None: ...

@final
class Binding:
    def __new__(
        cls, *, kind: BindKind, index: int, expr: Sequence[ExprOp], value: float
    ) -> Self: ...
    @property
    def kind(self) -> BindKind: ...
    @property
    def index(self) -> int: ...
    @property
    def expr(self) -> list[ExprOp]: ...
    @property
    def value(self) -> float: ...

@final
class OutputSpec:
    def __new__(
        cls, *, dtype: str, shape: Sequence[ShapeItem], zero: bool, returned: bool
    ) -> Self: ...
    @property
    def dtype(self) -> str: ...
    @property
    def shape(self) -> list[ShapeItem]: ...
    @property
    def zero(self) -> bool: ...
    @property
    def returned(self) -> bool: ...

@final
class Launch:
    def __new__(
        cls, *, kernel: str, args: Sequence[Binding], grid: Sequence[Sequence[ExprOp]]
    ) -> Self: ...
    @property
    def kernel(self) -> str: ...
    @property
    def args(self) -> list[Binding]: ...
    @property
    def grid(self) -> list[list[ExprOp]]: ...

@final
class KernelSpec:
    def __new__(cls, *, outputs: Sequence[OutputSpec], launches: Sequence[Launch]) -> Self: ...
    @property
    def outputs(self) -> list[OutputSpec]: ...
    @property
    def launches(self) -> list[Launch]: ...

# ---------------------------------------------------------------------------------------------
# Augmentation draws (augment.rs): one call per batch, arrays as _Arr.

def augment_draws(
    geo: Sequence[GeoOp],
    aug: AugSpec | None,
    draws: _Ints,
    h: int,
    w: int,
    column: int = ...,
    rows: int = ...,
) -> dict[str, _DrawValue]: ...
def randaugment_draws(spec: RaSpec, draws: _Ints) -> tuple[_Arr, _Arr]: ...
def mixup_draws(spec: MixupSpec, draws: _Ints, h: int, w: int) -> dict[str, _Arr]: ...

#: (bool [B, patches], int64 [B] masked patches), as bytes.
def block_masks(spec: BlockMaskSpec, draws: _Ints) -> tuple[bytearray, bytearray]: ...
def mosaic_tables(
    spec: MosaicSpec, draws: _Ints, sizes: _Ints, boxes: Sequence[_Floats], cls: Sequence[_Ints]
) -> tuple[dict[str, _Arr], _PackedBoxes]: ...
def prime_blob_table(
    perm: NDArray, cols: Sequence[tuple[NDArray, NDArray, NDArray, int, int, bool]]
) -> dict[str, Any]: ...
def mosaic_draws(spec: MosaicSpec, draws: _Ints) -> dict[str, _Arr]: ...

# ---------------------------------------------------------------------------------------------
# NVDEC decoding and Triton kernels (cuda.rs; their GPU work needs an NVIDIA driver).

@final
class VideoDecoder:
    """Decodes an H.264/HEVC Annex-B bitstream on the GPU (NVDEC)."""

    def __new__(
        cls,
        codec: str = ...,
        output: str = ...,
        size: tuple[int, int] | None = ...,
        device: int = ...,
    ) -> Self: ...
    def feed(self, data: bytes) -> list[Frame]: ...
    def finish(self) -> list[Frame]: ...

@final
class Frame:
    """A decoded frame on the GPU; consume it with `torch.from_dlpack(frame)` (zero-copy, once)."""

    @property
    def shape(self) -> list[int]: ...
    @property
    def pts(self) -> int | None: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(
        self,
        stream: int | None = ...,
        max_version: tuple[int, int] | None = ...,
        dl_device: tuple[int, int] | None = ...,
        copy: bool | None = ...,
    ) -> CapsuleType: ...

def cuda_compute_capability(device: int) -> tuple[int, int]: ...
def cuda_driver_present() -> bool:
    """Return whether an NVIDIA driver (`libcuda.so.1`) can be loaded; no GPU work is done.

    forebay imports without a driver; GPU engines and stages raise `RuntimeError` then."""

class _CudaProbe(TypedDict):
    name: str
    compute_capability: tuple[int, int]
    memory_bytes: int
    nvdec: bool | str
    nvjpeg: str
    nvcomp: bool | str

def cuda_probe(
    device: int, nvjpeg_lib: str | None = ..., nvcomp_lib: str | None = ...
) -> _CudaProbe:
    """Return GPU `device`'s name, compute capability and memory.

    Also whether NVDEC, nvJPEG and nvCOMP load."""

def nvdec_load_error() -> str | None:
    """Return why NVDEC's library (libnvcuvid, from the driver) does not load, or `None`."""

def cuda_device_count() -> int:
    """Return the GPUs visible to this process (after `CUDA_VISIBLE_DEVICES`).

    0 without a driver."""

def cuda_synchronize(device: int) -> None:
    """Wait until all work queued on CUDA device `device` is done.

    Covers the device's primary context and every stream; the GIL is released meanwhile. For callers
    without an array library (`Pipeline.to_dlpack`).

    Args:
        device: The CUDA device ordinal.

    Raises:
        RuntimeError: The device cannot be used or a CUDA error occurred.
    """
    ...

def register_triton_kernel(name: str, cubin: bytes, meta: str) -> None: ...
def triton_kernel_source(name: str) -> Literal["runtime", "baseline"]: ...

# ---------------------------------------------------------------------------------------------
# Lanes, planners and executors (engine.rs).

@final
class GpuTensor:
    """A GPU tensor owned by forebay until handed over once (DLPack, `export` or `reinterpret`).

    Engine batches, executor outputs and decoded frames are GpuTensors. Handing one over makes the
    consumer's stream wait on the tensor's ready event, so no host synchronisation is needed. After
    that the tensor is gone: its other methods raise `RuntimeError("tensor already exported")` and
    its buffer goes back to forebay's pool once the consumer released it.

    Consume it with `torch.from_dlpack(t)`, `jax.dlpack.from_dlpack(t)` or `cupy.from_dlpack(t)`
    (zero-copy), or with `export` for a consumer that wants a raw device pointer.
    """

    @property
    def shape(self) -> list[int]:
        """The dimensions."""
        ...
    @property
    def strides(self) -> list[int] | None:
        """Element strides (`None`: contiguous)."""
        ...
    @property
    def dtype(self) -> str:
        """The dtype's name (`"uint8"`, `"float32"`, `"bfloat16"`, ...)."""
        ...
    @property
    def device(self) -> int:
        """The CUDA device ordinal."""
        ...
    @property
    def ndim(self) -> int:
        """The number of dimensions."""
        ...
    @property
    def nbytes(self) -> int:
        """Bytes from the first element to one past the last the strides reach.

        Equal to the element bytes when contiguous: the size of the host buffer `copy_to_host`
        fills. Raises once the tensor was handed over.
        """
        ...
    def __dlpack_device__(self) -> tuple[int, int]:
        """The DLPack device: `(kDLCUDA, device ordinal)`."""
        ...
    def __dlpack__(
        self,
        stream: int | None = ...,
        max_version: tuple[int, int] | None = ...,
        dl_device: tuple[int, int] | None = ...,
        copy: bool | None = ...,
    ) -> CapsuleType:
        """Export the tensor through DLPack, once.

        Args:
            stream: The consumer's CUDA stream as an int (DLPack's convention: `1` the legacy
                default stream, `2` the per-thread default stream, else a `CUstream` handle). That
                stream is made to wait on the tensor's ready event, so no host synchronisation is
                needed. `None` or `-1`: no stream wait, the consumer synchronises itself.
            max_version: Accepted and ignored.
            dl_device: Accepted and ignored.
            copy: `True` raises `ValueError`: forebay tensors are exported without copying.

        Returns:
            A `"dltensor"` capsule that owns the tensor; the buffer returns to forebay when the
            consumer drops it.

        Raises:
            RuntimeError: The tensor was already exported.
            ValueError: `copy=True`.
        """
        ...
    def export(self, stream: int) -> DeviceView:
        """Hand the tensor to a raw-pointer consumer on CUDA stream `stream`.

        The stream waits until the tensor is ready. Consumes the tensor (like a DLPack export).
        Queue all work on the memory on that same stream: when the view is released, the buffer is
        reused only after the work queued there so far.

        Args:
            stream: `1`: the legacy default stream, `2`: the per-thread default stream, else a
                `CUstream` handle. `0` is ambiguous and rejected.

        Returns:
            A [`DeviceView`][forebay._forebay.DeviceView] holding the memory.

        Raises:
            ValueError: `stream` is `0`, negative or otherwise not a stream.
            RuntimeError: The tensor was already exported.
        """
        ...
    def narrow(self, n: int) -> GpuTensor:
        """The first `n` entries along the leading dimension: a view of the same memory.

        Consumes this tensor and returns the new one (if the call fails with `ValueError`, this
        tensor stays usable).

        Args:
            n: Entries to keep, `0 <= n <= shape[0]`.

        Returns:
            The narrowed tensor.

        Raises:
            ValueError: `n` is out of range or the tensor is 0-dimensional.
        """
        ...
    def reinterpret(self, dtype: str, shape: Sequence[int]) -> GpuTensor:
        """The same bytes as `dtype` with `shape`.

        Only for contiguous tensors, and the byte count must match. Consumes this tensor and returns
        the new one (if the call fails with `ValueError`, this tensor stays usable).

        Args:
            dtype: A dtype name (`"uint8"`, `"bfloat16"`, ...).
            shape: The new dimensions.

        Returns:
            The reinterpreted tensor.

        Raises:
            ValueError: Unknown dtype, non-contiguous tensor or a byte count that differs.
            RuntimeError: The tensor was already exported.
        """
        ...
    def copy_to_host(self, out: Buffer) -> None:
        """Copy the tensor into `out`, after it is ready, and return once the copy is done.

        The copy is queued on the tensor's own stream (never the default stream) and the GIL is
        released meanwhile. Consumes the tensor: its buffer goes back to forebay.

        Args:
            out: A writable, C-contiguous buffer of exactly `nbytes` bytes, e.g. a NumPy array.

        Raises:
            ValueError: `out` is read-only or not C-contiguous.
            RuntimeError: The tensor was already exported.
        """
        ...

@final
class EpochOrders:
    """Each epoch's units of a plan with an explicit order (built by `forebay.Order`).

    `f(epoch)` returns the epoch's unit ids as little-endian uint64 bytes; epochs are cached.
    """
    def __new__(cls, f: Callable[[int], bytes]) -> Self: ...
    def prefetch(self, e: int) -> int:
        """Compute and cache epoch `e`'s order; return its length."""

@final
class HostTensor:
    """A host tensor owned by forebay: a CPU image engine's batch, in the engine's own memory.

    Mirrors [`GpuTensor`][forebay._forebay.GpuTensor] for batches made without CUDA. Use it
    zero-copy:

    - `np.asarray(t)` / `memoryview(t)` (the buffer protocol) view the memory in place, writable;
      the tensor stays usable and the memory stays alive while any view is.
    - `torch.from_dlpack(t)`, `np.from_dlpack(t)`, `jax.dlpack.from_dlpack(t)` (DLPack, kDLCPU) hand
      it over once: its other methods then raise `RuntimeError("tensor already exported")`.

    The memory goes back to the engine (for a later batch) once the tensor, its views and the DLPack
    consumer's array are all gone; a training loop holding every batch makes the engine wait.
    """

    @property
    def shape(self) -> list[int]:
        """The dimensions."""
        ...
    @property
    def strides(self) -> list[int] | None:
        """Element strides (`None`: contiguous)."""
        ...
    @property
    def dtype(self) -> str:
        """The dtype's name (`"uint8"`, `"float32"`, `"bfloat16"`, ...)."""
        ...
    @property
    def device(self) -> int:
        """`-1`: host memory (a `GpuTensor`'s is its CUDA ordinal)."""
        ...
    @property
    def ndim(self) -> int:
        """The number of dimensions."""
        ...
    @property
    def nbytes(self) -> int:
        """Bytes from the first element to one past the last the strides reach.

        Equal to the element bytes when contiguous: the size of the buffer `copy_to_host` fills.
        Raises once the tensor was handed over.
        """
        ...
    def __dlpack_device__(self) -> tuple[int, int]:
        """The DLPack device: `(kDLCPU, 0)`."""
        ...
    def __dlpack__(
        self,
        stream: int | None = ...,
        max_version: tuple[int, int] | None = ...,
        dl_device: tuple[int, int] | None = ...,
        copy: bool | None = ...,
    ) -> CapsuleType:
        """Export the tensor through DLPack, once.

        Args:
            stream: `None` or `-1` (host memory has no stream); anything else raises `ValueError`.
            max_version: Accepted and ignored (a legacy `"dltensor"` capsule is returned).
            dl_device: `None` or a kDLCPU device; another device raises `ValueError`.
            copy: `True` raises `ValueError`: forebay tensors are exported without copying.

        Returns:
            A `"dltensor"` capsule that owns the tensor; the memory returns to the engine when the
            consumer drops it.

        Raises:
            RuntimeError: The tensor was already exported, or a buffer-protocol view of it is alive.
            ValueError: `stream`, `dl_device` or `copy` as above.
        """
        ...
    def __buffer__(self, flags: int, /) -> memoryview:
        """The buffer protocol: a writable view of the tensor in place (`np.asarray(t)`).

        Raises:
            BufferError: The tensor was handed over, or it is `bfloat16` (no buffer format: use
                DLPack).
        """
        ...
    def __release_buffer__(self, buffer: memoryview, /) -> None:
        """End a buffer-protocol view."""
        ...
    def __array__(self, dtype: object = ..., copy: bool | None = ...) -> NDArray:
        """NumPy's fallback: the buffer-protocol view, or why there is none.

        Raises:
            RuntimeError: The tensor was handed over.
            ValueError: It is `bfloat16` (no NumPy dtype).
        """
        ...
    def narrow(self, n: int) -> HostTensor:
        """The first `n` entries along the leading dimension: a view of the same memory.

        Consumes this tensor and returns the new one (if the call fails with `ValueError`, this
        tensor stays usable).

        Args:
            n: Entries to keep, `0 <= n <= shape[0]`.

        Returns:
            The narrowed tensor.

        Raises:
            ValueError: `n` is out of range or the tensor is 0-dimensional.
        """
        ...
    def reinterpret(self, dtype: str, shape: Sequence[int]) -> HostTensor:
        """The same bytes as `dtype` with `shape`.

        Only for contiguous tensors, and the byte count must match. Consumes this tensor and returns
        the new one (if the call fails with `ValueError`, this tensor stays usable).

        Args:
            dtype: A dtype name (`"uint8"`, `"bfloat16"`, ...).
            shape: The new dimensions.

        Returns:
            The reinterpreted tensor.

        Raises:
            ValueError: Unknown dtype, non-contiguous tensor or a byte count that differs.
            RuntimeError: The tensor was already exported, or a buffer-protocol view of it is alive.
        """
        ...
    def copy_to_host(self, out: Buffer) -> None:
        """Copy the tensor into `out`. Consumes the tensor: its memory goes back to the engine.

        Args:
            out: A writable, C-contiguous buffer of exactly `nbytes` bytes, e.g. a NumPy array.

        Raises:
            ValueError: `out` is read-only or not C-contiguous.
            RuntimeError: The tensor was already exported, or a buffer-protocol view of it is alive.
        """
        ...

@final
class DeviceView:
    """A forebay tensor exported to a raw-pointer consumer (`GpuTensor.export`).

    The memory at `ptr` stays valid until `release()` (or the end of a `with` block, or garbage
    collection). The export stream waits for the tensor to be ready; queue all work on that stream:
    on release the buffer is reused only after the work queued there so far. Also a
    `__cuda_array_interface__` (v3) producer, so Numba, CuPy and PyCUDA take it directly.

    ```python
    with t.export(stream) as view:
        launch(view.ptr, view.shape, stream=stream)
    ```
    """

    @property
    def shape(self) -> list[int]:
        """The dimensions."""
        ...
    @property
    def strides(self) -> list[int] | None:
        """Element strides (`None`: contiguous)."""
        ...
    @property
    def dtype(self) -> str:
        """The dtype's name (`"uint8"`, `"float32"`, `"bfloat16"`, ...)."""
        ...
    @property
    def device(self) -> int:
        """The CUDA device ordinal."""
        ...
    @property
    def nbytes(self) -> int:
        """Bytes from the first element to one past the last."""
        ...
    @property
    def stream(self) -> int:
        """The stream given to `GpuTensor.export`."""
        ...
    @property
    def ptr(self) -> int:
        """The device address of the first element (raises `RuntimeError` once released)."""
        ...
    @property
    def released(self) -> bool:
        """Whether the memory was given back to forebay."""
        ...
    def release(self) -> None:
        """Give the memory back to forebay, after the work queued on the export stream so far.

        Idempotent.
        """
        ...
    def __enter__(self) -> DeviceView:
        """Return the view itself."""
        ...
    def __exit__(self, *_exc: object) -> bool:
        """Release the memory; exceptions propagate."""
        ...
    @property
    def __cuda_array_interface__(self) -> dict[str, object]:
        """CUDA Array Interface v3 (Numba, CuPy, PyCUDA).

        Strides are in bytes; `stream` is the export stream (a consumer on another stream
        synchronises with it). Raises `ValueError` for bfloat16 (no typestr: use DLPack through
        `GpuTensor.__dlpack__`) and `RuntimeError` once released.
        """
        ...

#: A batch's failed examples: those replaced, as (slot, source slot) pairs, and the slots delivered
#: zeroed with their planned identity.
_Settled: TypeAlias = tuple[list[tuple[int, int]], list[int]]
#: ImageLane.next: (step, images, positions, (rows, failures, crops (float32 x, y, w, h per image,
#: as bytes), flips (one byte per image; empty when not drawn), extra, units, epochs, valid items),
#: [(field, tensor)], short-edge (height, width) per item (empty otherwise), failed examples
#: (`_Settled`)), each further output's (images, crops, flips); positions, rows, units, epochs and
#: sizes as int64 buffers.
_NextBatch: TypeAlias = tuple[
    int,
    GpuTensor | HostTensor,
    bytearray,
    tuple[
        bytearray,
        int,
        bytes,
        bytes,
        GpuTensor | HostTensor | None,
        bytearray,
        bytearray,
        int,
    ],
    list[tuple[str, GpuTensor | HostTensor]],
    bytearray,
    _Settled,
    bytearray | None,
    list[tuple[str, bytearray, list[int]]],
    list[tuple[GpuTensor | HostTensor, bytes, bytes]],
]
#: A further output of an image engine: its name, size, scale, ratio, flip, crop (mode, resize,
#: letterbox), interpolation and draw salt.
_ImageOutput: TypeAlias = tuple[
    str,
    tuple[int, int],
    tuple[float, float],
    tuple[float, float],
    bool,
    tuple[str, list[int] | None, bool],
    str,
    int,
]
#: VideoLane.next: (step, frames, audio, rows, positions, starts, (failures, failed examples
#: (`_Settled`), bucket, short, frame index, crop rects, units, feature windows and their rows,
#: epochs, real clips), [(field, tensor)]); per-clip values as little-endian buffers (int64; starts
#: float64, crops float32).
_NextClips: TypeAlias = tuple[
    int,
    GpuTensor | HostTensor,
    GpuTensor | HostTensor | None,
    bytearray,
    bytearray,
    bytearray,
    tuple[
        int,
        _Settled,
        int,
        int,
        bytearray,
        bytearray,
        bytearray,
        list[tuple[GpuTensor | HostTensor, bytearray]],
        bytearray,
        int,
    ],
    list[tuple[str, GpuTensor | HostTensor]],
]
#: TensorLane.next: (step, [(name, tensor)], rows, positions, failures, epochs, real items, [(field,
#: tensor)], per tensor column its items' rows (ragged columns; empty otherwise), failed examples
#: (`_Settled`)); rows, positions, epochs and lengths as int64 buffers.
_NextTensors: TypeAlias = tuple[
    int,
    list[tuple[str, GpuTensor | HostTensor]],
    bytearray,
    bytearray,
    int,
    bytearray,
    int,
    list[tuple[str, GpuTensor | HostTensor]],
    list[bytearray],
    _Settled,
    bytearray | None,
]
#: AudioLane.next: (step, audio [B, C, T], (lengths, starts), rows, positions, bucket, failures,
#: epochs, real items, [(field, tensor)], failed examples (`_Settled`)); lengths, starts, rows,
#: positions and epochs as int64 buffers.
#: A mixture's groups, as the engines take them: (each unit's group, -1 for none; each unit's
#: expected uses; later phases as (first step, the groups' shares); the spread; samples per block).
_Mixture: TypeAlias = tuple[
    Sequence[int] | NDArray,
    Sequence[float] | NDArray,
    Sequence[tuple[int, Sequence[float]]],
    str,
    int,
]
_NextAudio: TypeAlias = tuple[
    int,
    GpuTensor | HostTensor,
    tuple[bytearray, bytearray],
    bytearray,
    bytearray,
    int,
    int,
    bytearray,
    int,
    list[tuple[str, GpuTensor | HostTensor]],
    _Settled,
]
#: BoxLane.next: (step, [each array's tensor], (rows, positions, epochs, draws), (origins (B x
#: axes), classes, centres (B x 3)), failures, real items, (replaced (slot, source slot) pairs,
#: slots delivered padded), [(field, tensor)]); the per-item values as int64 buffers.
_NextBoxes: TypeAlias = tuple[
    int,
    list[GpuTensor | HostTensor],
    tuple[bytearray, bytearray, bytearray, bytearray],
    tuple[bytearray, bytearray, bytearray],
    int,
    int,
    tuple[list[tuple[int, int]], list[int]],
    list[tuple[str, GpuTensor | HostTensor]],
]
#: PatchPlanner.volume: (dtype, channels, (D, H, W), chunk, voxels per label value 1..K).
_VolumeInfo: TypeAlias = tuple[str, int, tuple[int, int, int], tuple[int, int, int], list[int]]

@final
class DeliveryStage:
    """A stage a delivery thread runs (`ImageLane.deliver`, `Join.deliver`).

    A column is (its engine's part, None: a stage's output; its name there, None: the images)."""

    @staticmethod
    def augment(
        exec: AugmentExec,
        images: list[tuple[tuple[int | None, str | None], bool]],
        followers: tuple[GeometricExec, list[tuple[Role, tuple[int | None, str | None]]]]
        | None = None,
        salt: int = ...,
    ) -> DeliveryStage: ...
    @staticmethod
    def follow_crops(
        exec: GeometricExec,
        images: tuple[int | None, str | None],
        masks: list[tuple[str, tuple[int | None, str | None]]],
        targets: list[tuple[Role, tuple[int | None, str | None]]],
        host: list[tuple[int | None, str | None]],
    ) -> DeliveryStage: ...
    #: images: (column, draw salt, the masks' key, their counts' key).
    @staticmethod
    def block_masks(
        spec: BlockMaskSpec, images: list[tuple[tuple[int | None, str | None], int, str, str]]
    ) -> DeliveryStage: ...
    @staticmethod
    def mixup(
        exec: KernelExec,
        spec: MixupSpec,
        images: tuple[int | None, str | None],
        label: tuple[int | None, str | None],
        target: str,
    ) -> DeliveryStage: ...
    #: boxes, carried: a padded list column's rows and lengths.
    @staticmethod
    def mosaic(
        exec: KernelExec,
        spec: MosaicSpec,
        images: tuple[int | None, str | None],
        boxes: tuple[tuple[int | None, str | None], tuple[int | None, str | None]],
        carried: list[
            tuple[str, tuple[tuple[int | None, str | None], tuple[int | None, str | None]]]
        ],
        kept: str | None,
    ) -> DeliveryStage: ...
    #: inputs: a column, or a table's (bytes, dtype, shape).
    @staticmethod
    def kernels(
        exec: KernelExec,
        inputs: list[tuple[int | None, str | None] | tuple[bytes, str, list[int]]],
        outputs: list[tuple[int | None, str | None]],
        name: str,
    ) -> DeliveryStage: ...

@final
class ImageLane:
    def __new__(
        cls,
        source: str,
        batch: int,
        size: tuple[int, int] = ...,
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        scale: tuple[float, float] = ...,
        ratio: tuple[float, float] = ...,
        flip: bool = ...,
        dct_scaling: bool = ...,
        threads: int = ...,
        lookahead: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        kind: str = ...,
        resize: str = ...,
        clip_frames: int = ...,
        clip_units: Sequence[tuple[int, int, Sequence[float]]] | None = ...,
        clip_jitter: tuple[float, float] = ...,
        clip_extra: tuple[str, int, str, int] | None = ...,
        staging_mb: int = ...,
        clip_extra_rows: Sequence[int] | None = ...,
        format: str = ...,
        gpu_decompress: bool = ...,
        nvcomp_lib: _Path | None = ...,
        merge_batches: int = ...,
        window_reuse: int = ...,
        window_pool_mb: int = ...,
        window_block_mb: int = ...,
        rule: str = ...,
        rule_policy: str = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        groups: Sequence[int] | None = ...,
        gpu_pool_mb: int = ...,
        crop_mode: str = ...,
        crop_resize: Sequence[int] | None = ...,
        letterbox: bool = ...,
        buckets: Sequence[tuple[int, int]] | None = ...,
        sample_buckets: Sequence[int] | None = ...,
        blob: str = ...,
        tuning: _TuningKw | None = ...,
        window_columns: Sequence[str] | None = ...,
        window_plan: WindowPlan | None = ...,
        jpeg_decode: str = ...,
        jpeg_share: float = ...,
        nvjpeg_lib: _Path | None = ...,
        short_edge: tuple[Sequence[int], int, int] | None = ...,
        item_sizes: Sequence[tuple[int, int]] | None = ...,
        interpolation: str = ...,
        fields: Sequence[_FieldArg] | None = ...,
        pixels: tuple[int, str, bool] | None = ...,
        jpeg2000: str = ...,
        nvjpeg2k_lib: str | None = ...,
        tiff: str = ...,
        nvtiff_lib: str | None = ...,
        pool_sizes: Sequence[tuple[int, int]] | None = ...,
        on_failure: str = ...,
        report_failures: bool = ...,
        failure_log: FailureLog | None = ...,
        feed: JoinFeed | None = ...,
        media: MediaFeed | None = ...,
        draw_salt: int = ...,
        more: Sequence[_ImageOutput] = ...,
        sets: SetPlanner | None = ...,
        points: Any = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def read_plan(
        self, steps: int, shuffle: str | None = ..., gap: int | None = ..., window: int = ...
    ) -> dict[str, int]: ...
    def step(self) -> int: ...
    def counters(self) -> dict[str, int]: ...
    #: (float32 [n x 4] crop bytes, uint8 [n] flip bytes).
    #: output: 0 for the first, then `more`'s.
    def item_crops(
        self, out: tuple[int, int], widths: _Ints, heights: _Ints, draws: _Ints, output: int
    ) -> tuple[bytes, bytes]: ...
    def deliver(
        self,
        stages: list[DeliveryStage],
        *,
        draws: str,
        seed: int,
        trim: bool,
        depth: int,
        most: int = ...,
    ) -> None: ...
    #: Each delivery stage's (name, host time in ns, batches).
    def stage_times(self) -> list[tuple[str, int, int]]: ...
    def next(self) -> _NextBatch: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...

@final
class WindowPlan:
    """A window plan built once for a pipeline.

    Every planner and engine of the pipeline reads it (`window_plan=`)."""

    @property
    def units(self) -> int: ...
    @property
    def block_bytes(self) -> list[int]: ...
    def same(self, other: WindowPlan) -> bool: ...

@final
class ImagePlanner:
    """What an image engine will read, without reading or a GPU (same arguments as `ImageLane`)."""

    @property
    def window_plan(self) -> WindowPlan | None: ...
    def __new__(
        cls,
        source: str,
        batch: int,
        size: tuple[int, int] = ...,
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        scale: tuple[float, float] = ...,
        ratio: tuple[float, float] = ...,
        flip: bool = ...,
        dct_scaling: bool = ...,
        threads: int = ...,
        lookahead: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        kind: str = ...,
        resize: str = ...,
        clip_frames: int = ...,
        clip_units: Sequence[tuple[int, int, Sequence[float]]] | None = ...,
        clip_jitter: tuple[float, float] = ...,
        clip_extra: tuple[str, int, str, int] | None = ...,
        staging_mb: int = ...,
        clip_extra_rows: Sequence[int] | None = ...,
        format: str = ...,
        gpu_decompress: bool = ...,
        nvcomp_lib: _Path | None = ...,
        merge_batches: int = ...,
        window_reuse: int = ...,
        window_pool_mb: int = ...,
        window_block_mb: int = ...,
        rule: str = ...,
        rule_policy: str = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        groups: Sequence[int] | None = ...,
        blob: str = ...,
        tuning: _TuningKw | None = ...,
        window_columns: Sequence[str] | None = ...,
        window_plan: WindowPlan | None = ...,
        gpu_pool_mb: int = ...,
        pool_sizes: Sequence[tuple[int, int]] | None = ...,
        pixels: tuple[int, str, bool] | None = ...,
        draw_salt: int = ...,
        more: Sequence[_ImageOutput] = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    def valid(self, step: int) -> int: ...
    def epochs_of(self, positions: Sequence[int]) -> list[int]: ...
    #: (samples, steps) column tables.
    def first_use_order(self, n: int, start: int, end: int, chunk: int) -> bytearray: ...
    def tables(
        self, steps: int, start: int | None = ..., shuffle: str | None = ...
    ) -> tuple[_Columns, _Columns]: ...
    def read_plan(
        self, steps: int, shuffle: str | None = ..., gap: int | None = ..., window: int = ...
    ) -> dict[str, int]: ...
    def footprint(self) -> list[dict[str, Any]]:
        """What the engine holds while it runs: one dict per allocation.

        Keys: `what`, `place`, `bytes`, `up_front`, `knob`."""
        ...

    def row_positions(self, row: int, epochs: list[int]) -> list[tuple[int, int]] | None:
        """The plan positions of dataset row `row` in `epochs`, as (epoch, position).

        None when the engine makes its batches its own way."""
        ...

@final
class VideoPlanner:
    """What a video engine will read and decode, without a GPU.

    It takes the same arguments as `VideoLane`; resolve reads the media indexes."""

    def __new__(
        cls,
        uri: str,
        batch: int,
        frames: int,
        stride: int | None = ...,
        fps: float | None = ...,
        size: tuple[int, int] = ...,
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        sessions: int = ...,
        lookahead: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        arena_mb: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        manifest: str | None = ...,
        audio_rate: int | None = ...,
        audio_channels: int = ...,
        audio_seconds: float | None = ...,
        feats: Sequence[tuple[str, float | None, int, str, Sequence[int]]] = ...,
        source: str = ...,
        align: str = ...,
        short: str = ...,
        segments: tuple[float, float, float] | None = ...,
        table: tuple[Sequence[int], Sequence[float], Sequence[float]] | None = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        buckets: Sequence[tuple[int, int, int]] | None = ...,
        sample_buckets: Sequence[int] | None = ...,
        index_cache: bool = ...,
        index_builders: int = ...,
        cpu_decoders: int = ...,
        crops: Sequence[Sequence[float]] | None = ...,
        crops_per_unit: bool = ...,
        crop_jitter: tuple[float, float] = ...,
        fit: str = ...,
        pad: tuple[int, int, int] | None = ...,
        window_reuse: int = ...,
        window_pool_mb: int = ...,
        window_block_mb: int = ...,
        rule: str = ...,
        rule_policy: str = ...,
        groups: Sequence[int] | None = ...,
        offsets: Sequence[float] | None = ...,
        spread: float | None = ...,
        whole: bool = ...,
        tuning: _TuningKw | None = ...,
        gpu_pool_mb: int = ...,
        unit_clamp: Sequence[tuple[float, float]] | None = ...,
        blob: str = ...,
        clock: str | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    def valid(self, step: int) -> int: ...
    def epochs_of(self, positions: Sequence[int]) -> list[int]: ...
    def first_use_order(self, n: int, start: int, end: int, chunk: int) -> bytearray: ...
    def tables(
        self,
        steps: int,
        start: int | None = ...,
        resolve: bool = ...,
        shuffle: str | None = ...,
        media_sample: int = ...,
    ) -> tuple[_Columns, _Columns]: ...
    def footprint(self) -> list[dict[str, Any]]:
        """What the engine holds while it runs: one dict per allocation.

        Keys: `what`, `place`, `bytes`, `up_front`, `knob`."""
        ...

    def row_positions(self, row: int, epochs: list[int]) -> list[tuple[int, int]] | None:
        """The plan positions of dataset row `row` in `epochs`, as (epoch, position).

        None when the engine makes its batches its own way."""
        ...

@final
class VideoLane:
    def __new__(
        cls,
        uri: str,
        batch: int,
        frames: int,
        stride: int | None = ...,
        fps: float | None = ...,
        size: tuple[int, int] = ...,
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        sessions: int = ...,
        lookahead: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        arena_mb: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        manifest: str | None = ...,
        audio_rate: int | None = ...,
        audio_channels: int = ...,
        audio_seconds: float | None = ...,
        feats: Sequence[tuple[str, float | None, int, str, Sequence[int]]] = ...,
        source: str = ...,
        align: str = ...,
        short: str = ...,
        segments: tuple[float, float, float] | None = ...,
        table: tuple[Sequence[int], Sequence[float], Sequence[float]] | None = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        buckets: Sequence[tuple[int, int, int]] | None = ...,
        sample_buckets: Sequence[int] | None = ...,
        index_cache: bool = ...,
        index_builders: int = ...,
        cpu_decoders: int = ...,
        crops: Sequence[Sequence[float]] | None = ...,
        crops_per_unit: bool = ...,
        crop_jitter: tuple[float, float] = ...,
        fit: str = ...,
        pad: tuple[int, int, int] | None = ...,
        window_reuse: int = ...,
        window_pool_mb: int = ...,
        window_block_mb: int = ...,
        rule: str = ...,
        rule_policy: str = ...,
        groups: Sequence[int] | None = ...,
        offsets: Sequence[float] | None = ...,
        spread: float | None = ...,
        whole: bool = ...,
        tuning: _TuningKw | None = ...,
        gpu_pool_mb: int = ...,
        unit_clamp: Sequence[tuple[float, float]] | None = ...,
        blob: str = ...,
        clock: str | None = ...,
        fields: Sequence[_FieldArg] | None = ...,
        fields_by_unit: bool = ...,
        on_failure: str = ...,
        report_failures: bool = ...,
        failure_log: FailureLog | None = ...,
        feed: JoinFeed | None = ...,
        media: MediaFeed | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    def step(self) -> int: ...
    def next(self) -> _NextClips: ...
    def counters(self) -> dict[str, int]: ...
    def facts(self) -> _VideoFacts: ...

@final
class TensorPlanner:
    """What a tensor engine will read, without reading or a GPU (same arguments as `TensorLane`)."""

    @property
    def window_plan(self) -> WindowPlan | None: ...
    def __new__(
        cls,
        uri: str,
        batch: int,
        tensors: Sequence[tuple[str, str, Sequence[int], bool, str, bool]],
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        items_in_flight: int = ...,
        chunk_mb: int = ...,
        window: int = ...,
        arena_mb: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        manifest: str | None = ...,
        window_reuse: int = ...,
        window_pool_mb: int = ...,
        window_block_mb: int = ...,
        rule: str = ...,
        rule_policy: str = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        groups: Sequence[int] | None = ...,
        tuning: _TuningKw | None = ...,
        window_columns: Sequence[str] | None = ...,
        window_plan: WindowPlan | None = ...,
        threads: int = ...,
        nvcomp_lib: str | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    def valid(self, step: int) -> int: ...
    def epochs_of(self, positions: Sequence[int]) -> list[int]: ...
    def first_use_order(self, n: int, start: int, end: int, chunk: int) -> bytearray: ...
    def tables(
        self, steps: int, start: int | None = ..., shuffle: str | None = ...
    ) -> tuple[_Columns, _Columns]: ...
    def footprint(self) -> list[dict[str, Any]]:
        """What the engine holds while it runs: one dict per allocation.

        Keys: `what`, `place`, `bytes`, `up_front`, `knob`."""
        ...

    def row_positions(self, row: int, epochs: list[int]) -> list[tuple[int, int]] | None:
        """The plan positions of dataset row `row` in `epochs`, as (epoch, position).

        None when the engine makes its batches its own way."""
        ...

_NextTokens: TypeAlias = tuple[
    int,
    GpuTensor | HostTensor,
    bytearray,
    bytearray,
    bytearray,
    bytearray,
    bytearray,
    tuple[
        GpuTensor | HostTensor | None,
        int,
        GpuTensor | HostTensor | None,
        GpuTensor | HostTensor | None,
        GpuTensor | HostTensor | None,
        bytearray,
    ],
    int,
    list[int],
]

@final
class TokenLane:
    """Token engine: windows of token shards as int32 [B, seq + 1] batches."""

    @property
    def token_plan(self) -> TokenPlan: ...
    def __new__(
        cls,
        uri: str,
        batch: int,
        seq: int,
        sources: _Ints,
        weights: Sequence[float],
        token_bytes: int = ...,
        chunk: int = ...,
        pool: int = ...,
        block: int = ...,
        seed: int = ...,
        ordered: bool = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        lookahead: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        manifest: str | None = ...,
        column: str = ...,
        tuning: _TuningKw | None = ...,
        eos: int | None = ...,
        cu_seqlens: bool = ...,
        segment_ids: bool = ...,
        position_ids: bool = ...,
        fim: tuple[float, float, int, int, int] | None = ...,
        loss_mask: bool = ...,
        packing: int | None = ...,
        int64: bool = ...,
        last: str = ...,
        shuffle_documents: bool = ...,
        phases: Sequence[tuple[int, Sequence[float]]] = ...,
        spread: str = ...,
        plan: TokenPlan | None = ...,
        on_failure: str = ...,
        failure_log: FailureLog | None = ...,
    ) -> Self: ...
    def io_stats(self) -> str: ...
    #: Upload batches on a thread of the lane's own, up to `depth` ahead of `next`.
    def deliver(self, depth: int) -> None: ...
    def next(self) -> _NextTokens: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    def held(self) -> tuple[int, int]: ...

@final
class TokenShardWriter:
    """Writes documents' token ids as Megatron shards (`forebay.ingest.tokenize`)."""

    def __new__(
        cls,
        json: str,
        dir: _Path,
        *,
        prefix: str = ...,
        width: int = ...,
        eos: int | None = ...,
        shard_bytes: int = ...,
        loss: bool = ...,
        threads: int = ...,
    ) -> Self: ...
    @property
    def width(self) -> int: ...
    def write(self, texts: Sequence[str], prompts: Sequence[str] | None = ...) -> None: ...
    def close(self) -> tuple[list[str], int, int]: ...
    def abort(self) -> None: ...

@final
class TokenPlan:
    """A token plan computed once for a pipeline, read by its planners and its engine (`plan=`)."""

    @property
    def packs(self) -> int: ...
    @property
    def repacks(self) -> int: ...
    def same(self, other: TokenPlan) -> bool: ...

@final
class TokenPlanner:
    """What a token engine will deliver, without reading tokens or a GPU.

    It takes the same arguments as `TokenLane`."""

    @property
    def token_plan(self) -> TokenPlan: ...
    def bins(self, steps: int, start: int = ...) -> dict[str, list[Any]]: ...
    def __new__(
        cls,
        uri: str,
        batch: int,
        seq: int,
        sources: _Ints,
        weights: Sequence[float],
        token_bytes: int = ...,
        chunk: int = ...,
        pool: int = ...,
        block: int = ...,
        seed: int = ...,
        ordered: bool = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        lookahead: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        manifest: str | None = ...,
        column: str = ...,
        tuning: _TuningKw | None = ...,
        eos: int | None = ...,
        cu_seqlens: bool = ...,
        segment_ids: bool = ...,
        position_ids: bool = ...,
        fim: tuple[float, float, int, int, int] | None = ...,
        loss_mask: bool = ...,
        packing: int | None = ...,
        int64: bool = ...,
        last: str = ...,
        shuffle_documents: bool = ...,
        phases: Sequence[tuple[int, Sequence[float]]] = ...,
        spread: str = ...,
        plan: TokenPlan | None = ...,
    ) -> Self: ...
    def footprint(self) -> list[dict[str, Any]]:
        """What the engine holds while it runs.

        Its read arena, staging regions and output batches."""
        ...
    @property
    def lookahead(self) -> int: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    def valid(self, step: int) -> int: ...
    def epochs_of(self, positions: Sequence[int]) -> list[int]: ...
    def sources(self) -> dict[str, list[int]]: ...
    def supervision(self) -> list[tuple[int, int]]: ...
    def source_samples(self, steps: int) -> list[int]: ...
    def windows(self, positions: Sequence[int]) -> dict[str, list[int]]: ...
    def tables(
        self, steps: int, start: int | None = ..., shuffle: str | None = ...
    ) -> tuple[_Columns, _Columns]: ...
    def cuts(self) -> tuple[int, int, int]: ...

@final
class MediaPlanner:
    """Joint image and clip batches planned from each row's size, frame count and weight.

    Used by `forebay._media`."""

    def __new__(
        cls,
        heights: _Ints,
        widths: _Ints,
        frames: _Ints,
        weights: Any,
        tiers: Sequence[int],
        buckets: Sequence[tuple[int, int]],
        batch: Sequence[tuple[int, int, int]],
        global_batch: int,
        world: int = ...,
        seed: int = ...,
        shuffle: str = ...,
        draws: str = ...,
        last: str = ...,
        assigned: Sequence[int] | None = ...,
    ) -> Self: ...
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_steps(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    def keys(self) -> tuple[list[int], list[int]]: ...
    def used_keys(self) -> list[tuple[int, int, int]]: ...
    def order(self, e: int) -> list[int]: ...
    def media(self, steps: int, start: int = ...) -> list[int]: ...
    def rank_step(self, s: int, rank: int) -> tuple[int, int, list[bool], float]: ...
    def epochs(self, positions: _Ints) -> list[int]: ...
    def tables(self, steps: int, start: int = ...) -> dict[str, list[Any]]: ...

@final
class SetPlanner:
    """The steps of random rows of groups (`RandomRows`), or of random output sizes (`RandomSize`).

    Used by `forebay._sets`."""

    def __new__(
        cls,
        rows: _Ints,
        starts: _Ints,
        count: tuple[int, int],
        local: int,
        max_rows: int | None = ...,
        sizes: int = ...,
        weights: Any = ...,
        seed: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        draws: str = ...,
        last: str = ...,
        replacement: bool = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    @property
    def most_rows(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    #: (rows per sample, the output size's index, this rank's samples, its real samples).
    def step(self, step: int) -> tuple[int, int, int, int]: ...
    def valid(self, step: int) -> int: ...
    def epochs_of(self, positions: Sequence[int]) -> list[int]: ...
    def row_positions(self, row: int, epochs: Sequence[int]) -> list[tuple[int, int]] | None: ...
    def tables(self, steps: int, start: int = ...) -> dict[str, list[int]]: ...

@final
class MediaFeed:
    """One rank's steps of one medium of a media plan (or of both), from a global step.

    An image or video engine's feed (one medium), or the tensor engine's (both)."""

    def __new__(cls, planner: MediaPlanner, medium: int | None, rank: int, start: int) -> Self: ...
    def local_start(self) -> int: ...

@final
class JoinFeed:
    def __new__(cls, branches: int) -> Self: ...

@final
class Join:
    def __new__(
        cls,
        lanes: Sequence[ImageLane | TensorLane | DecodeLane | BoxLane | VideoLane | AudioLane],
        names: Sequence[str],
        on_failure: str = ...,
        sets: SetPlanner | None = ...,
    ) -> Self: ...
    #: (step, each member's part, failures, real examples, slots delivered zeroed, the columns
    #: stages added, draw keys as an int64 buffer from a delivery thread).
    def next(
        self,
    ) -> tuple[
        int,
        list[Any],
        int,
        int,
        list[int],
        list[tuple[str, GpuTensor | HostTensor]],
        bytearray | None,
    ]: ...
    def deliver(
        self,
        stages: list[DeliveryStage],
        *,
        draws: str,
        seed: int,
        trim: bool,
        depth: int,
        most: int = ...,
    ) -> None: ...
    def stage_times(self) -> list[tuple[str, int, int]]: ...
    def close(self) -> None: ...

@final
class TensorLane:
    def __new__(
        cls,
        uri: str,
        batch: int,
        tensors: Sequence[tuple[str, str, Sequence[int], bool, str, bool]],
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        items_in_flight: int = ...,
        chunk_mb: int = ...,
        window: int = ...,
        arena_mb: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        manifest: str | None = ...,
        window_reuse: int = ...,
        window_pool_mb: int = ...,
        window_block_mb: int = ...,
        rule: str = ...,
        rule_policy: str = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        groups: Sequence[int] | None = ...,
        tuning: _TuningKw | None = ...,
        window_columns: Sequence[str] | None = ...,
        window_plan: WindowPlan | None = ...,
        fields: Sequence[_FieldArg] | None = ...,
        threads: int = ...,
        nvcomp_lib: str | None = ...,
        on_failure: str = ...,
        report_failures: bool = ...,
        failure_log: FailureLog | None = ...,
        feed: JoinFeed | None = ...,
        media: MediaFeed | None = ...,
        shapes: Sequence[Sequence[Sequence[int]]] | None = ...,
        sets: SetPlanner | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def step(self) -> int: ...
    #: Finish batches on a thread of the lane's own, after `stages` (see `ImageLane.deliver`).
    def deliver(
        self,
        stages: list[DeliveryStage],
        *,
        draws: str,
        seed: int,
        trim: bool,
        depth: int,
        most: int = ...,
    ) -> None: ...
    def stage_times(self) -> list[tuple[str, int, int]]: ...
    def next(self) -> _NextTensors: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...

#: AudioLane / AudioPlanner `budget`: (seconds, bucket seconds, quadratic, flush_epochs, padded).
_BudgetArgs: TypeAlias = tuple[float, Sequence[float], float | None, bool, bool]

@final
class AudioPlanner:
    """What an audio engine will read, without reading or a GPU (same arguments as `AudioLane`)."""

    def __new__(
        cls,
        uri: str,
        batch: int,
        rate: int = ...,
        channels: int = ...,
        max_seconds: float = ...,
        window: float | None = ...,
        bucket_edges: Sequence[float] | None = ...,
        blob: str = ...,
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        threads: int = ...,
        lookahead: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        window_reuse: int = ...,
        window_pool_mb: int = ...,
        window_block_mb: int = ...,
        rule: str = ...,
        rule_policy: str = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        groups: Sequence[int] | None = ...,
        tuning: _TuningKw | None = ...,
        decoded_pool_mb: int = ...,
        budget: _BudgetArgs | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    def valid(self, step: int) -> int: ...
    def epochs_of(self, positions: Sequence[int]) -> list[int]: ...
    def first_use_order(self, n: int, start: int, end: int, chunk: int) -> bytearray: ...
    def tables(
        self, steps: int, start: int | None = ..., shuffle: str | None = ...
    ) -> tuple[_Columns, _Columns]: ...
    def footprint(self) -> list[dict[str, Any]]:
        """What the engine holds while it runs: one dict per allocation.

        Keys: `what`, `place`, `bytes`, `up_front`, `knob`."""
        ...

    def row_positions(self, row: int, epochs: list[int]) -> list[tuple[int, int]] | None:
        """The plan positions of dataset row `row` in `epochs`, as (epoch, position).

        None when the engine makes its batches its own way."""
        ...

@final
class AudioLane:
    def __new__(
        cls,
        uri: str,
        batch: int,
        rate: int = ...,
        channels: int = ...,
        max_seconds: float = ...,
        window: float | None = ...,
        bucket_edges: Sequence[float] | None = ...,
        blob: str = ...,
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        threads: int = ...,
        lookahead: int = ...,
        device: int | None = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        window_reuse: int = ...,
        window_pool_mb: int = ...,
        window_block_mb: int = ...,
        rule: str = ...,
        rule_policy: str = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        groups: Sequence[int] | None = ...,
        tuning: _TuningKw | None = ...,
        decoded_pool_mb: int = ...,
        budget: _BudgetArgs | None = ...,
        fields: Sequence[_FieldArg] | None = ...,
        on_failure: str = ...,
        report_failures: bool = ...,
        failure_log: FailureLog | None = ...,
        feed: JoinFeed | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    def step(self) -> int: ...
    def counters(self) -> dict[str, int]: ...
    def next(self) -> _NextAudio: ...

# BoxLane / PatchPlanner / RowSource read their **kw options by name in Rust; unknown names are
# ignored, and None is the default.

@final
class PatchPlanner:
    """What a box engine of volumes will read, without reading a chunk or a GPU.

    It takes the arguments of `BoxLane.boxes`."""

    def __new__(
        cls,
        uri: str,
        batch: int,
        size: tuple[int, int, int],
        *,
        tuning: _TuningKw | None = ...,
        samples: int | None = ...,
        pos: float | None = ...,
        neg: float | None = ...,
        ratios: Sequence[float] | None = ...,
        uniform: bool = ...,
        pad_value: float | None = ...,
        seed: int | None = ...,
        start_step: int | None = ...,
        dp_size: int | None = ...,
        dp_rank: int | None = ...,
        shuffle: str | None = ...,
        threads: int | None = ...,
        lookahead: int | None = ...,
        device: int | None = ...,
        max_batches_out: int | None = ...,
        io_limit: int | None = ...,
        arena_mb: int | None = ...,
        endpoint: str | None = ...,
        region: str | None = ...,
        manifest: str | None = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        gpu_decompress: bool | None = ...,
        nvcomp_lib: str | None = ...,
        decoded_pool_mb: int | None = ...,
        window_reuse: int | None = ...,
        window_pool_mb: int | None = ...,
        window_block_mb: int | None = ...,
        rule: str | None = ...,
        rule_policy: str | None = ...,
        groups: Sequence[int] | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    @property
    def epoch_patches(self) -> int: ...
    @property
    def window_plan(self) -> WindowPlan | None:
        """The window plan the engine reads (None: a plan over the rows)."""
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    def valid(self, step: int) -> int: ...
    def epochs_of(self, positions: Sequence[int]) -> list[int]: ...
    def volume(self, row: int) -> _VolumeInfo: ...
    def tables(self, steps: int, start: int = ...) -> tuple[_PatchColumns, _Columns]: ...
    def footprint(self) -> list[dict[str, Any]]:
        """What the engine holds while it runs: one dict per allocation.

        Keys: `what`, `place`, `bytes`, `up_front`, `knob`."""
        ...

    def row_positions(self, row: int, epochs: list[int]) -> list[tuple[int, int]] | None:
        """The plan positions of dataset row `row` in `epochs`, as (epoch, position).

        None when the engine makes its batches its own way."""
        ...

@final
class BoxLane:
    """The box engine.

    It delivers boxes drawn in a dataset's volumes (`boxes`) or the windows of a Zarr array's grid
    (`grid`)."""

    @staticmethod
    def boxes(
        uri: str,
        batch: int,
        size: tuple[int, int, int],
        fields: Sequence[_FieldArg] | None = ...,
        report_failures: bool = ...,
        feed: JoinFeed | None = ...,
        *,
        tuning: _TuningKw | None = ...,
        samples: int | None = ...,
        pos: float | None = ...,
        neg: float | None = ...,
        ratios: Sequence[float] | None = ...,
        uniform: bool = ...,
        pad_value: float | None = ...,
        intensity: tuple[float, float, float, float, bool] | None = ...,
        seed: int | None = ...,
        start_step: int | None = ...,
        dp_size: int | None = ...,
        dp_rank: int | None = ...,
        shuffle: str | None = ...,
        threads: int | None = ...,
        lookahead: int | None = ...,
        device: int | None = ...,
        max_batches_out: int | None = ...,
        io_limit: int | None = ...,
        arena_mb: int | None = ...,
        endpoint: str | None = ...,
        region: str | None = ...,
        manifest: str | None = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        gpu_decompress: bool | None = ...,
        nvcomp_lib: str | None = ...,
        decoded_pool_mb: int | None = ...,
        window_reuse: int | None = ...,
        window_pool_mb: int | None = ...,
        window_block_mb: int | None = ...,
        rule: str | None = ...,
        rule_policy: str | None = ...,
        groups: Sequence[int] | None = ...,
        window_columns: Sequence[str] | None = ...,
        window_plan: WindowPlan | None = ...,
        on_failure: str | None = ...,
        failure_log: FailureLog | None = ...,
    ) -> BoxLane: ...
    @staticmethod
    def grid(
        uri: str,
        batch: int,
        array: tuple[list[int], list[int], int, bool, list[str], bytes, str, str, str, list[int]],
        window: tuple[list[int], list[int], list[int], list[int]],
        fields: Sequence[_FieldArg] | None = ...,
        report_failures: bool = ...,
        feed: JoinFeed | None = ...,
        **kw: Any,
    ) -> BoxLane: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    def step(self) -> int: ...
    def counters(self) -> dict[str, int]: ...
    def next(self) -> _NextBoxes: ...

@final
class Blob:
    """Read-only zero-copy bytes (buffer protocol).

    Read it with memoryview(blob) or np.frombuffer(blob, np.uint8)."""

    def __buffer__(self, flags: int, /) -> memoryview: ...
    def __release_buffer__(self, buffer: memoryview, /) -> None: ...
    def __len__(self) -> int: ...
    def __bytes__(self) -> bytes: ...

@final
class FieldGather:
    """The `Fields` gather of engines that assemble their batches in Python.

    It is the same gather the engines use."""

    def __new__(cls, fields: Sequence[_FieldArg]) -> FieldGather: ...
    def gather(self, rows: NDArray, valid: int) -> list[tuple[str, bytearray, str, list[int]]]:
        """The fields of `rows` (int64).

        Per output: (key, little-endian values, numpy dtype name, shape).

        The rows from `valid` on hold empty lists."""

class StepLost(RuntimeError):
    """Every sample of a step failed. Args: the message, the step."""

class ReadStopped(RuntimeError):
    """An engine stopped because its reads fail. Args: the message."""

@final
class FailureLog:
    """The failures of one run, shared by its lanes (`failure_log=`)."""

    def __new__(cls) -> Self: ...
    def named(self, source: str) -> FailureLog:
        """The same log, recording as `source` (a batch key)."""

    def record(self, step: int, row: int, reason: str) -> None:
        """Record a sample that failed in Python."""

    def failures(self) -> list[tuple[str, int, int, str, str]]:
        """The newest failures, oldest first, as (source, step, row, stage, reason).

        Lanes work ahead: a step may not be delivered yet."""

    def stop(self) -> tuple[int, str] | None:
        """(step, reason) of the first step with a failure that stops the run.

        A store is down, or a file changed since it was indexed."""

    def take_warnings(self) -> list[tuple[str, str]]:
        """The warnings made since the last call, as (source, message): one per source and run."""

@final
class RowSource:
    """The planner's rows per step and their blob bytes, for per-sample Python code (`Python`)."""

    def __new__(
        cls,
        uri: str,
        batch: int,
        columns: Sequence[str] | None = ...,
        *,
        tuning: _TuningKw | None = ...,
        seed: int | None = ...,
        dp_size: int | None = ...,
        dp_rank: int | None = ...,
        shuffle: str | None = ...,
        io_limit: int | None = ...,
        arena_mb: int | None = ...,
        endpoint: str | None = ...,
        region: str | None = ...,
        manifest: str | None = ...,
        weights: Sequence[float] | None = ...,
        mixture: _Mixture | None = ...,
        last: str = ...,
        draws: str = ...,
        order: EpochOrders | None = ...,
        window_reuse: int | None = ...,
        window_pool_mb: int | None = ...,
        window_block_mb: int | None = ...,
        rule: str | None = ...,
        rule_policy: str | None = ...,
        groups: Sequence[int] | None = ...,
        read_blobs: bool = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    @property
    def columns(self) -> list[str]: ...
    def epoch_first_step(self, e: int) -> int: ...
    def epoch_samples(self, e: int) -> int: ...
    def valid(self, step: int) -> int: ...
    def epochs_of(self, positions: Sequence[int]) -> list[int]: ...
    #: Per step, its uses as (row, position, epoch, copy, draw key as an int64).
    def steps(self, start: int, count: int) -> list[list[tuple[int, int, int, int, int]]]: ...
    #: A step's uses as int64 [5, n] (rows, positions, epochs, copies, draw keys), packed: no tuple
    #: per use.
    def step_columns(self, step: int) -> bytes: ...
    #: The uses of some steps as int64: how many each step has, and [5, n] as `step_columns`. A
    #: preview: the disk cache does not advance.
    def preview_columns(self, start: int, count: int) -> tuple[bytes, bytes]: ...
    #: Per row, per column: a Blob (bytes with copy=True), None when unreadable.
    def read(
        self,
        rows: Sequence[int],
        columns: Sequence[str] | None = ...,
        step: int | None = ...,
        copy: bool = ...,
    ) -> list[list[Blob | bytes | None]]: ...
    def row_bytes(self, rows: Sequence[int]) -> list[int]: ...
    def io_stats(self) -> str: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    def footprint(self) -> list[dict[str, Any]]:
        """What the engine holds while it runs: one dict per allocation.

        Keys: `what`, `place`, `bytes`, `up_front`, `knob`."""
        ...

    def row_positions(self, row: int, epochs: list[int]) -> list[tuple[int, int]] | None:
        """The plan positions of dataset row `row` in `epochs`, as (epoch, position).

        None when the engine makes its batches its own way."""
        ...

@final
class AugmentExec:
    """`forebay.augment.fused`'s work in one call per batch.

    It runs the draws, one parameter upload and the Triton kernels on the caller's stream, the GIL
    released."""

    def __new__(
        cls,
        geo: Sequence[GeoOp],
        aug: AugSpec,
        *,
        device: int = ...,
        out_dtype: str = ...,
        ra: RaSpec | None = ...,
    ) -> Self: ...
    def out_size(self, h: int, w: int) -> tuple[int, int]: ...
    def run(
        self, x: DLPack, frames: int, draws: _Ints, column: int, occlude: bool, rows: int = ...
    ) -> GpuTensor: ...

@final
class GeometricExec:
    """`forebay.geometric.apply`'s work in one call per batch.

    It runs the draws, one parameter upload and one Triton kernel per target on the executor's
    stream, the GIL released."""

    def __new__(cls, geo: Sequence[GeoOp], *, device: int = ...) -> Self: ...
    def run(
        self,
        targets: Sequence[tuple[Role, DLPack]],
        draws: _Ints,
        size: tuple[int, int] | None = ...,
        *,
        crops: _Floats | None = ...,
        flips: _Ints | None = ...,
        out: tuple[int, int] | None = ...,
    ) -> list[GpuTensor]: ...

@final
class KernelExec:
    """A `KernelSpec`'s launches in one call per batch, the GIL released."""

    def __new__(cls, spec: KernelSpec, seed: int = ..., *, device: int = ...) -> Self: ...
    def stream(self) -> int: ...
    def run(self, inputs: Sequence[DLPack], draws: _Ints) -> list[GpuTensor]: ...

@final
class CpuPool:
    """Worker threads the CPU stages run on (a rayon pool of its own).

    The executors' `run` takes one per call."""

    def __new__(cls, threads: int) -> Self: ...
    @property
    def threads(self) -> int: ...

@final
class CpuAugmentExec:
    """`forebay.augment.fused`'s work on the CPU (host arrays).

    One call per batch and column, the GIL released."""

    def __new__(
        cls, geo: Sequence[GeoOp], aug: AugSpec, *, out_dtype: str = ..., ra: RaSpec | None = ...
    ) -> Self: ...
    def out_size(self, h: int, w: int) -> tuple[int, int]: ...
    def run(
        self,
        x: DLPack,
        frames: int,
        draws: _Ints,
        column: int,
        occlude: bool,
        rows: int = ...,
        *,
        pool: CpuPool,
    ) -> HostTensor: ...

@final
class CpuGeometricExec:
    """`forebay.geometric.apply`'s work on the CPU (host arrays).

    It runs the draws and every target, one call per batch."""

    def __new__(cls, geo: Sequence[GeoOp]) -> Self: ...
    def out_size(self, h: int, w: int) -> tuple[int, int]: ...
    def run(
        self,
        targets: Sequence[tuple[Role, DLPack]],
        draws: _Ints,
        size: tuple[int, int] | None = ...,
        *,
        pool: CpuPool,
        crops: _Floats | None = ...,
        flips: _Ints | None = ...,
        out: tuple[int, int] | None = ...,
    ) -> list[HostTensor]: ...

@final
class CpuMixupExec:
    """`forebay.mixup.apply`'s work on the CPU (host arrays).

    It runs the draws, the mix and the soft targets, one call per batch."""

    def __new__(cls, spec: MixupSpec) -> Self: ...
    def run(
        self, x: DLPack, labels: _Ints, draws: _Ints, *, pool: CpuPool
    ) -> tuple[HostTensor, HostTensor]: ...

@final
class CpuPixelNormalize:
    """`forebay.pixels.PixelNormalize` on the CPU.

    It computes `(x * scale - mean[c]) * istd[c]` as float32, for a host `[B, C, H, W]` uint8 /
    uint16 / float32 array."""

    def __new__(cls, mean: Sequence[float], istd: Sequence[float], scale: float) -> Self: ...
    def run(self, x: DLPack, *, pool: CpuPool) -> HostTensor: ...

@final
class CpuMosaicExec:
    """`forebay.mosaic.apply`'s work on the CPU (host arrays).

    It builds the tables and the composition, one call per batch."""

    def __new__(cls, spec: MosaicSpec) -> Self: ...
    def run(
        self,
        images: DLPack,
        draws: _Ints,
        sizes: _Ints,
        boxes: Sequence[_Floats],
        cls: Sequence[_Ints],
        *,
        pool: CpuPool,
    ) -> tuple[HostTensor, _PackedBoxes]: ...

@final
class CpuHeatmapExec:
    """`forebay.heatmap.apply`'s work on the CPU (host arrays), one call per batch."""

    def __new__(
        cls,
        nbr: Sequence[tuple[int, int]],
        size: tuple[int, int],
        out: tuple[int, int],
        sigma: float,
        radius: float,
        along: float,
        snap: bool,
        shift: float,
    ) -> Self: ...
    def run(self, points: DLPack, *, pool: CpuPool) -> HostTensor: ...

def manifest_open(dir: str, cache_dir: str | None = ...) -> int: ...
def manifest_blob_bytes(dir: str) -> int:
    """The stored bytes of a local manifest: its blob lengths summed in place."""

def manifest_kinds(dir: str) -> dict[str, tuple[str, str | None, list[int | None] | None]]:
    """The blob columns' kinds of a local manifest as the engine reads them.

    Each is (codec, dtype, shape)."""

def video_folder_labels(
    uri: str, endpoint: str | None = ..., region: str = ...
) -> tuple[bytearray, list[str]]:
    """Each video's class in the folder `uri`, and the classes' names.

    The classes are int64, by first sub-directory, -1 for a video in none."""

def build_pack(root: str, out: str, shuffle_seed: int | None = ...) -> int: ...
def encode_blob(
    data: bytes,
    filter: str = ...,
    elem: int = ...,
    width: int = ...,
    height: int = ...,
    chunk: int = ...,
    level: int = ...,
) -> bytes: ...
def decode_blob(data: bytes) -> bytes: ...
def set_debug(verify: bool | None = ..., no_skip: bool | None = ...) -> None: ...

@final
class LoopTimes:
    def __new__(cls) -> Self: ...
    def add(self, wait_s: float, step_s: float) -> None: ...
    def counts(self) -> tuple[list[int], list[int]]: ...
    @staticmethod
    def seconds(bucket: int) -> float: ...

def log_set_level(level: str) -> None: ...
def log_to_stderr() -> None: ...
def log_to_file(path: str | os.PathLike[str]) -> None: ...
def log_to_python(sink: Callable[[int, str, str, str, str], object]) -> None: ...
def log_to_nothing() -> None: ...
def log_report_crashes(enabled: bool) -> None: ...
def log_enabled(level: str) -> bool: ...
def log_message(level: str, target: str, message: str, once: bool = ...) -> None: ...
def log_flush() -> None: ...
def log_recent() -> list[tuple[int, str, str, str, str]]: ...
def log_at_exit() -> None: ...
def log_before_fork() -> None: ...
def log_after_fork(child: bool) -> None: ...
def inject_failures(io_rows: Sequence[int] = ..., decode_rows: Sequence[int] = ...) -> None: ...
def png_to_fbzc(png: bytes, level: int = ...) -> bytes: ...

#: (height, width, packed RGB bytes).
def decode_lossless(data: bytes, format: str = ...) -> tuple[int, int, bytes]: ...
def trace_start(max_events: int, newest: bool) -> None: ...
def trace_events(from_ns: int, to_ns: int, pid: str, shift_ns: int) -> tuple[bytes, int]: ...

#: (spans, dropped).
def trace_dump(path: _Path | None) -> tuple[int, int]: ...
def trace_record(name: str, t0_ns: int, t1_ns: int) -> None: ...
def nvtx_enabled() -> bool: ...
def nvtx_push(name: str) -> None: ...
def nvtx_pop() -> None: ...
def quiesce() -> None: ...

# --- host memory where there is no /proc (src/host.rs; forebay.host)
def host_memory() -> tuple[int | None, int | None]: ...
def cache_domain_cpus() -> list[int]:
    """The CPUs that share the calling thread's last-level cache; empty where unknown."""

# --- video encoding (src/encode.rs; forebay.ingest.video and prime wrap them)
def encode_video(
    src: _Path,
    dst: _Path,
    gop: float | None,
    short_side: int | None,
    crf: int,
    encoder: str,
    preset: str,
    ffmpeg: _Path,
) -> None: ...
def encode_frames(
    rgb: bytes,
    width: int,
    height: int,
    fps: float,
    dst: _Path,
    gop: float | None,
    short_side: int | None,
    crf: int,
    encoder: str,
    preset: str,
    ffmpeg: _Path,
) -> None: ...
def encode_pcm(
    pcm: bytes, rate: int, channels: int, codec: str, dst: _Path, ffmpeg: _Path
) -> None: ...
def transcode_audio(src: _Path, dst: _Path, codec: str, ffmpeg: _Path) -> None: ...
def decode_video_frames(
    data: bytes, k: int, size: tuple[int, int] | None = ...
) -> list[tuple[bytes, int, int]]: ...

# --- objects and Arrow tables (src/table.rs; forebay._table wraps them)
def store_get(uri: str, endpoint: str | None = ...) -> bytes:
    """Return the whole object at `uri` (a local path, `s3://bucket/key` or `http(s)://host/path`)."""

def store_put(uri: str, data: bytes, endpoint: str | None = ..., create: bool = ...) -> None:
    """Write `data` as the object at `uri` (`create`: only if absent, else FileExistsError)."""

def store_list(uri: str, endpoint: str | None = ...) -> list[tuple[str, int]]:
    """Return the objects under `uri`, recursively: `(relative path, size)`, sorted."""

def store_delete(uri: str, endpoint: str | None = ...) -> None:
    """Delete the object at `uri` (missing is not an error)."""

def store_size(uri: str, endpoint: str | None = ...) -> int:
    """Return the size of the object at `uri`."""

def store_stat(uri: str, endpoint: str | None = ...) -> tuple[int, str]:
    """Return the size of the object at `uri` and its identity tag (ETag / version / mtime)."""

def store_list_stat(uri: str, endpoint: str | None = ...) -> list[tuple[str, int, str]]:
    """Return the objects under `uri`, recursively, sorted.

    Each is `(relative path, size, identity tag)`."""

def store_get_range(uri: str, offset: int, length: int, endpoint: str | None = ...) -> bytes:
    """Return bytes `[offset, offset + length)` of the object at `uri`."""

def penstock_encode(members: Sequence[tuple[str, bytes]]) -> bytes:
    """Return a penstock (forebay's one-file manifest version) of `members`, in order."""

def penstock_index(uri: str, endpoint: str | None = ...) -> list[tuple[str, int, int, int]]:
    """Return the members of the penstock at `uri`, in file order.

    Each is `(name, offset of its data, length, CRC-32)`."""

def store_list_modified(uri: str, endpoint: str | None = ...) -> list[tuple[str, int, int]]:
    """Return the objects under `uri`, recursively, sorted.

    Each is `(relative path, size, modified ns since the epoch)`."""

def arrow_decode(data: bytes, columns: Sequence[str] | None = ...) -> dict[str | None, Any]:
    """Decode an Arrow IPC file into column buffers (see forebay._table)."""

def arrow_stream(table: Any, columns: Sequence[str] | None = ...) -> dict[str | None, Any]:
    """Read a table with `__arrow_c_stream__` into column buffers, as `arrow_decode` does."""

def media_write(
    names: Sequence[str],
    groups: Sequence[Sequence[tuple[Sequence[Buffer], bytes, bytes]]],
    out: str | None = ...,
    endpoint: str | None = ...,
) -> tuple[int, list[tuple[bytes, bytes]]]: ...
def arrow_encode(
    columns: Sequence[tuple[str, tuple[Any, ...]]],
    batch_rows: int = ...,
    metadata: dict[str, str] | None = ...,
) -> bytes:
    """Encode column buffers as a zstd-compressed Arrow IPC file (see forebay._table)."""

def sql_query(
    query: str,
    tables: Sequence[tuple[str, bytes]],
    parquet: Sequence[tuple[str, Sequence[str]]] = ...,
    endpoint: str | None = ...,
) -> bytes:
    """Run SQL (DataFusion) over named Arrow IPC tables and Parquet files.

    Returns the result as an Arrow IPC file."""

def arrow_text_files(data: bytes, prefix: str) -> list[tuple[str, int]]:
    """Write each string column of an Arrow IPC file.

    Each is written as `<prefix>.<column>.offsets / .data / .valid`."""

def substitutes(
    failed: list[bool], valid: int, step: int, on_failure: str = ...
) -> tuple[list[int] | None, list[int]]:
    """How a group's failures resolve under the engine's whole-example policy, as (src, zeroed).

    `src` is None when nothing is replaced, else the source slot of every slot; `zeroed` lists the
    failed slots delivered zeroed (under `on_failure="zero"`, or `"replace_or_zero"` when every
    example of the valid prefix failed). Raises `StepLost` when every one failed under
    `on_failure="replace"`."""

def draw_keys(draws: str, seed: int, units: Any, epochs: Any, positions: Any) -> bytes:
    """Each sample's draw key under `draws` (per-use, per-epoch, per-row).

    Computed from the plan seed and the sample's unit, epoch and position. int64 arrays in, int64
    bytes out."""
    ...

def size_columns(column: str, columns: Sequence[str]) -> tuple[str, str] | None:
    """Return the columns among `columns` that hold blob column `column`'s (width, height), or None.

    `<column>_width` and `<column>_height` when both are there, else `width` and `height` when both
    are there."""

def npy_header_len(head: bytes) -> int:
    """The bytes a `.npy` header takes (its data offset), from the file's first 12 bytes."""

def npy_header(head: bytes) -> tuple[str, str | None, bool, list[int], bool, int, int]:
    """A `.npy` header's fields.

    (descr, dtype or None, big-endian, shape, Fortran order, data offset, data bytes)."""

def image_size(data: bytes) -> tuple[int, int]:
    """Return (width, height) of a JPEG, PNG, AVIF, WebP, TIFF, JPEG 2000 or FBZC image.

    Read from its header."""

def image_info(data: bytes, values: bool = ...) -> tuple[int, int, int, bool, str]:
    """Return what an image stores, from its header.

    (width, height, channels, alpha, depth "u8" / "u16" / "f32"). `values`: as a mask, whose palette
    image stores one channel, its indices."""

def encode_image(
    pixels: Buffer,
    height: int,
    width: int,
    channels: int,
    bits: int,
    jpeg: bool = ...,
    quality: int = ...,
) -> bytes: ...
def transcode_image(
    data: bytes,
    mask: bool,
    size: tuple[int, int] | None = ...,
    codec: str = ...,
    quality: int = ...,
    chunk: int = ...,
    level: int = ...,
    out: tuple[int, int] | None = ...,
) -> tuple[bytes, int, int]:
    """Transcode one image for priming: decode, resize to (width, height), encode.

    Returns (bytes, width, height)."""

def prime_chat_images(data: bytes, codec: str, quality: int) -> bytes:
    """A row of `Codec.IMAGES` with its images stored at the size they are used.

    `codec`: "jpeg" (4:4:4, at `quality`) or "png"."""

def chat_image_differences(a: bytes, b: bytes) -> list[float]:
    """The mean squared difference of each image's pixels between two rows of `Codec.IMAGES`."""

def decode_image(data: bytes, mask: bool) -> tuple[bytes, int, int, int, int]:
    """Decode an image: (samples, width, height, components, bytes per sample)."""

def decoders() -> list[tuple[str, str]]:
    """The decoders of this build: (name, one-line description) each."""
    ...

def decoder_outputs(
    name: str,
    column: str,
    options: dict[str, bool | int | float | str | Sequence[int]] | None = ...,
    kind: tuple[str, str | None, Sequence[int | None] | None] | None = ...,
) -> list[tuple[str, str, bool, list[int], bool]]:
    """The outputs decoder `name` declares: (name, dtype, ragged, dims or row shape, nullable) each.

    `kind` is the column's kind: (codec, dtype, shape)."""
    ...

@final
class Column:
    """One output's values for a batch.

    A writable buffer: `numpy.frombuffer(column, column.dtype)`."""

    def __len__(self) -> int: ...
    def __buffer__(self, flags: int, /) -> memoryview: ...
    def __release_buffer__(self, buffer: memoryview, /) -> None: ...
    @property
    def dtype(self) -> str: ...

@final
class DecodeLane:
    """A decoder of this build on forebay's plan, reads and threads (`Tensor(decoder=)`)."""

    def __new__(
        cls,
        name: str,
        column: str,
        uri: str,
        batch: int,
        options: dict[str, bool | int | float | str | Sequence[int]] | None = ...,
        **kw: Any,
    ) -> Self: ...
    #: (step, rows, positions, epochs, draws, failures, outputs, valid, slots delivered zeroed); an
    #: output is (key, values, shape, (offsets, lengths) for a ragged one, null mask for a nullable
    #: one): Columns on the CPU, device tensors on a GPU.
    def next(
        self,
    ) -> tuple[
        int,
        list[int],
        list[int],
        list[int],
        list[int],
        int,
        list[tuple[str, Column, list[int], tuple[Column, Column] | None, Column | None]]
        | list[
            tuple[str, GpuTensor, list[int], tuple[GpuTensor, GpuTensor] | None, GpuTensor | None]
        ],
        int,
        list[int],
    ]: ...
    def io_stats(self) -> str: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...

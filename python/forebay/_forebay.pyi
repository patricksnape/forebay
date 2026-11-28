"""Type stub for forebay's native extension module (python/src/*.rs, crates/forebay-plan with feature "python").

Types follow the Rust signatures: Vec<T> arguments accept any sequence (Sequence[T]) and come back as list[T];
Rust tuples are Python tuples (arguments must be real tuples); [T; N] arrays accept sequences and come back as
lists. Classes are PyO3 classes: not subclassable, frozen ones read-only."""

import os
from collections.abc import Buffer, Sequence
from typing import ClassVar, Literal, Self, TypeAlias, TypedDict, final

from typing_extensions import CapsuleType, disjoint_base

from forebay._typing import DLPack

# ---------------------------------------------------------------------------------------------
# Shared shapes.

_Path: TypeAlias = str | os.PathLike[str]
#: A host array as (little-endian bytes, numpy dtype string, shape): np.frombuffer(b, dtype).reshape(shape).
_Arr: TypeAlias = tuple[bytes, str, list[int]]
#: forebay.Tuning.as_kw(): field -> value (None: the default). Must be a dict.
_TuningKw: TypeAlias = dict[str, int | None]
#: A planner's table: column name -> one list per column (element type by column).
_Columns: TypeAlias = dict[str, list[int] | list[float] | list[bool]]
#: PatchPlanner's sample table: as _Columns, plus centre / start as [3] lists per sample.
_PatchColumns: TypeAlias = dict[str, list[int] | list[float] | list[bool] | list[list[int]]]
#: ingest's summary: format / *_codec str; size, width, height, frames, audio_* int; duration_s, fps float;
#: keyframe_times list[float]; audio_decodable bool. Video and audio keys only when the file has those streams.
_IngestValue: TypeAlias = str | int | float | bool | list[float]
#: augment_draws' values: arrays, plus ch / cw (int), fill (r, g, b) and affine (bool).
_DrawValue: TypeAlias = _Arr | int | bool | tuple[float, float, float]

class _VideoFacts(TypedDict):
    source: Literal["lance", "folder"]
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
    "__version__", "HAS_CUDA", "ingest", "mosaic_draws", "mosaic_tables", "DrawOp", "MixupMode", "MixupSpec",
    "ExprKind", "ExprOp", "ShapeItem", "BindKind", "Binding", "OutputSpec", "Launch", "KernelSpec", "BoxBlur",
    "Noise", "NoiseDist", "MosaicSpec", "mixup_draws", "GeoOp", "WarpFlag", "Role", "Jitter", "Gamma", "Blur",
    "Erase", "Occlude", "Normalize", "AugSpec", "RaSpec", "EraseMode", "AugFlag", "RaKind", "LutOp", "RaOp",
    "randaugment_draws", "augment_draws", "Tokenizer", "VideoDecoder", "Frame", "cuda_compute_capability", "cuda_synchronize",
    "register_triton_kernel", "triton_kernel_source", "nvtx_enabled", "nvtx_push", "nvtx_pop", "trace_dump",
    "trace_start", "trace_record", "encode_blob", "manifest_open", "decode_blob", "png_to_fbzc", "decode_lossless",
    "GpuTensor", "DeviceView", "ImageLane", "ImagePlanner", "AudioPlanner", "VideoPlanner", "TensorPlanner", "VideoLane",
    "TensorLane", "AudioLane", "PatchLane", "AugmentExec", "GeometricExec", "KernelExec", "quiesce", "set_debug",
    "inject_failures", "PatchPlanner", "RowSource", "Blob", "build_pack",
]

# ---------------------------------------------------------------------------------------------
# Media indexing (index.rs).

def ingest(path: _Path) -> tuple[bytes, dict[str, _IngestValue]]: ...

# ---------------------------------------------------------------------------------------------
# Tokenizer (text.rs).

@final
class Tokenizer:
    def __new__(cls, json: str, *, max_length: int, pad_id: int = ..., threads: int = ...) -> Self: ...
    def encode(self, texts: Sequence[str]) -> _Arr: ...

# ---------------------------------------------------------------------------------------------
# Simple enums (forebay-plan): class attributes per variant; int(v) is the discriminant and v == int works.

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
    RandAugment: ClassVar[DrawOp]
    Mixup: ClassVar[DrawOp]
    MixupBeta: ClassVar[DrawOp]
    Mosaic: ClassVar[DrawOp]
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
        def __new__(cls, size: tuple[int, int], scale: tuple[float, float], stretch: float, stretch_p: float,
                    p: float, margin: float) -> Self: ...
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
        __match_args__ = ("normal", "degrees", "translate", "scale", "shear_x", "shear_y", "fill", "p")
        def __new__(cls, normal: bool, degrees: tuple[float, float], translate: tuple[float, float],
                    scale: tuple[float, float], shear_x: tuple[float, float], shear_y: tuple[float, float],
                    fill: Sequence[float], p: float) -> Self: ...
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

# ---------------------------------------------------------------------------------------------
# Spec structs (forebay-plan spec!: frozen, keyword-only constructor, every field a read-only attribute).

@final
class Jitter:
    def __new__(cls, *, brightness: float, contrast: float, saturation: float, hue: float, p: float,
                random_order: bool, asymmetric: float) -> Self: ...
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
    def __new__(cls, *, p: float, scale: tuple[float, float], ratio: tuple[float, float], mode: EraseMode,
                value: Sequence[float]) -> Self: ...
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
    def __new__(cls, *, p: float, count: tuple[int, int], size: tuple[float, float], relative: bool,
                aspect_jitter: float | None, centred: bool, fill: Sequence[float] | None) -> Self: ...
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
    def __new__(cls, *, jitter: Jitter | None = ..., gray_p: float | None = ..., gamma: Gamma | None = ...,
                blur: Blur | None = ..., box_blur: BoxBlur | None = ..., noise: Noise | None = ...,
                erase: Erase | None = ..., occlude: Occlude | None = ..., normalize: Normalize | None = ...) -> Self: ...
    @property
    def jitter(self) -> Jitter | None: ...
    @property
    def gray_p(self) -> float | None: ...
    @property
    def gamma(self) -> Gamma | None: ...
    @property
    def blur(self) -> Blur | None: ...
    @property
    def box_blur(self) -> BoxBlur | None: ...
    @property
    def noise(self) -> Noise | None: ...
    @property
    def erase(self) -> Erase | None: ...
    @property
    def occlude(self) -> Occlude | None: ...
    @property
    def normalize(self) -> Normalize | None: ...

@final
class RaSpec:
    def __new__(cls, *, ops: Sequence[RaOp], n: int, m: float, mstd: float, p: float, mmax: float,
                fill: Sequence[int], translate_pct: float) -> Self: ...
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
class MixupSpec:
    def __new__(cls, *, mixup_alpha: float, cutmix_alpha: float, cutmix_minmax: tuple[float, float] | None,
                prob: float, switch_prob: float, mode: MixupMode, correct_lam: bool, label_smoothing: float,
                num_classes: int) -> Self: ...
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
    def __new__(cls, *, imgsz: int, p: float, degrees: float, translate: float, scale: float, shear: float,
                fill: int, hsv: tuple[float, float, float] | None, fliplr: float) -> Self: ...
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

# Declarative kernel launches (forebay-plan kernel.rs; forebay.Kernel).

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
    def __new__(cls, *, kind: BindKind, index: int, expr: Sequence[ExprOp], value: float) -> Self: ...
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
    def __new__(cls, *, dtype: str, shape: Sequence[ShapeItem], zero: bool, returned: bool) -> Self: ...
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
    def __new__(cls, *, kernel: str, args: Sequence[Binding], grid: Sequence[Sequence[ExprOp]]) -> Self: ...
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

def augment_draws(geo: Sequence[GeoOp], aug: AugSpec | None, seed: int, positions: Sequence[int], h: int, w: int,
                  column: int = ...) -> dict[str, _DrawValue]: ...
def randaugment_draws(spec: RaSpec, seed: int, positions: Sequence[int]) -> tuple[_Arr, _Arr]: ...
def mixup_draws(spec: MixupSpec, seed: int, positions: Sequence[int], h: int, w: int) -> dict[str, _Arr]: ...
def mosaic_tables(spec: MosaicSpec, seed: int, positions: Sequence[int], sizes: Sequence[tuple[int, int]],
                  boxes: Sequence[Sequence[float]], cls: Sequence[Sequence[int]]
                  ) -> tuple[dict[str, _Arr], list[bytes], list[bytes]]: ...
def mosaic_draws(spec: MosaicSpec, seed: int, positions: Sequence[int]) -> dict[str, _Arr]: ...

# ---------------------------------------------------------------------------------------------
# NVDEC decoding and Triton kernels (cuda.rs; CUDA builds only).

@final
class VideoDecoder:
    def __new__(cls, codec: str = ..., output: str = ..., size: tuple[int, int] | None = ...,
                device: int = ...) -> Self: ...
    def feed(self, data: bytes) -> list[Frame]: ...
    def finish(self) -> list[Frame]: ...

@final
class Frame:
    @property
    def shape(self) -> list[int]: ...
    @property
    def pts(self) -> int | None: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(self, stream: int | None = ..., max_version: tuple[int, int] | None = ...,
                   dl_device: tuple[int, int] | None = ..., copy: bool | None = ...) -> CapsuleType: ...

def cuda_compute_capability(device: int) -> tuple[int, int]: ...
def cuda_synchronize(device: int) -> None: ...
def register_triton_kernel(name: str, cubin: bytes, meta: str) -> None: ...
def triton_kernel_source(name: str) -> Literal["runtime", "baseline"]: ...

# ---------------------------------------------------------------------------------------------
# Lanes, planners and executors (engine.rs; CUDA builds only).

@final
class GpuTensor:
    @property
    def shape(self) -> list[int]: ...
    #: Element strides (None: contiguous).
    @property
    def strides(self) -> list[int] | None: ...
    #: The dtype's name ("uint8", "float32", "bfloat16", ...).
    @property
    def dtype(self) -> str: ...
    @property
    def device(self) -> int: ...
    @property
    def ndim(self) -> int: ...
    #: Bytes from the first element to one past the last (raises once handed over).
    @property
    def nbytes(self) -> int: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...
    def __dlpack__(self, stream: int | None = ..., max_version: tuple[int, int] | None = ...,
                   dl_device: tuple[int, int] | None = ..., copy: bool | None = ...) -> CapsuleType: ...
    def export(self, stream: int) -> DeviceView: ...
    def reinterpret(self, dtype: str, shape: Sequence[int]) -> GpuTensor: ...
    def copy_to_host(self, out: Buffer) -> None: ...

@final
class DeviceView:
    @property
    def shape(self) -> list[int]: ...
    @property
    def strides(self) -> list[int] | None: ...
    @property
    def dtype(self) -> str: ...
    @property
    def device(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def stream(self) -> int: ...
    @property
    def ptr(self) -> int: ...
    @property
    def released(self) -> bool: ...
    def release(self) -> None: ...
    def __enter__(self) -> DeviceView: ...
    def __exit__(self, *_exc: object) -> bool: ...
    @property
    def __cuda_array_interface__(self) -> dict[str, object]: ...

#: ImageLane.next: (step, images, labels, positions, (rows, decode failures, items skipped, end position,
#: crops [x0, y0, x1, y1], extra, units)).
_NextBatch: TypeAlias = tuple[
    int, GpuTensor, list[int], list[int],
    tuple[list[int], int, int, int, list[list[float]], GpuTensor | None, list[int]],
]
#: VideoLane.next: (step, frames, audio, labels, rows, positions, starts, (decode failures, items skipped,
#: (slot, source slot) replacements, end position, bucket, short, frame index, crop rects, units)).
_NextClips: TypeAlias = tuple[
    int, GpuTensor, GpuTensor | None, list[int], list[int], list[int], list[float],
    tuple[int, int, list[tuple[int, int]], int, int, int, list[int], list[list[float]], list[int]],
]
#: TensorLane.next: (step, [(name, tensor)], rows, positions, failures).
_NextTensors: TypeAlias = tuple[int, list[tuple[str, GpuTensor]], list[int], list[int], int]
#: AudioLane.next: (step, audio [B, C, T], lengths, rows, positions, bucket, failures).
_NextAudio: TypeAlias = tuple[int, GpuTensor, list[int], list[int], list[int], int, int]
#: PatchLane.next: (step, image, label, rows, positions, classes, centres, starts, failures).
_NextPatches: TypeAlias = tuple[int, GpuTensor, GpuTensor, list[int], list[int], list[int], list[list[int]],
                                list[list[int]], int]
#: PatchPlanner.volume: (dtype, channels, (D, H, W), chunk, voxels per label value 1..K).
_VolumeInfo: TypeAlias = tuple[str, int, tuple[int, int, int], tuple[int, int, int], list[int]]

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
        device: int = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        kind: str = ...,
        resize: str = ...,
        start_position: int | None = ...,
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
        groups: Sequence[int] | None = ...,
        gpu_pool_mb: int = ...,
        crop_mode: str = ...,
        crop_resize: Sequence[int] | None = ...,
        letterbox: bool = ...,
        buckets: Sequence[tuple[int, int]] | None = ...,
        sample_buckets: Sequence[int] | None = ...,
        blob: str = ...,
        tuning: _TuningKw | None = ...,
        window_lens: Sequence[int] | None = ...,
        jpeg_decode: str = ...,
        jpeg_share: float = ...,
        nvjpeg_lib: _Path | None = ...,
        short_edge: tuple[Sequence[int], int, int] | None = ...,
        item_sizes: Sequence[tuple[int, int]] | None = ...,
        interpolation: str = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def read_plan(self, steps: int, shuffle: str | None = ..., gap: int | None = ...,
                  window: int = ...) -> dict[str, int]: ...
    def step(self) -> int: ...
    def counters(self) -> dict[str, int]: ...
    #: (float32 [n x 4] crop bytes, uint8 [n] flip bytes).
    def item_crops(self, out: tuple[int, int], widths: Sequence[int], heights: Sequence[int],
                   positions: Sequence[int]) -> tuple[bytes, bytes]: ...
    def next(self) -> _NextBatch: ...

@final
class ImagePlanner:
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
        device: int = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        kind: str = ...,
        resize: str = ...,
        start_position: int | None = ...,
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
        groups: Sequence[int] | None = ...,
        blob: str = ...,
        tuning: _TuningKw | None = ...,
        window_lens: Sequence[int] | None = ...,
        gpu_pool_mb: int = ...,
        pool_sizes: Sequence[tuple[int, int]] | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    #: (samples, steps) column tables.
    def tables(self, steps: int, start: int | None = ..., shuffle: str | None = ...) -> tuple[_Columns, _Columns]: ...
    def read_plan(self, steps: int, shuffle: str | None = ..., gap: int | None = ...,
                  window: int = ...) -> dict[str, int]: ...

@final
class VideoPlanner:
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
        device: int = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        arena_mb: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        manifest: str | None = ...,
        audio_rate: int | None = ...,
        audio_channels: int = ...,
        audio_seconds: float | None = ...,
        start_position: int | None = ...,
        source: str = ...,
        align: str = ...,
        short: str = ...,
        segments: tuple[float, float, float] | None = ...,
        table: tuple[Sequence[int], Sequence[float], Sequence[float]] | None = ...,
        weights: Sequence[float] | None = ...,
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
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def tables(self, steps: int, start: int | None = ..., resolve: bool = ..., shuffle: str | None = ...,
               media_sample: int = ...) -> tuple[_Columns, _Columns]: ...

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
        device: int = ...,
        max_batches_out: int = ...,
        io_limit: int = ...,
        arena_mb: int = ...,
        endpoint: str | None = ...,
        region: str = ...,
        manifest: str | None = ...,
        audio_rate: int | None = ...,
        audio_channels: int = ...,
        audio_seconds: float | None = ...,
        start_position: int | None = ...,
        source: str = ...,
        align: str = ...,
        short: str = ...,
        segments: tuple[float, float, float] | None = ...,
        table: tuple[Sequence[int], Sequence[float], Sequence[float]] | None = ...,
        weights: Sequence[float] | None = ...,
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
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def step(self) -> int: ...
    def next(self) -> _NextClips: ...
    def counters(self) -> dict[str, int]: ...
    def facts(self) -> _VideoFacts: ...

@final
class TensorPlanner:
    def __new__(
        cls,
        uri: str,
        batch: int,
        tensors: Sequence[tuple[str, str, Sequence[int], bool]],
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        items_in_flight: int = ...,
        chunk_mb: int = ...,
        window: int = ...,
        arena_mb: int = ...,
        device: int = ...,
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
        groups: Sequence[int] | None = ...,
        tuning: _TuningKw | None = ...,
        window_lens: Sequence[int] | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def tables(self, steps: int, start: int | None = ..., shuffle: str | None = ...) -> tuple[_Columns, _Columns]: ...

@final
class TensorLane:
    def __new__(
        cls,
        uri: str,
        batch: int,
        tensors: Sequence[tuple[str, str, Sequence[int], bool]],
        seed: int = ...,
        start_step: int = ...,
        dp_size: int = ...,
        dp_rank: int = ...,
        shuffle: str = ...,
        items_in_flight: int = ...,
        chunk_mb: int = ...,
        window: int = ...,
        arena_mb: int = ...,
        device: int = ...,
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
        groups: Sequence[int] | None = ...,
        tuning: _TuningKw | None = ...,
        window_lens: Sequence[int] | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def step(self) -> int: ...
    def next(self) -> _NextTensors: ...

#: AudioLane / AudioPlanner `budget`: (seconds, bucket seconds, quadratic, flush_epochs, padded).
_BudgetArgs: TypeAlias = tuple[float, Sequence[float], float | None, bool, bool]

@final
class AudioPlanner:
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
        device: int = ...,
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
        groups: Sequence[int] | None = ...,
        tuning: _TuningKw | None = ...,
        decoded_pool_mb: int = ...,
        budget: _BudgetArgs | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def epoch_first_step(self, e: int) -> int: ...
    def tables(self, steps: int, start: int | None = ..., shuffle: str | None = ...) -> tuple[_Columns, _Columns]: ...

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
        device: int = ...,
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
        groups: Sequence[int] | None = ...,
        tuning: _TuningKw | None = ...,
        decoded_pool_mb: int = ...,
        budget: _BudgetArgs | None = ...,
    ) -> Self: ...
    @property
    def len(self) -> int: ...
    def io_stats(self) -> str: ...
    def step(self) -> int: ...
    def counters(self) -> dict[str, int]: ...
    def next(self) -> _NextAudio: ...

# PatchLane / PatchPlanner / RowSource take their options as **kw at runtime (read by name in Rust, unknown
# names ignored, None: the default); the stub names the keys Rust reads.

@final
class PatchPlanner:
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
    def epoch_first_step(self, e: int) -> int: ...
    def volume(self, row: int) -> _VolumeInfo: ...
    def tables(self, steps: int, start: int = ...) -> tuple[_PatchColumns, _Columns]: ...

@final
class PatchLane:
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
    def io_stats(self) -> str: ...
    def step(self) -> int: ...
    def counters(self) -> dict[str, int]: ...
    def next(self) -> _NextPatches: ...

@final
class Blob:
    """Read-only zero-copy bytes (buffer protocol): memoryview(blob), np.frombuffer(blob, np.uint8)."""

    def __buffer__(self, flags: int, /) -> memoryview: ...
    def __release_buffer__(self, buffer: memoryview, /) -> None: ...
    def __len__(self) -> int: ...
    def __bytes__(self) -> bytes: ...

@final
class RowSource:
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
    def columns(self) -> list[str]: ...
    def epoch_first_step(self, e: int) -> int: ...
    #: Per step, its uses as (row, position, epoch, copy, seed).
    def steps(self, start: int, count: int) -> list[list[tuple[int, int, int, int, int]]]: ...
    #: Per row, per column: a Blob (bytes with copy=True), None when unreadable.
    def read(self, rows: Sequence[int], columns: Sequence[str] | None = ..., step: int | None = ...,
             copy: bool = ...) -> list[list[Blob | bytes | None]]: ...
    def row_bytes(self, rows: Sequence[int]) -> list[int]: ...
    def io_stats(self) -> str: ...

@final
class AugmentExec:
    def __new__(cls, geo: Sequence[GeoOp], aug: AugSpec, seed: int, *, device: int = ...,
                out_dtype: str = ..., ra: RaSpec | None = ...) -> Self: ...
    def out_size(self, h: int, w: int) -> tuple[int, int]: ...
    def run(self, x: DLPack, frames: int, positions: Sequence[int], column: int, occlude: bool) -> GpuTensor: ...

@final
class GeometricExec:
    def __new__(cls, geo: Sequence[GeoOp], seed: int, *, device: int = ...) -> Self: ...
    def run(self, targets: Sequence[tuple[Role, DLPack]], positions: Sequence[int],
            size: tuple[int, int] | None = ...) -> list[GpuTensor]: ...

@final
class KernelExec:
    def __new__(cls, spec: KernelSpec, seed: int = ..., *, device: int = ...) -> Self: ...
    def stream(self) -> int: ...
    def run(self, inputs: Sequence[DLPack], positions: Sequence[int]) -> list[GpuTensor]: ...

def manifest_open(dir: str, cache_dir: str | None = ...) -> int: ...
def build_pack(root: str, out: str, shuffle_seed: int | None = ...) -> int: ...
def encode_blob(data: bytes, filter: str = ..., elem: int = ..., width: int = ..., height: int = ...,
                chunk: int = ..., level: int = ...) -> bytes: ...
def decode_blob(data: bytes) -> bytes: ...
def set_debug(log: bool | None = ..., verify: bool | None = ..., no_skip: bool | None = ...) -> None: ...
def inject_failures(io_rows: Sequence[int] = ..., decode_rows: Sequence[int] = ...) -> None: ...
def png_to_fbzc(png: bytes, level: int = ...) -> bytes: ...
#: (height, width, packed RGB bytes).
def decode_lossless(data: bytes, format: str = ...) -> tuple[int, int, bytes]: ...
def trace_start(max_events: int) -> None: ...
#: (spans, dropped).
def trace_dump(path: _Path) -> tuple[int, int]: ...
def trace_record(name: str, t0_ns: int, t1_ns: int) -> None: ...
def nvtx_enabled() -> bool: ...
def nvtx_push(name: str) -> None: ...
def nvtx_pop() -> None: ...
def quiesce() -> None: ...

"""forebay: fast, framework-agnostic multimodal data loading for GPU training.

    import forebay
    ds = forebay.Dataset("s3://bucket/imagenet.lance")
    plan = forebay.Plan(ds, global_batch_size=256, seed=0)
    pipe = (forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
            .to_torch("cuda:0"))
    for step, batch in pipe.steps():    # batch["image"]: uint8 [256, 3, 224, 224] on the GPU
        ...
    state = pipe.state_dict()            # {"step": ...}: exact resume with load_state_dict

Batches are made by native threads and handed over whole; the consumer's CUDA stream waits on each
batch's ready event (no host synchronisation). Without a GPU, `.to_numpy()` (also the default when
no `to_*()` is called) or `.to_torch("cpu")` run the engines on the CPU: host batches, no CUDA
touched.
"""

from __future__ import annotations

from enum import StrEnum

import inspect as _inspect
import atexit
import contextlib
import datetime
import functools
import collections
import math
import os
import re
import warnings
import weakref
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
import dataclasses
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    NamedTuple,
    NoReturn,
    NotRequired,
    Protocol,
    Self,
    TypeAlias,
    TypedDict,
    Unpack,
    cast,
    runtime_checkable,
)

import numpy as np
from numpy.typing import ArrayLike

from forebay import _forebay
from forebay import options as _options
from forebay import _routing
from forebay import _telemetry, _trace
from forebay.keys import (
    _CAUSE,
    _LIKE,
    _LOST,
    _ZEROED,
    AudioKey,
    ImageKey,
    Meta,
    PatchKey,
    TokenKey,
    VideoKey,
    _copy_key,
    camera_key,
    length_of,
    meta_of,
    offsets_of,
)
from forebay.options import (
    AUTO_ON,
    DECODE_ON,
    JPEG_ON,
    frozen,
    Blobs,
    Blocks,
    Documents,
    DocumentOrder,
    DocumentPacking,
    FIM,
    Codec,
    Coords,
    Crop as _Crop,
    On,
    Dist,
    Draws,
    DType,
    DTypeArg,
    EpochLength,
    EraseMode,
    Fit,
    ImageFormat,
    Interpolation,
    Last,
    MixupMode,
    Multi,
    OnError,
    OnFailure,
    Reads,
    Spread,
    VALUES,
    Role,
    RulePolicy,
    Runs,
    Short,
    Shuffle,
    SourceKind,
    VideoDecode,
    VideoOutput,
    ShuffleSpec,
    check_option,
    dtype_of,
    shuffle_of,
)
from forebay.options import Align as _Align, VideoCrop as _VideoCrop
from forebay.errors import FailedSample, ReadFailed, Stage, StepFailed, TooManyFailures, listing
from forebay.capabilities import capabilities, gpu_available
from forebay._clips import FrameClips
from forebay import units as _units_mod
from forebay.units import (
    Anywhere,
    Even,
    Keyframe,
    RowTime,
    BucketMetric,
    Budget,
    Buckets,
    RandomRows,
    RandomSize,
    Point,
    ByClass,
    CenterView,
    Clips,
    Foreground,
    Grid,
    Patches,
    RowAt,
    RowOffsets,
    Rows,
    Spans,
    ThreeViews,
    Tile,
    TokenWindows,
)
from forebay.sources import (
    Audio,
    Bytes,
    ClipAudio,
    Fields,
    Image,
    Python,
    Target,
    Tensor,
    Text,
    Tokens,
    Video,
)
from forebay._decode import Decoder
from forebay._checks import at_least, fraction, from_zero, whole
from forebay._paths import location
from forebay._typing import Array, Batch, I64, JSON, NDArray

if TYPE_CHECKING:
    import torch
    from torch.distributed.device_mesh import DeviceMesh

    from forebay.heatmap import HeatmapStage
    from forebay.mosaic import MosaicStage

    from forebay._decode import Decoded
    from forebay._forebay import CpuPool
    from forebay._media import MediaPlan
    from forebay._outputs import Output
    from forebay.annotations import Attributes
    from forebay.resources import Resources
    from forebay.token_budget import TokenBudget
    from forebay._arrays import Library
    from forebay.check import CheckReport
    from forebay.explain import Report
    from forebay.pixels import PixelNormalize
    from forebay.plan_view import Ceiling, EstimateKw, PlanView
    from forebay.quality import PlanQuality
    from forebay.python_stage import Sample, Worker, _Python
    from forebay.sources import Source
    from forebay.kernel import Kernel
    from forebay.spec import Rule, UnitAttributes
    from forebay.types import PipelineStats, ResumeState
    from forebay.quality import Across
    from forebay.tradeoffs import Candidate, Tradeoffs, TradeoffRow
    from forebay._windows import Windowed

#: A device as to_torch takes it: a CUDA index, "cuda" / "cuda:N" / "cpu" or a torch.device.
_DeviceArg: TypeAlias = "int | str | torch.device"
#: Lane / planner constructor kwargs (forebay._forebay); the constructor checks each key.
_LaneKw: TypeAlias = dict[str, Any]
#: What pipelined helper threads hand over: (item, state to restore or "error", ready event).
_Handoff: TypeAlias = "tuple[object, dict[str, Any] | str | None, torch.cuda.Event | None]"
#: A lane planner (_planner): what the plan view and epoch bounds read.
_Planner: TypeAlias = (
    _forebay.RowSource
    | _forebay.PatchPlanner
    | _forebay.TensorPlanner
    | _forebay.VideoPlanner
    | _forebay.AudioPlanner
    | _forebay.ImagePlanner
    | _forebay.TokenPlanner
    | _forebay.SetPlanner
)
#: (step, batch): a Batch, a Batch per device, or what `.python(collate=)` returns.
_Step: TypeAlias = tuple[int, Any]
#: A running pipeline's batches (a generator: closed to release the lanes).
_Gen: TypeAlias = Generator[_Step, None, None]


def VideoDecoder(
    codec: Codec = Codec.H264,
    output: VideoOutput = VideoOutput.RGB,
    size: tuple[int, int] | None = None,
    device: int = 0,
) -> _forebay.VideoDecoder:
    """Decode an H.264 or HEVC elementary stream on the GPU with NVDEC.

    Pass the stream's bytes to `feed(bytes)`, and call `finish()` at the end; both return the frames
    decoded so far. Each frame can be consumed once, without a copy, with an array library's
    `from_dlpack`. Creating the decoder compiles the GPU kernels for this GPU first, as building a
    pipeline does.

    Args:
        codec: `forebay.Codec.H264` or `forebay.Codec.HEVC`.
        output: The frame layout: `forebay.VideoOutput.RGB` gives `(H, W, 3)`, `RGB_PLANAR` gives
            `(3, H, W)`, and `NV12` gives the decoder's native format.
        size: The `(width, height)` to resize to. `None` keeps the stream's size.
        device: The CUDA device index.

    Returns:
        The decoder."""
    from forebay.kernels import ensure_compiled

    ensure_compiled(device)
    codec = Codec.of_any(codec, "VideoDecoder(codec=)", (Codec.H264, Codec.HEVC))
    output = VideoOutput.of(output, "VideoDecoder(output=)")
    return _forebay.VideoDecoder(codec.value, output.value, size, device)


from forebay.annotations import attributes
from forebay import _working  # noqa: E402
from forebay import index  # noqa: E402
from forebay import log  # noqa: E402
from forebay import writer  # noqa: E402
from forebay import gop, kinds, priming, sizing, text  # noqa: E402
from forebay.priming import prime
from forebay.tuning import Tuning, tune
from forebay.geometric import HFlip, RandomAffine, RandomCrop, RandomScale, VFlip
from forebay.sizing import (
    CenterCrop,
    CropBox,
    Fused,
    Pad,
    RandomResizedCrop,
    Resize,
    ResizeShortestEdge,
)
from forebay import schema as _schema
from forebay.augment import (
    BoxBlur,
    ColorJitter,
    GaussianBlur,
    Grayscale,
    Normalize,
    Occlude,
    RandomErasing,
    RandomGamma,
    RandomGrayscale,
    RandomNoise,
    RandomSolarize,
)
from forebay.randaugment import RandAugment
from forebay.heatmap import Heatmaps
from forebay.masks import BlockMasks

if hasattr(_forebay, "quiesce"):
    import atexit as _atexit

    # (executors release their last inputs while Python can still run deleters: see quiesce)
    _atexit.register(_forebay.quiesce)
from forebay.mixup import Mixup
from forebay.mosaic import Mosaic

#: Ops run in this order: geometric, RandAugment, ColorJitter, RandomGrayscale, RandomGamma,
#: GaussianBlur / BoxBlur, RandomSolarize, RandomNoise, Grayscale, Normalize, RandomErasing,
#: Occlude.
_GeometricOp: TypeAlias = RandomScale | RandomCrop | HFlip | VFlip | RandomAffine
_AugmentOp: TypeAlias = (
    RandomScale
    | RandomCrop
    | HFlip
    | VFlip
    | RandomAffine
    | RandAugment
    | ColorJitter
    | RandomGrayscale
    | RandomGamma
    | GaussianBlur
    | BoxBlur
    | RandomSolarize
    | RandomNoise
    | Grayscale
    | Normalize
    | RandomErasing
    | Occlude
)
#: What .transform takes: the sizing transforms (forebay.sizing), then the ops above.
_TransformOp: TypeAlias = (
    CropBox | Resize | CenterCrop | RandomResizedCrop | ResizeShortestEdge | Pad | _AugmentOp
)
from forebay import text as _text  # noqa: F401
from forebay.spec import (
    Balance,
    Distinct,
    Homogeneous,
    Mixture,
    PerBatch,
    RepeatFactor,
    Schedule,
    Term,
    Weight,
)
from forebay.spec import Intervals as _Intervals, TimeWindows as _TimeWindows


def _dist_version() -> str:
    """The installed distribution's version (PEP 440, as pip shows it), else the extension's own."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("forebay")
    except PackageNotFoundError:
        return str(_forebay.__version__)


__version__ = _dist_version()

__all__ = [
    "__version__",
    "index",
    "keys",
    "Batch",
    "Epochs",
    "trace",
    "add_to_torch_trace",
    "debug",
    "Tuning",
    "tune",
    "prime",
    "Resize",
    "CenterCrop",
    "RandomResizedCrop",
    "ResizeShortestEdge",
    "CropBox",
    "Pad",
    "RandomScale",
    "RandomCrop",
    "HFlip",
    "VFlip",
    "RandomAffine",
    "ColorJitter",
    "RandomGrayscale",
    "RandomGamma",
    "GaussianBlur",
    "BoxBlur",
    "RandomNoise",
    "RandomSolarize",
    "Grayscale",
    "Normalize",
    "RandomErasing",
    "Occlude",
    "RandAugment",
    "Mixup",
    "Mosaic",
    "Budget",
    "Pixels",
    "Dataset",
    "Pack",
    "Plan",
    "Order",
    "StorageWindow",
    "capabilities",
    "gpu_available",
    "Pipeline",
    "source_rows",
    "row_keys",
    "attributes",
    "Balance",
    "Mixture",
    "Schedule",
    "Spread",
    "RepeatFactor",
    "Weight",
    "Distinct",
    "Homogeneous",
    "PerBatch",
    "Rows",
    "Clips",
    "Spans",
    "Patches",
    "Grid",
    "TokenWindows",
    "Tile",
    "ThreeViews",
    "CenterView",
    "RowOffsets",
    "RowAt",
    "Anywhere",
    "Keyframe",
    "Even",
    "RowTime",
    "Foreground",
    "ByClass",
    "Buckets",
    "RandomRows",
    "RandomSize",
    "Point",
    "BucketMetric",
    "Image",
    "Video",
    "ClipAudio",
    "Audio",
    "Tokens",
    "Text",
    "Target",
    "Tensor",
    "Fields",
    "Bytes",
    "Python",
    "data_parallel",
    "Shuffle",
    "Last",
    "Runs",
    "Blocks",
    "Documents",
    "DocumentOrder",
    "DocumentPacking",
    "FIM",
    "RulePolicy",
    "Multi",
    "SourceKind",
    "On",
    "ImageFormat",
    "Draws",
    "EpochLength",
    "Interpolation",
    "Short",
    "VideoDecode",
    "Fit",
    "VideoOutput",
    "OnError",
    "OnFailure",
    "Blobs",
    "DType",
    "Dist",
    "EraseMode",
    "MixupMode",
    "Coords",
    "Codec",
    "Role",
    "Reads",
    "Heatmaps",
    "BlockMasks",
    "VideoDecoder",
    "Decoder",
]

#: The submodules a user reaches through `forebay.`: what `dir(forebay)` lists besides `__all__`.
#: Those that `import forebay` does not load are loaded when they are first read.
_SUBMODULES = (
    "annotations",
    "augment",
    "errors",
    "geometric",
    "gop",
    "index",
    "ingest",
    "kernel",
    "kernels",
    "kinds",
    "log",
    "options",
    "priming",
    "quality",
    "random",
    "resources",
    "sizing",
    "sql",
    "text",
    "tuning",
    "types",
    "units",
    "writer",
)
#: Submodules that hold what other calls return (reports, schemas) or names that are at the top
#: level too; `dir(forebay)` leaves them out.
_UNLISTED = (
    "check",
    "explain",
    "host",
    "plan_view",
    "python_stage",
    "schema",
    "sources",
    "token_budget",
    "tradeoffs",
)


def __dir__() -> list[str]:
    """List the public API: `__all__` and the submodules, not names imported for internal use."""
    return sorted({*__all__, *_SUBMODULES})


if TYPE_CHECKING:
    from forebay import (
        check,
        explain,
        ingest,
        kernels,
        plan_view,
        python_stage,
        quality,
        resources,
        sql,
        token_budget,
        tradeoffs,
        types,
    )
else:
    # (hidden from type checkers, which would take any `forebay.X` for a name that exists)
    def __getattr__(name: str) -> Any:
        if name in _SUBMODULES or name in _UNLISTED:
            import importlib

            return importlib.import_module(f"forebay.{name}")
        raise AttributeError(f"module 'forebay' has no attribute {name!r}")


def data_parallel(mesh: DeviceMesh, data: Sequence[str]) -> tuple[int, int]:
    """Return this process's data-parallel size and rank, from a torch `DeviceMesh`.

    ```python
    mesh = init_device_mesh("cuda", (2, 4), mesh_dim_names=("dp", "tp"))
    size, rank = forebay.data_parallel(mesh, ["dp"])
    plan = forebay.Plan(ds, global_batch_size=256, world_size=size, rank=rank)
    ```

    Processes that differ only along the other dimensions, such as tensor parallelism, get the same
    data.

    Args:
        mesh: The device mesh.
        data: The names of the dimensions that split the data.

    Returns:
        `(world_size, rank)`."""
    size, idx = 1, 0
    coord = mesh.get_coordinate()
    # This rank is in the mesh.
    assert coord is not None
    for i, name in enumerate(mesh.mesh_dim_names or ()):
        if name in data:
            n = mesh.size(i)
            idx, size = idx * n + coord[i], size * n
    return size, idx


#: The dtypes a lane delivers a field in; others widen to the next that holds all values (`_WIDER`).
_FIELD_DTYPES = frozenset(
    {"bool", "uint8", "int16", "uint16", "int32", "int64", "float16", "float32", "float64"}
)
_WIDER = {"int8": "int16", "uint32": "int64", "uint64": "int64"}


def _as_written(name: str, args: Sequence[object]) -> str:
    """A stage as the caller wrote it: its name and settings."""
    return f"{name}({', '.join(map(repr, args))})"


def _built_in(stage: object) -> bool:
    """Whether a map stage is forebay's own, rather than a `.map` function."""
    from forebay._offsets import Offsets
    from forebay.augment import Augment
    from forebay.geometric import FollowCrops, Geometric
    from forebay.heatmap import HeatmapStage
    from forebay.kernel import KernelStage
    from forebay.masks import BlockMaskStage
    from forebay.mixup import MixupStage
    from forebay.mosaic import MosaicStage
    from forebay.pixels import PixelNormalize

    return isinstance(
        stage,
        (
            Geometric,
            FollowCrops,
            Augment,
            Offsets,
            MosaicStage,
            KernelStage,
            HeatmapStage,
            BlockMaskStage,
            MixupStage,
            PixelNormalize,
        ),
    )


def _resolve_fields(pipe: Pipeline) -> dict[str, NDArray]:
    """{name: per-row values} of the pipeline's fields, in the delivered dtypes.

    Values are per unit under Intervals / TimeWindows.
    A dataset's own number and bool column keeps the dtype it was written with; a category is its
    int64 codes; an annotation's number is float64. int8, uint32 and uint64, which not every array
    library carries, widen to int16 and int64. An integer column with nulls is its values, with the
    field's `missing=` at each null (False for a bool column), plus a bool field
    `forebay.keys.is_null_of(name)`, True at each null. A category's missing values are `missing=`.

    Raises:
        ValueError: A field is unknown, a tags attribute, a uint64 column with values past int64, or
            its dtype cannot hold `missing=` where a value is missing."""
    from forebay._units import filled
    from forebay.keys import is_null_of

    attrs = pipe._unit_attributes() or pipe._attributes()
    out: dict[str, NDArray] = {}
    lists = _list_fields(pipe)
    missing = dict(pipe._missing)
    for n in pipe._fields:
        if n in lists:
            continue
        if n not in attrs:
            raise ValueError(f"fields: unknown attribute {n!r} (have {sorted(attrs.keys())})")
        kind = attrs.kinds[n]
        if kind is _options.AttrKind.TAGS:
            raise ValueError(
                f"fields: {n!r} is a tags attribute (several values per row); not deliverable yet"
            )
        col = (
            attrs.stored[n]
            if n in attrs.stored
            else attrs[n].astype(np.int64)
            if kind is _options.AttrKind.CATEGORY
            else attrs[n]
        )
        null = (
            np.ma.getmaskarray(col)
            if isinstance(col, np.ma.MaskedArray) and col.dtype.kind in "biu"
            else None
        )
        v = np.asarray(np.ma.getdata(col))
        dt = _WIDER.get(v.dtype.name, v.dtype.name)
        if dt not in _FIELD_DTYPES:
            raise ValueError(f"fields: {n!r} has dtype {v.dtype}, which a batch cannot carry")
        if v.dtype.name == "uint64" and len(v) and int(v.max()) > np.iinfo(np.int64).max:
            raise ValueError(
                f"fields: {n!r} is uint64 with values past int64, which a batch cannot carry"
            )
        out[n] = np.ascontiguousarray(v, dt)
        fill = missing.get(n, -1)
        if null is not None:
            out[n] = filled(n, out[n], null, fill)
        elif kind is _options.AttrKind.CATEGORY and n not in attrs.stored and fill != -1:
            out[n] = filled(n, out[n], out[n] < 0, fill)
        if null is not None:
            out[is_null_of(n)] = np.ascontiguousarray(null, bool)
    return out


def _list_fields(pipe: Pipeline) -> dict[str, tuple[NDArray, I64]]:
    """{name: (values, offsets)} of the pipeline's fields that are list columns of the manifest.

    Each is every row's list end to end (`values`, in the dtype the lists were written with, widened
    as `_resolve_fields` widens, or as a `forebay.Tensor` of the column reads it) and `offsets`, one
    more than the rows, from 0: row `r`'s list is `values[offsets[r]:offsets[r + 1]]`. A missing
    list is an empty one.

    Raises:
        ValueError: A list column's values have a dtype a batch cannot carry, or a `Tensor` of one
            reads rows that its lists do not hold, or pads to fewer rows than its longest list."""
    if not pipe._fields:
        return {}
    # Cached as (names looked at, lists): a lane's sub-pipeline shares the state, may deliver fewer.
    cache: tuple[frozenset[str], dict[str, tuple[NDArray, I64]]] | None = pipe._state.get(
        "_list_fields"
    )
    if cache is not None and cache[0] >= set(pipe._fields):
        return {n: v for n, v in cache[1].items() if n in pipe._fields}
    out: dict[str, tuple[NDArray, I64]] = {}
    src = pipe.plan.dataset
    # An attribute is never a list column: only other names need the manifest's columns.
    try:
        attrs = pipe._unit_attributes() or pipe._attributes()
        names = [n for n in pipe._fields if n not in attrs]
    except (FileNotFoundError, KeyError, ValueError):
        names = list(pipe._fields)
    if names and isinstance(src, Dataset) and src.kind is SourceKind.MANIFEST:
        from forebay.annotations import _manifest_scalars

        table = _manifest_scalars(src, text=False)
        for n in names:
            col = table.get(n)
            if not (isinstance(col, np.ndarray) and col.dtype == object):
                continue
            parts = [np.asarray(x) for x in col]
            if any(p.dtype.kind not in "biuf" for p in parts):
                continue
            held = [p.dtype for p in parts if p.size]
            dt = np.result_type(*held) if held else np.dtype(np.int64)
            name = _WIDER.get(dt.name, dt.name)
            if name not in _FIELD_DTYPES:
                raise ValueError(f"fields: {n!r} holds lists of {dt}, which a batch cannot carry")
            read = next((s for s in pipe._lists if s.column == n), None)
            if read is not None:
                name = read.dtype
                parts = [_rows_of_list(read, r, p) for r, p in enumerate(parts)]
            values = (
                np.concatenate([p.astype(name, copy=False) for p in parts])
                if parts
                else np.empty(0, name)
            )
            offsets = np.zeros(len(parts) + 1, np.int64)
            np.cumsum([len(p) for p in parts], out=offsets[1:])
            out[n] = (np.ascontiguousarray(values, name), offsets)
    pipe._state["_list_fields"] = (frozenset(pipe._fields), out)
    return out


def _rows_of_list(read: _ListColumn, row: int, values: NDArray) -> NDArray:
    """Row `row`'s list as the rows `read` asks for.

    Raises:
        ValueError: The list does not hold whole rows, or more of them than `pad`."""
    per = math.prod(read.row)
    if values.size % per:
        raise ValueError(
            f"Pipeline: forebay.Tensor({read.column!r}): row {row} of the dataset holds "
            f"{values.size} numbers, not whole rows of shape {read.row}"
        )
    out = values.reshape(-1, *read.row)
    if read.pad is not None and len(out) > read.pad:
        raise ValueError(
            f"Pipeline: forebay.Tensor({read.column!r}, pad={read.pad}): row {row} of the dataset "
            f"has {len(out)} rows; pad to at least the longest sample's"
        )
    return out


def _gather_lists(values: NDArray, offsets: I64, rows: I64) -> tuple[NDArray, I64, I64]:
    """`rows`' lists end to end: `(values, offsets, lengths)`, with len(rows) + 1 offsets from 0."""
    lens = offsets[rows + 1] - offsets[rows]
    out = np.zeros(len(rows) + 1, np.int64)
    np.cumsum(lens, out=out[1:])
    idx = np.repeat(offsets[rows] - out[:-1], lens) + np.arange(int(out[-1]), dtype=np.int64)
    return values[idx], out, lens


def _draws_of(draws: Draws, seed: int, units: Any, epochs: Any, positions: Any) -> I64:
    """Return each sample's draw key (`batch["draw"]`).

    See [`forebay.random.draw_keys`][forebay.random.draw_keys]."""
    from forebay.random import draw_keys

    return draw_keys(seed, positions, draws, units, epochs)


def _draw_keys(draws: Draws, seed: int, b: Batch) -> I64:
    """`_draws_of` for a batch: its units (else rows), epochs and positions."""
    return _draws_of(draws, seed, b["unit"] if "unit" in b else b["row"], b["epoch"], b["position"])


#: List fields that look like coordinates in an image.
_COORDINATES = re.compile(r"(^|_)(bbox|box|point|keypoint|landmark|polygon)(e?s)?($|_)", re.I)


class _ListColumn(NamedTuple):
    """A list column of the manifest read as an array of rows (`forebay.Tensor` of one)."""

    column: str
    dtype: str
    #: One row's shape.
    row: tuple[int, ...]
    #: Pad each sample to this many rows.
    pad: int | None


class _ViewCommon(TypedDict):
    """The PlanView arguments every engine's plan view shares."""

    dataset_dir: str
    batch: int
    ceiling: Ceiling | None


class _Lane(Protocol):
    """What every engine (and planner-backed row source) offers: its IO summary, `stop` and `close`.

    `stop` signals the engine without waiting for it (engines without a stop handle do nothing);
    `close` frees it at once (threads, buffers and device memory) and raises an error that arrived
    after its last batch; every later call raises. Counters and facts exist on the engines that keep
    them (read through _LaneSnapshot)."""

    def io_stats(self) -> str: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class _CountingLane(_Lane, Protocol):
    """An engine that keeps counters (every engine but the tensor engine and row sources)."""

    def counters(self) -> dict[str, int]: ...


@runtime_checkable
class _FactsLane(_CountingLane, Protocol):
    """An engine that also reports facts about its data (the video engine)."""

    def facts(self) -> _forebay._VideoFacts: ...


#: `Pipeline._state` key of the progress proposed with a batch, committed on delivery.
_NEXT_STEP = "_next_step"
#: Samples per block of a mixture: each block holds each group's share exactly.
_MIX_BLOCK = 4096


class _Stats(TypedDict):
    """Iteration progress (pipe._state["stats"]): what stats() and explain() read."""

    steps: int
    samples: int
    #: The wait and the step of every batch after the first, which includes start-up.
    times: _forebay.LoopTimes
    #: Seconds the consumer waited for batches, in total.
    wait_s: float
    #: Of the waits after which the training step's GPU work was checked (`_timed_loop`), the
    #: seconds in total, and of those during which that work never ran out.
    checked_s: NotRequired[float]
    busy_s: NotRequired[float]
    lanes: list[_Lane]
    t0: float
    last: float
    #: Time and samples at the first batch (planning, lane start-up).
    first: NotRequired[float]
    first_samples: NotRequired[int]
    #: The wait for the first batch (start-up), left out of the steady-state wait.
    first_wait: NotRequired[float]
    #: Monotonic ns at the end of the consumer's last step (tracing only).
    step_ns: NotRequired[int]
    #: Failed samples so far (absent until the first).
    failures: NotRequired[int]
    #: Two (samples, failures) so far, from which the newest samples' failure rate is counted.
    failure_marks: NotRequired[list[tuple[int, int]]]
    #: Set once the loop has warned of its failure rate.
    failures_warned: NotRequired[bool]
    #: The join of several engines, whose delivery thread runs stages.
    join: NotRequired[_forebay.Join]
    #: Per map stage: (host ns, calls).
    map_ns: NotRequired[dict[str, tuple[int, int]]]
    #: Seconds before the first batch (explain's steady-state view).
    startup: NotRequired[float]
    #: A token lane's loss mask: per source, the supervised targets and the target slots delivered.
    supervised: NotRequired[NDArray]
    target_slots: NotRequired[NDArray]


class _LaneSnapshot:
    """A finished engine's counters, facts and IO summary (what stats() / explain() read)."""

    _c: dict[str, int]
    #: A video lane's facts; other lanes keep none.
    _f: _forebay._VideoFacts
    _io: str
    _stages: list[tuple[str, int, int]]

    def __init__(self, lane: _Lane) -> None:
        if isinstance(lane, _LaneSnapshot):
            self._c, self._f, self._io = lane._c, lane._f, lane._io
            self._stages = lane._stages
            return

        # Returns a counters / facts / io_stats result; None once closed.
        def get(name: str, default: Any) -> Any:
            try:
                return getattr(lane, name)() if hasattr(lane, name) else default
            except RuntimeError:
                return default

        self._c, self._f, self._io = get("counters", {}), get("facts", {}), get("io_stats", "")
        self._stages = get("stage_times", [])

    def counters(self) -> dict[str, int]:
        return dict(self._c)

    def facts(self) -> _forebay._VideoFacts:
        return self._f.copy()

    def io_stats(self) -> str:
        return str(self._io)

    def stage_times(self) -> list[tuple[str, int, int]]:
        return self._stages

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


def _lane_fields(pipe: Pipeline, by_unit: bool = False) -> list[_forebay._FieldArg] | None:
    """Return the pipeline's fields as an engine's `fields=` argument (None when there are none).

    Each column's values as bytes and its dtype's name, which the engine gathers and places with
    every batch; a list column adds its offsets and the keys of the batch's offsets and lengths.
    `by_unit`: the engine indexes fields by the plan's units, so a list column holds each unit's
    row's list."""
    if not pipe._fields:
        return None

    out: list[_forebay._FieldArg] = [
        (n, v.view(np.uint8), v.dtype.name, None) for n, v in _resolve_fields(pipe).items()
    ]
    lists = _list_fields(pipe)
    pads = {s.column: s.pad for s in pipe._lists}
    ua = pipe._unit_attributes() if by_unit and lists else None
    for n, (values, offsets) in lists.items():
        if ua is not None:
            values, offsets, _ = _gather_lists(values, offsets, np.asarray(ua.row, np.int64))
        out.append(
            (
                n,
                values.reshape(-1).view(np.uint8),
                values.dtype.name,
                (
                    np.ascontiguousarray(offsets, np.int64).view(np.uint8),
                    offsets_of(n),
                    length_of(n),
                    values.shape[1:],
                    pads.get(n),
                ),
            )
        )
    return out or None


def _list_gather(pipe: Pipeline, by_unit: bool = False) -> _forebay.FieldGather | None:
    """The native gather of the pipeline's list fields; None when it has none.

    For an engine that assembles its batches in Python, or a join of engines. `by_unit`: indexed by
    unit (see `_lane_fields`)."""
    args = [a for a in _lane_fields(pipe, by_unit=by_unit) or [] if a[3] is not None]
    return _forebay.FieldGather(args) if args else None


def _gathered(g: _forebay.FieldGather, rows: I64, valid: int | None = None) -> dict[str, NDArray]:
    """{key: host array} of the fields `g` gathers for `rows`.

    The rows from `valid` on (padding) hold empty lists. Trace span `python.lists.gather`."""
    t0 = _trace.start()
    got = g.gather(rows, len(rows) if valid is None else int(valid))
    out = {k: np.frombuffer(b, np.dtype(dt)).reshape(shape) for k, b, dt, shape in got}
    _trace.end("python.lists.gather", t0)
    return out


def _nvcomp_path() -> str | None:
    """The nvCOMP library of the nvidia-libnvcomp wheel, or None if it is not installed."""
    import glob
    import importlib.util
    import os
    import sys

    try:
        spec = importlib.util.find_spec("nvidia.libnvcomp")
    except ModuleNotFoundError:
        # No `nvidia` namespace package at all.
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    root = list(spec.submodule_search_locations)[0]
    if sys.platform == "win32":
        libs = sorted(glob.glob(os.path.join(root, "bin", "nvcomp64_*.dll")))
    else:
        libs = sorted(
            glob.glob(os.path.join(root, "lib64", "libnvcomp.so.*"))
            + glob.glob(os.path.join(root, "lib", "libnvcomp.so.*"))
        )
    libs = [p for p in libs if "_cpu" not in os.path.basename(p)]
    return libs[0] if libs else None


def _checked(p: Pipeline) -> Pipeline:
    """`p` with its start-time checks marked done (sub-pipelines of an already checked one)."""
    p._state["_checked"] = True
    return p


def _cuda_event() -> torch.cuda.Event:
    import torch

    return torch.cuda.Event()  # type: ignore[no-untyped-call]  # (torch's Event constructor is unannotated)


def _cuda_stream(device: int | torch.device) -> torch.cuda.Stream:
    import torch

    return torch.cuda.Stream(device)  # type: ignore[no-untyped-call]  # (torch's Stream constructor is unannotated)


def _batch_tensors(x: object, is_array: Callable[[object], bool]) -> Iterator[Array]:
    """The arrays in a batch (dicts, lists, tuples; `is_array`: the library's test).

    Lists are
    descended only when they hold arrays: a batch's per-sample lists (rows, positions, captions)
    were walked element by element on every batch (2.8 ms per batch of 256 on image_cls)."""
    if is_array(x):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _batch_tensors(v, is_array)
    elif (
        isinstance(x, (list, tuple))
        and x
        and (is_array(x[0]) or isinstance(x[0], (dict, list, tuple)))
    ):
        for v in x:
            yield from _batch_tensors(v, is_array)


def _device_index(device: _DeviceArg | None) -> int | None:
    """The CUDA ordinal of `device`, or None for the CPU.

    `device` is "cuda:1", "cuda", 1 or a torch.device for a GPU; None, "cpu" or "cpu:0" for the CPU.
    Without importing torch (configuring a pipeline does not need it; iterating does)."""
    if device is None or isinstance(device, int):
        return device
    if isinstance(device, str):
        # torch's "cpu:0" is the CPU.
        if device == "cpu" or device.startswith("cpu:") and device[4:].isdigit():
            return None
        if device == "cuda":
            return 0
        if device.startswith("cuda:") and device[5:].isdigit():
            return int(device[5:])
        raise ValueError(
            f"device: 'cuda', 'cuda:N', 'cpu', 'cpu:N', an index or a torch.device, got {device!r}"
        )
    if getattr(device, "type", "cuda") == "cpu":
        return None
    return getattr(device, "index", None) or 0


def _nvidia_lib(name: str) -> str | None:
    """Library `name` (nvjpeg2k, nvtiff) from NVIDIA's wheel, or None (the loader's path).

    The wheels (nvidia-nvjpeg2k-cu13, nvidia-nvtiff-cu13) hold it in nvidia/NAME/lib (Windows:
    bin)."""
    import glob
    import importlib.util
    import os
    import sys

    sub, pattern = (
        ("bin", f"{name}_*.dll") if sys.platform == "win32" else ("lib", f"lib{name}.so.*")
    )
    try:
        spec = importlib.util.find_spec(f"nvidia.{name}")
    except (ImportError, ValueError):
        spec = None
    for root in (spec.submodule_search_locations or []) if spec is not None else []:
        libs = sorted(glob.glob(os.path.join(root, sub, pattern)))
        if libs:
            return libs[0]
    return None


def _nvjpeg_path() -> str | None:
    """Libnvjpeg from NVIDIA's wheel or torchvision, or None (the loader's path: the CUDA toolkit).

    Checks nvidia-nvjpeg (`nvidia/nvjpeg/lib` for CUDA 12, `nvidia/cu13/lib` for CUDA 13; Windows:
    `nvidia/nvjpeg/bin`, `nvidia/cu13/bin/x86_64`), then `torchvision.libs`."""
    import glob
    import importlib.util
    import os
    import sys

    found = (
        (("bin", "nvjpeg64_*.dll"), (os.path.join("bin", "x86_64"), "nvjpeg64_*.dll"))
        if sys.platform == "win32"
        else (("lib", "libnvjpeg.so.*"),)
    )

    for mod in ("nvidia.nvjpeg", "nvidia.cu13"):
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        if spec is None or not spec.submodule_search_locations:
            continue
        for root in spec.submodule_search_locations:
            for sub, pattern in found:
                libs = sorted(glob.glob(os.path.join(root, sub, pattern)))
                if libs:
                    return libs[0]
    tv_patterns = ("nvjpeg64*.dll",) if sys.platform == "win32" else ("libnvjpeg*.so.*",)
    try:
        spec = importlib.util.find_spec("torchvision")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.submodule_search_locations:
        for root in spec.submodule_search_locations:
            libs_dir = os.path.join(os.path.dirname(root), "torchvision.libs")
            for pattern in tv_patterns:
                libs = sorted(glob.glob(os.path.join(libs_dir, pattern)))
                if libs:
                    return libs[0]
    return None


def _volume_frame_kb(source: Dataset | Pack) -> int:
    """FBZC frame size of a volume dataset's chunks (its volumes.arrow), else 64 KiB."""
    from forebay import _table

    try:
        from forebay import _manifest as M

        ep = getattr(source, "endpoint", None)
        t = _table.read(
            M.manifest_path(source._root.rstrip("/") + "/_forebay", ep) + "/volumes.arrow", ep
        )
    except FileNotFoundError:
        return 64
    return int(t["frame_kb"][0]) if "frame_kb" in t else 64


def _stored_pixels(
    source: Dataset | Pack | None, column: str, values: bool = False
) -> tuple[int, bool, DType]:
    """The channels, whether the last is alpha, and the dtype the first image of `column` stores.

    From its header. `values`: read as a mask, whose palette image stores one channel.

    Raises:
        ValueError: There is no manifest to read the image from, or its header is not one forebay
            reads."""
    from forebay.priming import _obj_uri, _read
    from forebay._manifest import objects_at, read_manifest

    if source is None:
        raise ValueError(
            "Pixels(channels=None): the pipeline has no dataset to read the first image from"
        )
    rows, objs, meta = read_manifest(source._root, getattr(source, "endpoint", None))
    if f"{column}_object" not in rows or rows.num_rows == 0:
        raise ValueError(
            f"Pixels(channels=None): no images in column {column!r} to read the channels from"
        )
    objs = objects_at(objs, meta["dataset_uri"], source._root)
    obj, off, ln = (int(np.asarray(rows[f"{column}_{k}"])[0]) for k in ("object", "offset", "len"))
    data = _read(_obj_uri(source._root, objs[obj]), off, ln, getattr(source, "endpoint", None))
    _, _, channels, alpha, depth = _forebay.image_info(data, values)
    return channels, alpha, next(d for d, w in _PIXEL_DTYPES.items() if w == depth)


def _decompress_args(im: _Image, cuda: bool = True) -> _LaneKw:
    """gpu_decompress / nvcomp_lib for an image engine from .image(decompress=); cuda=False: CPU."""
    x = im.clips.extra if im.clips else None
    uses = im.format is ImageFormat.FBZC or (x is not None and x.codec is Codec.FBZC)
    if not uses or im.decompress is On.CPU or not cuda:
        return {"gpu_decompress": False, "nvcomp_lib": None}
    lib = _nvcomp_path()
    if lib is None:
        if im.decompress is On.GPU:
            raise ImportError(
                "decompress=forebay.On.GPU needs nvCOMP: pip install nvidia-libnvcomp-cu13 "
                "(CUDA 13) or nvidia-libnvcomp-cu12"
            )
        return {"gpu_decompress": False, "nvcomp_lib": None}
    return {"gpu_decompress": True, "nvcomp_lib": lib}


def _check_local(uri: str, what: str) -> None:
    """Raise FileNotFoundError for a missing local `uri` (remote ones are checked when read)."""
    import os

    if "://" not in uri and not os.path.exists(uri):
        raise FileNotFoundError(f"{what}({uri!r}): no such file or directory")


@dataclass(frozen=True)
class Dataset:
    """Point to a dataset: a local directory, or a prefix in an object store.

    ```python
    ds = forebay.Dataset("data/train")
    ds = forebay.Dataset("s3://bucket/train", region="eu-central-1")
    ```

    A dataset is a directory with a manifest, which records where each sample is stored and its
    attributes. Make one from existing files with [`forebay.index`](../guides/ingest.md), or write
    new data with `forebay.writer`.

    Args:
        dataset_dir: The dataset's directory: a local directory, or an `s3://bucket/prefix` or
            `http(s)://` prefix.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        region: The S3 region.
        kind: `SourceKind.MANIFEST` opens a dataset with a manifest. `SourceKind.FOLDER` opens a
            plain directory of videos, labelled by their subdirectory. Each video is indexed on
            first use, which downloads the whole file if it is on S3, and the index is kept in
            `~/.cache/forebay/index`.

    Raises:
        TypeError: `kind` is not a `SourceKind`.
        ValueError: `dataset_dir` is not a local path, `s3://` or `http(s)://`, or `kind` is not
            supported here.
        FileNotFoundError: The local directory does not exist."""

    dataset_dir: str
    endpoint: str | None = None
    region: str = "us-east-1"
    kind: SourceKind = SourceKind.MANIFEST

    def __init__(
        self,
        dataset_dir: str | os.PathLike[str],
        *,
        endpoint: str | None = None,
        region: str = "us-east-1",
        kind: SourceKind = SourceKind.MANIFEST,
    ) -> None:
        # (written out: a path of either type is accepted, and the field is a string)
        object.__setattr__(self, "dataset_dir", location(dataset_dir))
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "region", region)
        object.__setattr__(self, "kind", kind)
        self.__post_init__()

    def __post_init__(self) -> None:
        SourceKind.of_any(self.kind, "Dataset(kind=)", (SourceKind.MANIFEST, SourceKind.FOLDER))
        _check_local(self.dataset_dir, "Dataset")

    @property
    def _root(self) -> str:
        # (the directory, as `Pack._root`: code that takes either reads this)
        return self.dataset_dir

    def __bool__(self) -> bool:
        """A dataset is always true, even with no rows (`len` reads the manifest)."""
        return True

    def _manifest(self, what: str) -> None:
        if self.kind is SourceKind.FOLDER:
            raise TypeError(
                f"Dataset({self.dataset_dir!r}, kind=SourceKind.FOLDER).{what}: a folder of videos "
                "has no manifest until it is indexed; index it with forebay.index.files to count "
                "or read its rows"
            )

    def __len__(self) -> int:
        """Return the number of rows in the dataset's current manifest.

        Raises:
            TypeError: The dataset is a folder of videos (`SourceKind.FOLDER`), which has no
                manifest."""
        from forebay.annotations import dataset_rows

        self._manifest("__len__")
        return dataset_rows(self)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield every row's manifest record, in row order (the manifest is read once).

        Raises:
            TypeError: The dataset is a folder of videos (`SourceKind.FOLDER`), which has no
                manifest."""
        from forebay.annotations import _manifest_scalars

        self._manifest("__iter__")
        t = _manifest_scalars(self)
        cols = list(t.items())
        for r in range(t.num_rows):
            yield {c: (v[r].tolist() if hasattr(v[r], "tolist") else v[r]) for c, v in cols}

    def __getitem__(self, row: int) -> dict[str, Any]:
        """Return one row's manifest record: its `source` path or URL, label and other attributes.

        This reads the current manifest on each call. It is for looking at a few rows; for every row
        use [`attributes`][forebay.attributes] or [`sql`][forebay.Dataset.sql]. A record holds no
        decoded media: to look at a row's decoded image, run a one-row pipeline, for example:

        ```python
        plan = forebay.Plan(ds, global_batch_size=1, rows=[row], last=forebay.Last.PARTIAL)
        forebay.Pipeline(plan, forebay.Image())
        ```

        Args:
            row: The row number; negative numbers count from the end.

        Returns:
            The row's scalar columns, by name.

        Raises:
            IndexError: `row` is out of range.
            TypeError: The dataset is a folder of videos (`SourceKind.FOLDER`), which has no
                manifest."""
        from forebay.annotations import _manifest_scalars

        self._manifest("__getitem__")
        t = _manifest_scalars(self)
        n = t.num_rows
        if not -n <= row < n:
            raise IndexError(f"{self.dataset_dir}: row {row} out of range for {n} rows")
        r = row % n
        return {c: (v[r].tolist() if hasattr(v[r], "tolist") else v[r]) for c, v in t.items()}

    def _declared_classes(self) -> list[str]:
        """The names of the column `class` in code order, as the manifest has them, or none."""
        from forebay import _manifest as M

        meta = M.read_meta(f"{self._root.rstrip('/')}/_forebay", self.endpoint)
        return list(meta["classes"].get("class", ()))

    @property
    def classes(self) -> list[str]:
        """Return the class names in label order: `classes[label]` is the name of label `label`.

        They come from the folder names of a path template
        (`forebay.index.files(fields_from_path=forebay.index.IMAGE_FOLDER)`), as torchvision's
        `ImageFolder.classes`, or from a `label` column of names
        ([`forebay.index.table`][forebay.index.table]). `forebay.attributes(ds).names` has those of
        every column of names. A class without samples has its name too, when the folders or
        `classes=` gave it.

        Raises:
            ValueError: The dataset has no `label` column, or one of numbers without names.
            TypeError: The dataset is a folder of videos (`SourceKind.FOLDER`), which has no
                manifest."""
        from forebay.annotations import _manifest_scalars, attributes

        self._manifest("classes")
        t = _manifest_scalars(self)
        if "label" not in t or "class" not in t:
            all_names = attributes(self).names
            of = {c: n for c, n in all_names.items() if all(isinstance(x, str) for x in n)}
            if "label" in of:
                return list(of["label"])
            named = f"; forebay.attributes(ds).names has those of {sorted(of)}" if of else ""
            why = (
                "its labels are free text, as more than half of them differ, so they have no "
                "numbers: name the classes with forebay.index.table(classes={'label': [...]})"
                if "label" in t and not isinstance(t["label"], np.ndarray)
                else "its labels are numbers without names"
                if "label" in t
                else "the dataset has no label column"
            )
            raise ValueError(
                f"{self.dataset_dir}: no class names: {why}{named}. A label column of names has "
                "them (forebay.index.table), and so do folder names (forebay.index.files(..., "
                "fields_from_path=forebay.index.IMAGE_FOLDER))"
            )
        names: dict[int, str] = {}
        for code, name in zip(np.asarray(t["label"], np.int64).tolist(), t["class"]):
            if code >= 0:
                names.setdefault(code, str(name))
        declared = self._declared_classes()
        if all(c < len(declared) and declared[c] == n for c, n in names.items()):
            return declared
        return [names.get(i, "") for i in range(max(names) + 1)] if names else []

    def manifest_path(self) -> str:
        """Return where the dataset's current manifest is: its newest version's penstock.

        Each version is one file, `_forebay/vNNNNNNNN.penstock`; the newest version is the highest
        number. A penstock is a ZIP archive of Arrow IPC tables (`rows.arrow`, `objects.arrow`,
        ...), each stored without ZIP compression, so Python's `zipfile` lists and reads them and
        any Arrow reader opens the tables."""
        from forebay import _manifest as M

        return M.manifest_path(self.dataset_dir.rstrip("/") + "/_forebay", self.endpoint)

    def prune(
        self,
        keep: int = 1,
        min_age: datetime.timedelta = datetime.timedelta(days=1),
        dry_run: bool = False,
    ) -> list[tuple[str, int]]:
        """Delete old versions of the dataset's manifest, and what only they used.

        Every index, prime, annotation commit or `set_kinds` call publishes a new manifest version,
        and the old ones stay until they are deleted. This keeps the newest `keep` versions, and any
        version whose successor was published less than `min_age` ago: a job that opened that
        version may still be reading it. It also deletes what only the deleted versions used: media
        files and label tables forebay wrote into the dataset (under `data/` and `labels/`; files
        indexed in place are never deleted), a finished prime's working files, number claims below
        the oldest kept version, and what a write that was killed left behind, once it is a day old.

        Args:
            keep: How many of the newest versions to keep (at least 1).
            min_age: How long a version stays after its successor was published.
            dry_run: List what would be deleted, and delete nothing.

        Returns:
            `(uri, bytes)` of each object deleted (or, with `dry_run`, that would be)."""
        from forebay import _manifest as M

        return M.prune(self.dataset_dir, keep, min_age.total_seconds(), dry_run, self.endpoint)

    def sql(self, query: str, *params: str | int | float | bool | None) -> list[dict[str, Any]]:
        """Run a SQL query over the dataset's `labels` table and return the rows as dicts.

        `labels` has a `_row` column (the row number, as plans and pipelines count rows) and one
        column per attribute: the dataset's own labels and its annotation sets, categories as their
        names, tags as lists of names. A primed dataset stores it as Parquet (`labels/`); others
        build it from the manifest. The engine is DataFusion (`forebay.sql`).

        Args:
            query: The SQL, with `?` placeholders.
            *params: Values for the placeholders.

        Returns:
            One dict per row, keyed by column name.
        """
        from forebay import sql

        return sql.dataset_query(self, query, params)


@dataclass(frozen=True)
class Pack:
    """Point to an image pack: many images in one file, with an index.

    Write one with [`forebay.writer.build_pack`][forebay.writer.build_pack], and use it in place of
    a [`Dataset`][forebay.Dataset].

    Args:
        pack_dir: A local directory, or an `s3://bucket/prefix` or `http(s)://` prefix, that holds
            `images.pack` and `images.idx`.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        region: The S3 region.
        kind: Always `SourceKind.PACK`.

    Raises:
        ValueError: `pack_dir` is not a local path, `s3://` or `http(s)://`.
        FileNotFoundError: The local path does not exist."""

    pack_dir: str
    endpoint: str | None = None
    region: str = "us-east-1"
    kind: SourceKind = SourceKind.PACK

    def __init__(
        self,
        pack_dir: str | os.PathLike[str],
        *,
        endpoint: str | None = None,
        region: str = "us-east-1",
        kind: SourceKind = SourceKind.PACK,
    ) -> None:
        # (written out: a path of either type is accepted, and the field is a string)
        object.__setattr__(self, "pack_dir", location(pack_dir))
        object.__setattr__(self, "endpoint", endpoint)
        object.__setattr__(self, "region", region)
        object.__setattr__(self, "kind", kind)
        self.__post_init__()

    def __post_init__(self) -> None:
        _check_local(self.pack_dir, "Pack")

    @property
    def _root(self) -> str:
        # (the directory, as `Dataset._root`: code that takes either reads this)
        return self.pack_dir


@dataclass(frozen=True)
class _Segments:
    """The video engine's units of `Clips(tile=forebay.Tile(...))` over whole videos.

    Segments of `len` seconds every `stride`, a remainder of at least `min_tail` getting a last
    segment that ends at the video's end."""

    len: float
    stride: float | None = None
    min_tail: float | None = None

    def _args(self) -> tuple[float, float, float]:
        return (
            self.len,
            self.stride or self.len,
            self.len / 2 if self.min_tail is None else self.min_tail,
        )


@dataclass(frozen=True)
class _UnitTable:
    """The video engine's units: each a video's row with a start and an end in seconds.

    `forebay._bind` compiles `Clips(within=, views=, per_row=, at=)` and `CropBox` into one.

    `box`: a crop box `(x0, y0, x1, y1)` per unit, in source pixels (`VideoCrop.UNITS`). `clamp`: a
    span `(lo, hi)` per unit, in seconds, that `offsets=` may read: frames outside it repeat the
    nearest frame inside and are marked -1 in `batch["frame"]`."""

    video: tuple[int, ...]
    start: tuple[float, ...]
    end: tuple[float, ...]
    box: tuple[tuple[float, float, float, float], ...] | None = None
    clamp: tuple[tuple[float, float], ...] | None = None

    @classmethod
    def chunks(cls, ds: Dataset, frames: int, where: str | None = None) -> _UnitTable:
        """Units of `frames` frames, back to back, covering every frame of every video once.

        This is `Clips(at=Grid())`.
        A video's last chunk is shorter, its missing frames padding (-1 in `batch["frame"]`). The
        chunks are cut from each video's frame count and frame rate in the manifest, each boundary
        half a frame before the chunk's first frame.

        Raises:
            ValueError: `frames` is not positive, the manifest has no `frames` or `fps` column, or
                `where` keeps no video."""
        from forebay.spec import where_mask
        from forebay._manifest import read_manifest

        if frames < 1:
            raise ValueError(f"UnitTable.chunks(frames={frames}): must be positive")
        rows, _, _ = read_manifest(ds._root, getattr(ds, "endpoint", None))
        if "frames" not in rows or "fps" not in rows:
            raise ValueError(
                f"{ds._root}: the manifest has no frames / fps columns (index the videos with "
                "forebay.index.files to record them)"
            )
        n_frames = np.asarray(rows["frames"], np.int64)
        fps = np.asarray(rows["fps"], float)
        keep = np.ones(len(n_frames), bool) if where is None else where_mask(where, attributes(ds))
        if not keep.any():
            raise ValueError(f"UnitTable.chunks(where={where!r}) keeps no video")
        video: list[int] = []
        start: list[float] = []
        end: list[float] = []
        for r in np.flatnonzero(keep):
            n, f = int(n_frames[r]), float(fps[r])
            for f0 in range(0, n, frames):
                video.append(int(r))
                start.append(max(0.0, (f0 - 0.5) / f))
                end.append(n / f if f0 + frames >= n else (f0 + frames - 0.5) / f)
        return cls(tuple(video), tuple(start), tuple(end))


@dataclass(frozen=True)
class Order:
    """Give the exact order of each epoch's samples yourself.

    Pass it as `Plan(order=)`, in place of a shuffle and weights. The order is a sequence of dataset
    rows, or a function that returns one for each epoch:

    ```python
    # A curriculum: start with the easiest 30% of rows, and add 10% each epoch.
    def curriculum(epoch, rng, attrs):
        difficulty = attrs["difficulty"]
        limit = np.quantile(difficulty, min(1.0, 0.3 + 0.1 * epoch))
        return rng.permutation(np.flatnonzero(difficulty <= limit))

    plan = forebay.Plan(ds, global_batch_size=256, order=forebay.Order(curriculum))
    ```

    Rows may repeat or be left out. With `Plan(units=)`, the entries are unit numbers instead of
    rows.

    The function must depend only on its arguments, because every rank calls it, and a resumed run
    calls it again. `rng` is a NumPy generator seeded from the plan's seed and the epoch. `attrs`
    holds the attributes of the dataset's rows, or of the units.

    Args:
        source: The sequence for every epoch, or a function `source(epoch, rng, attrs)` that returns
            one.
        keys: Whether the entries are row keys, such as file paths, instead of row numbers. See
            [`row_keys`][forebay.row_keys]."""

    source: "Callable[[int, Any, Attributes | UnitAttributes], Sequence[Any] | NDArray] | Sequence[Any] | NDArray"  # noqa: E501
    keys: bool = False

    @classmethod
    def from_keys(
        cls,
        source: "Callable[[int, Any, Attributes | UnitAttributes], Sequence[Any]] | Sequence[Any]",
    ) -> Order:
        """Build an order whose entries are row keys (paths or ids, as `row_keys` gives), not rows.

        For an order made elsewhere: another tool's sampled file list, a recorded order. Each key
        must name a row of the dataset (`KeyError` otherwise, at the epoch that has it).

        Args:
            source: The keys, or a function `(epoch, rng, attrs)` returning each epoch's.

        Returns:
            The order."""
        return cls(source, keys=True)


def _count(v: object) -> int:
    """A batch's `failures` count: an int, else 0 (e.g. a user column of that name)."""
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return int(v)
    return 0


def _bucket_of(b: Mapping[str, Any], key: str = ImageKey.BUCKET.value) -> set[int] | None:
    """The buckets of a batch's samples, which it has at `key`; None without any."""
    v = b.get(key)
    if v is None:
        return None
    v = v.tolist() if hasattr(v, "tolist") else v
    return set(v) if isinstance(v, (list, tuple)) else {int(v)}


def _check_tuning(tuning: object, where: str) -> None:
    """Raise TypeError, naming the fix, for a `tuning=` that is not a `Tuning`."""
    from forebay.tuning import SECTIONS

    if tuning is None or isinstance(tuning, Tuning):
        return
    section = next((n for n, t in SECTIONS.items() if isinstance(tuning, t)), None)
    fix = f": pass forebay.Tuning({section}=...)" if section is not None else ""
    raise TypeError(f"{where}: expected a forebay.Tuning, not {type(tuning).__name__}{fix}")


def _check_gpus(devices: Sequence[int]) -> None:
    """Raise RuntimeError, naming the fix, when no GPU is visible or a device index has none."""
    here = getattr(_forebay, "HAS_CUDA", False) and _forebay.cuda_driver_present()
    n = _forebay.cuda_device_count() if here else 0
    missing = [d for d in devices if d >= n]
    if not missing:
        return
    why = f"this machine has {n} visible GPU(s)" if n else "; ".join(capabilities().problems)
    raise RuntimeError(
        f"the pipeline's output is on cuda:{missing[0]}, and {why}. To run on the CPU, choose a "
        'host output: .to_torch("cpu") or .to_numpy()'
    )


def _check_source(source: object) -> None:
    """Raise TypeError naming the fix for a `Plan` source that is not a `Dataset` or `Pack`."""
    if isinstance(source, (Dataset, Pack)):
        return
    if isinstance(source, (str, os.PathLike)):
        raise TypeError(f"Plan(dataset={str(source)!r}): pass forebay.Dataset({str(source)!r})")
    if isinstance(source, index.Indexed):
        raise TypeError("Plan(dataset=): pass the indexing result's dataset: indexed.dataset")
    root = getattr(source, "root", None)
    if isinstance(root, (str, os.PathLike)):
        raise TypeError(
            f"Plan(dataset=): {type(source).__name__} is not a forebay dataset. Index its files "
            f'once with forebay.index.files(manifest_dir, "{root}/**/*.jpg", '
            "fields_from_path=forebay.index.IMAGE_FOLDER) and pass forebay.Dataset(manifest_dir)"
        )
    raise TypeError(
        f"Plan(dataset=): expected a forebay.Dataset or forebay.Pack, got {type(source).__name__}. "
        "Index the data once with forebay.index (files, table, shards, ...) and pass "
        "forebay.Dataset(manifest_dir)"
    )


#: Keyword arguments of torch's DataLoader that `Plan` spells differently, and what to pass instead.
_PLAN_TORCH_ARGS = {
    "batch_size": "pass global_batch_size=, the batch over all ranks (batch_size x world_size)",
    "batch": "pass global_batch_size=, the batch over all ranks",
    "drop_last": "pass last=forebay.Last.DROP for drop_last=True, last=forebay.Last.PARTIAL for "
    "drop_last=False",
    "sampler": "pass weights=, rows= or order= (forebay.Order)",
    "batch_sampler": "pass order= (forebay.Order) with global_batch_size=",
    "generator": "pass seed=",
    "num_workers": "threads are a runtime setting, "
    "forebay.Tuning(loader=forebay.tuning.Loader(threads=)), measured by forebay.tune",
    "pin_memory": "batches arrive on the output device that .to_torch(device) names",
    "collate_fn": "batches are dicts; per-batch code goes in Pipeline.map",
    "num_replicas": "pass world_size=",
}


def _torch_keyword_hints[T: type](cls: T) -> T:
    """Wrap `cls.__init__`: torch DataLoader keywords raise TypeError with forebay's spelling."""
    init: Callable[..., None] = vars(cls)["__init__"]

    @functools.wraps(init)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        for k in kwargs:
            if k in _PLAN_TORCH_ARGS:
                raise TypeError(f"{cls.__name__}() takes no {k}=: {_PLAN_TORCH_ARGS[k]}")
        init(self, *args, **kwargs)

    setattr(cls, "__init__", __init__)
    return cls


class _NotGiven(int):
    """The default of `Plan(world_size=)`: 1, told apart from a 1 the caller passed."""


_ONE_RANK = _NotGiven(1)


@_torch_keyword_hints
@dataclass(frozen=True)
class Plan:
    """Choose which samples each training step gets, and in what order.

    A plan is a pure function of its arguments: the same dataset, seed and settings give the same
    samples at every step, on any machine. Every data-parallel rank builds the same plan with its
    own `rank` and reads its slice of each global batch.

    ```python
    ds = forebay.Dataset("data/train")

    # One GPU, reshuffled every epoch.
    plan = forebay.Plan(ds, global_batch_size=256, seed=0)

    # Eight GPUs: each rank reads 32 of the same 256 samples.
    plan = forebay.Plan(ds, global_batch_size=256, seed=0, world_size=8, rank=rank)

    # Evaluation: every sample once, in storage order, with a short last batch.
    val = forebay.Plan(
        ds,
        global_batch_size=256,
        shuffle=forebay.Shuffle.NONE,
        last=forebay.Last.PARTIAL,
    )
    ```

    See [Dataset, Plan, Pipeline](../concepts/model.md) for resuming and epochs,
    [Shuffling and IO cost](../concepts/shuffle.md) for `shuffle`, and
    [Sampling and balance](../concepts/sampling.md) for weights, rules and filters.

    Args:
        dataset: The dataset or image pack to sample.
        global_batch_size: The batch size over all ranks. Each rank gets
            `global_batch_size // world_size` samples per step, so it must be divisible by
            `world_size`.
        seed: The seed for the sample order and for every random crop, flip and augmentation.
        shuffle: How each epoch is ordered. `Shuffle.GLOBAL` draws a new permutation every epoch,
            and `Shuffle.NONE` keeps the storage order. [`Runs`][forebay.Runs] and
            [`Blocks`][forebay.Blocks] keep neighbouring rows together, which makes reads fewer and
            larger. [`StorageWindow`][forebay.StorageWindow] reads blocks into a pool and composes
            batches from it.
        world_size: The number of data-parallel ranks, 1 by default.
            [`data_parallel`][forebay.data_parallel] reads it from a torch `DeviceMesh`. A loop
            started without it in a `torch.distributed` group of several processes warns that every
            process reads the same samples; pass `world_size=1` where that is intended.
        rank: This process's data-parallel rank, from 0 to `world_size - 1`.
        units: What one sample is, and which piece of which row it reads: [`Rows`][forebay.Rows]
            (the default), [`Clips`][forebay.Clips], [`Spans`][forebay.Spans],
            [`Patches`][forebay.Patches] or
            [`TokenWindows`][forebay.TokenWindows]. A unit inherits its row's attributes.
        batching: How samples are grouped into batches: [`Buckets`][forebay.Buckets] of similar
            shapes or lengths, a [`Budget`][forebay.Budget] of audio seconds, one size per
            step ([`RandomSize`][forebay.RandomSize]), or a rule on the rows of a batch
            ([`Distinct`][forebay.Distinct], [`Homogeneous`][forebay.Homogeneous] or
            [`PerBatch`][forebay.PerBatch]). `None`: any `global_batch_size` samples per step.
        weights: How often each row is used per epoch: one number per row, or a term such as
            [`Balance`][forebay.Balance] or [`Mixture`][forebay.Mixture]. Multiply terms to combine
            them. Fractions are allowed. Each unit of a video has its video's weight.
        where: A filter over the dataset's columns and annotations, such as
            `"split == 'train' and quality > 0.3"`.
        rows: The rows to sample from, as row numbers or an Arrow table with a `_row` column. The
            plan still decides their order, and a repeated number selects its row once. Combines
            with `where`.
        epoch_size: The number of samples in an epoch. Weights are scaled to add up to it. By
            default, the selected rows and their weights decide.
        last: What to do when an epoch does not fill its last batch. `Last.WRAP` borrows from the
            next epoch, `DROP` skips the batch, and `PARTIAL` delivers a smaller one. The default is
            `PARTIAL` with `shuffle=forebay.Shuffle.NONE`, so that an evaluation counts every sample
            once, and `WRAP` otherwise. Bucketed batches always wrap.
        order: Each epoch's exact sequence, as an [`Order`][forebay.Order]. It replaces `shuffle`,
            `weights`, `where`, `rows` and `epoch_size`, and does not combine with a rule.
        draws: Which uses of a row are augmented alike. `Draws.PER_USE` augments every use
            differently. `PER_EPOCH` repeats the same crop and augmentation for a row's uses within
            an epoch, and `PER_ROW` repeats them in every epoch.

    Raises:
        TypeError: An option has the wrong type, or a torch `DataLoader` keyword such as
            `batch_size` was passed. The message names the forebay equivalent.
        ValueError: A size is not positive, the rank is out of range, or `order` is combined with
            another sampling option."""

    dataset: Dataset | Pack
    _: KW_ONLY
    global_batch_size: int = 256
    seed: int = 0
    shuffle: "Shuffle | Runs | Blocks | StorageWindow" = Shuffle.GLOBAL
    world_size: int = _ONE_RANK
    rank: int = 0
    units: "Rows | Clips | Spans | Patches | TokenWindows" = field(default_factory=lambda: Rows())
    batching: "Buckets | Budget | RandomSize | Rule | None" = None
    weights: "Sequence[float] | Term | None" = None
    where: str | None = None
    rows: Any = None
    epoch_size: float | None = None
    last: Last | None = None
    order: Order | None = None
    draws: Draws = Draws.PER_USE

    def __post_init__(self) -> None:

        _check_source(self.dataset)
        shuffle_of(self.shuffle)
        check_option(self.last, (Last, type(None)), "Plan(last=)")
        check_option(self.draws, (Draws,), "Plan(draws=)")
        check_option(self.units, _units_mod.UNITS, "Plan(units=)")
        check_option(
            self.batching,
            (Buckets, Budget, RandomSize, Distinct, Homogeneous, PerBatch, type(None)),
            "Plan(batching=)",
        )
        if self._rule is not None and not (
            self.shuffle is Shuffle.GLOBAL or isinstance(self.shuffle, StorageWindow)
        ):
            raise ValueError(
                f"Plan(batching=forebay.{type(self._rule).__name__}(...)) composes batches from "
                f"a window of rows, so shuffle={self.shuffle!r} does not apply: pass "
                "shuffle=forebay.StorageWindow(...) or leave shuffle= out"
            )
        for name in ("global_batch_size", "seed", "world_size", "rank"):
            whole(getattr(self, name), f"Plan({name}=)")
        if self.global_batch_size < 1:
            raise ValueError(
                f"Plan(global_batch_size={self.global_batch_size}): the batch must be positive"
            )
        if not 0 <= self.seed < 1 << 64:
            raise ValueError(f"Plan(seed={self.seed}): from 0 to 2**64 - 1")
        size, r = self.world_size, self.rank
        if size < 1 or not 0 <= r < size:
            raise ValueError(
                f"Plan(world_size={size}, rank={r}): rank must satisfy 0 <= rank < world_size"
            )
        if self.global_batch_size % size:
            raise ValueError(
                f"global_batch_size {self.global_batch_size} is not divisible by world_size {size}"
            )
        if self.where is not None:
            from forebay.spec import check_where

            check_where(self.where)
        if self.epoch_size is not None and not self.epoch_size > 0:
            raise ValueError(f"Plan(epoch_size={self.epoch_size}): must be positive")
        check_option(self.order, (Order, type(None)), "Plan(order=)")
        if self.order is not None:
            clash = [
                n
                for n, v in (
                    ("weights", self.weights),
                    ("where", self.where),
                    ("rows", self.rows),
                    ("epoch_size", self.epoch_size),
                    ("batching", self._rule),
                )
                if v is not None
            ]
            if self.shuffle is not Shuffle.GLOBAL:
                clash.append("shuffle")
            if (
                isinstance(self.units, Clips)
                and self.units.tile is not None
                and self.units.within is None
            ):
                raise ValueError(
                    "Plan(order=) over Clips(tile=) of whole rows: the order indexes units; cut "
                    "annotated spans (within=) instead"
                )
            if clash:
                raise ValueError(
                    f"Plan(order=) sets each epoch's sequence; {', '.join(clash)} do not apply "
                    "with it (filter, weight or shuffle inside the order)"
                )
            if self.order.keys and not isinstance(self.units, Rows):
                raise ValueError("Order.from_keys names rows; a plan with units= takes unit ids")
        from forebay import _sets
        from forebay.spec import mixture_parts

        _sets.check_plan(self)
        parts = mixture_parts(self.weights) if isinstance(self.weights, Term) else None
        if parts is not None and len(parts.phases) > 1:
            way = [
                name
                for name, v in (
                    ("shuffle", self._window),
                    ("batching", self.batching),
                )
                if v is not None
            ]
            if way:
                raise ValueError(
                    "Plan(weights=forebay.Schedule(...)) changes the shares at steps; "
                    f"Plan({', '.join(way)}=) composes batches its own way: drop one of them"
                )

    def __getstate__(self) -> dict[str, Any]:
        """Pickle a plan (format version 4): its fields, the dataset by location (no credentials).

        Raises:
            TypeError: The plan's `Order` is a Python function: forebay does not serialize Python
                functions."""
        if self.order is not None and callable(self.order.source):
            raise TypeError(
                "forebay does not serialize Python functions: this Plan's Order is a function "
                f"({getattr(self.order.source, '__qualname__', self.order.source)!r}); build the "
                "plan again with the function instead of pickling it"
            )
        return {
            "version": 4,
            "fields": {f.name: getattr(self, f.name) for f in dataclasses.fields(self)},
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Unpickle a plan written by `__getstate__`.

        Raises:
            ValueError: The pickle is from an unknown format version."""
        if state.get("version") != 4:
            raise ValueError(
                f"forebay.Plan: pickle format version {state.get('version')!r}; this forebay reads "
                "version 4 (re-create the plan)"
            )
        for name, value in state["fields"].items():
            object.__setattr__(self, name, value)

    @property
    def _window(self) -> "StorageWindow | None":
        """The window plan, if `shuffle` is one."""
        return self.shuffle if isinstance(self.shuffle, StorageWindow) else None

    @property
    def _rule(self) -> "Rule | None":
        """The rule on each batch, if `batching` is one."""
        from forebay.spec import Rule

        return self.batching if isinstance(self.batching, Rule) else None

    @property
    def local_batch_size(self) -> int:
        """This rank's batch: `global_batch_size // world_size`."""
        return self.global_batch_size // self.world_size

    def samples(self, epoch: int = 0) -> int:
        """Return the number of samples in training epoch `epoch`, over every rank.

        Exact, from the plan alone: no data is read. Budgets, window plans and packing vary it from
        epoch to epoch. It counts the epoch's real samples: a `Last.PARTIAL` end's padding, a
        `Last.DROP` end's dropped samples and a budget's filler batches are left out.

        Args:
            epoch: The epoch, counted from 0."""
        return self._pipeline()._samples(epoch)

    def steps(self, epoch: int = 0) -> int:
        """Return the number of steps in training epoch `epoch`.

        Window plans, budgets, packing and fractional weights can give epochs of different lengths.

        Args:
            epoch: The epoch, counted from 0."""
        a, b = self.epoch_bounds(epoch)
        return b - a

    @property
    def _last(self) -> Last:
        """`last`, or its default for this plan."""
        if self.last is not None:
            return self.last
        in_order = self.shuffle is Shuffle.NONE and self.order is None
        return Last.PARTIAL if in_order and not isinstance(self.batching, Buckets) else Last.WRAP

    def epoch_bounds(self, epoch: int = 0) -> tuple[int, int]:
        """Return the first step of an epoch, and the first step after it.

        With `Last.WRAP`, the default of a shuffled plan, an epoch's last step can also hold the
        first samples of the next epoch. That step counts towards the epoch of its first sample.

        Args:
            epoch: The epoch, counted from 0.

        Returns:
            `(first, end)`, where `end` is not part of the epoch."""
        return self._pipeline()._epoch_bounds(epoch)

    def view(
        self,
        steps: int = 200,
        start: int = 0,
        shuffle: ShuffleSpec | None = None,
        columns: Sequence[str] = (),
        resolve: bool = False,
        media_sample: int = 32,
    ) -> PlanView:
        """Plan some steps and return every sample's address, without reading data or using a GPU.

        ```python
        view = plan.view(steps=500)
        print(view.summary())
        view.sql("SELECT label, COUNT(*) AS n FROM samples GROUP BY label ORDER BY n DESC")
        ```

        The [`PlanView`][forebay.plan_view.PlanView] has two tables: one row per sample, with its
        step, slot, position, dataset row and where in the row it is (a clip's video and draw, a
        box's centre and class, a token window's documents), and one row per step, with the reads
        and bytes of the column the unit addresses (the dataset's image column for rows of images).
        See [Querying the plan](../guides/plan-view.md).

        Args:
            steps: The number of steps to plan.
            start: The first step.
            shuffle: Plan with another shuffle, for comparison.
            columns: Columns of the dataset to add to the samples table. Text columns appear as
                codes, and `view.names` holds their values. A grid's windows always have their
                origins, `origin_<axis>`.
            resolve: For clips of video, also find each clip's start time, decoded frames, requests
                and bytes. This reads the videos' indexes, which are small.
            media_sample: With `resolve`, the number of clips whose frames are counted exactly, by
                reading them. The counts of the others are estimated from these.

        Returns:
            The view.

        Raises:
            ValueError: A name in `columns` does not exist."""
        pipe = self._pipeline()
        # A window's address is its origin on each axis.
        if isinstance(self.units, Patches):
            origins = [
                c for c in pipe._attributes().keys() if c.startswith("origin_") and c not in columns
            ]
            columns = (*columns, *origins)
        return pipe._view(steps, start, shuffle, resolve, media_sample, columns)

    def quality(self, epochs: int = 2, by: str | None = None) -> PlanQuality:
        """Measure how good the plan's order is, against a true shuffle, without reading data.

        ```python
        quality = plan.quality()
        print(quality)
        assert quality.ok
        ```

        It plans whole epochs on every rank and reports, one line each:

        - `coverage`: whether each epoch uses every sample as often as the plan says;
        - `ranks`: whether data-parallel ranks deliver different samples (with several ranks);
        - `epochs`: whether each epoch has a new order;
        - `order`: whether the order follows the storage order;
        - `mixing`: how much the counts of each label vary between batches, as a multiple of what a
          true shuffle gives. 1 is a true shuffle, and 3 means three times its variation;
        - `neighbors`: how often rows stored next to each other share a batch.

        A true shuffle is a new uniformly random order each epoch, as `torch.randperm` gives. See
        [Can you trust the order?](../guides/plan-quality.md).

        Args:
            epochs: The number of epochs to plan, from the first.
            by: The column whose values should mix, such as a camera or a source. The default is the
                column of the plan's batch rule, or else the label.

        Returns:
            The measured properties. `quality.ok` is False when one is poor.

        Raises:
            ValueError: `by` is not a column that groups rows, or `epochs` is below 1."""
        from forebay.quality import quality

        return quality(self._pipeline(), epochs, by)

    def attributes(self) -> Attributes | UnitAttributes:
        """Return the attributes of what the plan samples, without reading data.

        ```python
        units = forebay.Clips(frames=16, within="actions")
        plan = forebay.Plan(ds, global_batch_size=8, units=units)
        a = plan.attributes()
        a["row"], a["start"], a["end"], a["label"]          # one value per annotated span
        ```

        The dataset's columns and annotations, one value per row
        ([`forebay.attributes`][forebay.attributes]); for clips of an annotation set's spans
        (`Clips(within=)`, with or without `tile=`), one value per span, with its video's `row` and
        its `start` and `end` in seconds; for [`Patches`][forebay.Patches] of an array, one value
        per window, with its origin on each axis (`origin_<axis>`). These are what `where=`, weights
        and rules see.

        Returns:
            The attributes. Index them by name for a NumPy array."""
        pipe = self._pipeline()
        return pipe._unit_attributes() or pipe._attributes()

    def _pipeline(self) -> Pipeline:
        """The pipeline that reads this plan's unit and nothing else.

        Its planner answers the plan's counts and view.
        Every source of a pipeline reads at the plan's addresses, so any pipeline over this plan
        counts the same samples and steps; this one reads the column the unit addresses
        (`forebay._bind.addressed`)."""
        got = self.__dict__.get("_addressing")
        if got is None:
            from forebay import _bind

            got = _bind.counting(self)
            object.__setattr__(self, "_addressing", got)
        return cast("Pipeline", got)


_NARROWABLE = tuple(
    getattr(_forebay, c) for c in ("GpuTensor", "HostTensor") if hasattr(_forebay, c)
)


def _transformed(stage: object, otherwise: set[str]) -> set[str]:
    """The batch keys a transform's stage reads and writes; `otherwise` for any other stage."""
    from forebay.augment import Augment
    from forebay.geometric import FollowCrops, Geometric
    from forebay.pixels import PixelNormalize

    if isinstance(stage, Augment):
        return {*stage.columns, *(stage.targets or {})}
    if isinstance(stage, Geometric):
        return {*stage.images, *(stage.targets or {})}
    if isinstance(stage, FollowCrops):
        return {stage.image, *stage.targets, *stage.masks}
    return set(stage.columns) if isinstance(stage, PixelNormalize) else otherwise


def _renamed(pairs: Sequence[tuple[str, str]], key: str) -> str:
    """`key` after renaming each `(old, new)` of `pairs`.

    Renamed are the key itself, the keys derived from it (`forebay.keys.length_of`, `offsets_of`,
    `is_null_of`, `is_pad_of`, `tokens_of`, `dim_of`) and its per-camera copies
    (`forebay.keys.camera_key`)."""
    from forebay.keys import _copy_of, _derived

    for old, new in pairs:
        if key == old:
            return new
        if (rest := _copy_of(key, old)) is not None:
            return f"{new}_{rest}"
        for d_old, d_new in zip(_derived(old), _derived(new)):
            if key == d_old:
                return d_new
        rest = key[len(old) :]
        if key.startswith(old) and rest.startswith("_dim") and rest[4:].isdigit():
            return new + rest
    return key


def _derived(key: str, declared: set[str]) -> bool:
    """Whether a key is one engine's copy of a declared key, `<column>_<key>`.

    Copies come from several cameras or image engines."""
    from forebay.keys import _copy_of

    return any(_copy_of(key, column) in declared for column in (*declared, "tensors"))


def _forebay_stage(f: object) -> bool:
    """Whether a map stage is forebay's own (its keys are covered by tests, not checked per run)."""
    mod = getattr(f, "__module__", None) or type(f).__module__
    return mod == "forebay" or mod.startswith("forebay.")


def _check_stage_keys(
    f: object, before: Mapping[str, object], out: object, owned: Mapping[str, str]
) -> None:
    """Raise when a user stage removed or replaced a key forebay wrote (its first batch).

    Raises:
        TypeError: The stage returned nothing.
        RuntimeError: The stage's batch lacks one of the keys, or holds another value under it."""
    name = getattr(f, "__qualname__", type(f).__qualname__)
    if out is None:
        raise TypeError(
            f"forebay: the map stage {name} returned None: return the batch, also when the stage "
            "changes it in place"
        )
    if not isinstance(out, dict):
        # A non-dict stage output: nothing to keep.
        return
    for k, v in before.items():
        if k not in out:
            raise RuntimeError(
                f"forebay: the map stage {name} removed batch[{k!r}], which forebay writes "
                f"({owned[k]}): keep it in the batch it returns"
            )
        if out[k] is not v:
            raise RuntimeError(
                f"forebay: the map stage {name} replaced batch[{k!r}], which forebay writes "
                f"({owned[k]}): put its values under another key"
            )


def _narrow(
    b: dict[str, Any], n: int, local: int, ragged: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """`b` with every per-item value (leading dimension `local`) cut to its first `n` items (views).

    `ragged`: {offsets key: values key} of list outputs whose padding items hold empty lists: the
    offsets are cut to the first `n` items' (`n + 1`, or `n * k + 1` for `k` lists per item, as a
    clip's frames) and the values kept whole."""
    out: dict[str, Any] = {}
    ragged = ragged or {}
    values = set(ragged.values())
    for k, v in b.items():
        if k in ragged:
            # Lists per item; offsets of fewer items are cut as items.
            per = max(1, (v.shape[0] - 1) // local)
            m = min(v.shape[0], n * per + 1)
            out[k] = v.narrow(m) if isinstance(v, _NARROWABLE) else v[:m]
        elif k in values:
            out[k] = v
        elif isinstance(v, dict):
            out[k] = _narrow(v, n, local)
        elif isinstance(v, (list, tuple)):
            out[k] = v[:n] if len(v) == local else v
        elif isinstance(v, _NARROWABLE):
            out[k] = v.narrow(n) if v.shape and v.shape[0] == local else v
        elif getattr(v, "ndim", 0) >= 1 and v.shape[0] == local:
            out[k] = v[:n]
        else:
            out[k] = v
    return out


def _valid_mask(n: int, zeroed: Sequence[int] | None) -> NDArray:
    """`Meta.VALID` of a batch of `n` slots: True but at the slots delivered zeroed."""
    valid = np.ones(n, np.bool_)
    if zeroed:
        valid[np.asarray(zeroed, np.intp)] = False
    return valid


@dataclass(frozen=True)
class StorageWindow:
    """Read blocks of neighbouring rows into memory and compose batches, for `Plan(shuffle=)`.

    Use a window plan when many small reads limit training, as on an object store or a hard disk.
    Each window holds about `pool_mb` of data, read in blocks of about `block_mb`. Batches mix the
    rows of one window, so a larger pool mixes better and uses more host memory.

    ```python
    plan = forebay.Plan(
        ds,
        global_batch_size=256,
        seed=0,
        shuffle=forebay.StorageWindow(reuse=1, pool_mb=256, block_mb=8),
    )
    ```

    With weights above 1, `reuse` lets one read serve several uses of a row, each with its own
    augmentation. The engine keeps about four windows in host memory;
    [`memory_mb`][forebay.StorageWindow.memory_mb] gives the exact size.
    [`Pipeline.tradeoffs`][forebay.Pipeline.tradeoffs] compares window sizes before you train.

    The windows are part of the plan: a row's size is its stored bytes over every stored column, so
    the same plan groups the same rows whichever sources a pipeline reads. Name `columns` when the
    dataset stores large columns the pipelines never read.

    Args:
        reuse: The most times one read can serve a row.
        pool_mb: The size of one window, in MB of stored (compressed) data.
        block_mb: The size of each block of neighbouring rows, in MB.
        columns: The columns whose stored bytes size the windows. `None`: every stored column."""

    reuse: int = 4
    pool_mb: int = 256
    block_mb: int = 16
    columns: tuple[str, ...] | None = None

    @property
    def value(self) -> str:
        """The wire name of the order of its blocks."""
        return Shuffle.GLOBAL.value

    def __post_init__(self) -> None:
        if self.columns is not None:
            object.__setattr__(self, "columns", tuple(self.columns))

    def _columns_of(self, dataset: Dataset | Pack) -> tuple[str, ...] | None:
        """The columns that size the windows over `dataset`: `columns`, else every stored column.

        `None` for a pack, which stores images alone.

        Raises:
            ValueError: `columns` names a column the dataset does not store."""
        if not isinstance(dataset, Dataset):
            if self.columns is not None:
                raise ValueError(
                    "StorageWindow(columns=): windows sized by columns need a forebay.Dataset"
                )
            return None
        from forebay._manifest import read_manifest

        _, _, meta = read_manifest(dataset._root, getattr(dataset, "endpoint", None))
        blobs = [c for c in meta["blob_columns"] if not c.endswith("_index")]
        if self.columns is None:
            return tuple(blobs) or None
        missing = [c for c in self.columns if c not in meta["blob_columns"]]
        if missing:
            raise ValueError(
                f"StorageWindow: no stored column {missing} to size windows by (stored: {blobs})"
            )
        return self.columns

    @property
    def memory_mb(self) -> int:
        """The host memory that the window reader holds, in MB of stored (compressed) data.

        This is `4 * (pool_mb + block_mb) + 2 * block_mb`, and at least 256."""
        return max(256, 4 * (self.pool_mb + self.block_mb) + 2 * self.block_mb)


@dataclass(frozen=True)
class Pixels:
    """Choose the channels and data type of decoded images, for `Image(pixels=)`.

    Images arrive as 8-bit RGB by default. Use `Pixels` to keep the values of 16-bit, floating-point
    or multi-band images stored as TIFF, PNG or JPEG 2000.

    ```python
    # 16-bit satellite tiles, with as many bands as the files store.
    pixels = forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)
    pipe = forebay.Pipeline(plan, forebay.Image(pixels=pixels))
    ```

    Converting between types follows these rules:

    | stored | `UINT8` | `UINT16` | `FLOAT32` |
    |---|---|---|---|
    | 8-bit | unchanged | multiplied by 257 | 0 to 255 |
    | 16-bit | the high byte | unchanged | 0 to 65535 |
    | float | rounded and clamped | rounded and clamped | unchanged |

    Args:
        channels: The number of channels. `None` uses the number stored in the first image, and an
            image with a different number then fails to decode. Grey images are repeated to fill
            three channels, and `channels=1` converts colour images to grey. An alpha channel is
            added or dropped as needed. Extra bands are never dropped: such images fail to decode.
        dtype: `forebay.DType.UINT8`, `UINT16` or `FLOAT32`.

    Raises:
        TypeError: `dtype` is not a `forebay.DType`.
        ValueError: `channels` is below 1, or `dtype` is not one of the three above."""

    channels: int | None = 3
    dtype: DType = DType.UINT8

    def __post_init__(self) -> None:
        dtype = DType.of(self.dtype, "Pixels(dtype=)")
        if dtype not in _PIXEL_DTYPES:
            raise ValueError(f"Pixels(dtype=): UINT8, UINT16 or FLOAT32 (got {dtype!r})")
        if self.channels is not None and int(self.channels) < 1:
            raise ValueError(f"Pixels(channels=): at least 1 (got {self.channels})")
        object.__setattr__(self, "dtype", dtype)

    @property
    def rgb8(self) -> bool:
        """Whether this is the default layout, 8-bit RGB."""
        return self.channels == 3 and self.dtype is DType.UINT8


_PIXEL_DTYPES = {DType.UINT8: "u8", DType.UINT16: "u16", DType.FLOAT32: "f32"}


@dataclass(frozen=True)
class _Image:
    #: None: the stored size (no transform sized the column), resolved when the pipeline is built.
    size: tuple[int, int] | None = None
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    flip: bool = True
    dct_scaling: bool = True
    resize: On = On.AUTO
    clips: FrameClips | None = None
    format: ImageFormat = ImageFormat.AUTO
    decompress: On = On.AUTO
    crop: _Crop = _Crop.RANDOM_RESIZED
    crop_resize: tuple[int, ...] | None = None
    letterbox: bool = False
    buckets: tuple[tuple[int, int], ...] | None = None
    bucket_of: Sequence[int] | NDArray | str | None = None
    column: str = "image"
    jpeg: On = On.CPU
    interpolation: Interpolation = Interpolation.BILINEAR
    #: On.HARDWARE: share of items the JPEG engine decodes, by stream position.
    jpeg_share: float = 0.25
    #: A transform chain sized the column (forebay.sizing.fuse); a second one may not.
    sized: bool = False
    #: The transforms that sized it, for messages.
    sized_by: str = ""
    #: CenterCrop alone: the centre of the stored size (crop_resize filled in at build).
    stored_crop: bool = False
    #: None: a mask's one channel, in the type its images store.
    pixels: Pixels | None = Pixels()
    #: Samples are values (`Role.MASK`, `DEPTH`): never scaled; a palette image gives its indices.
    mask: bool = False
    jpeg2000: On = On.CPU
    tiff: On = On.CPU
    #: Clips of one frame, the samples of `Rows`: delivered as images `[B, 3, H, W]`.
    one_frame: bool = False
    #: Its source's key, when several images read the column ("": the only one).
    name: str = ""
    #: Its random group's (`forebay.sources.draw_salt`).
    salt: int = 0
    #: The columns of the point its crops are centred on.
    at: Point | None = None

    @property
    def key(self) -> str:
        """The key the engine writes it under."""
        return self.name or self.column

    def crop_args(self) -> tuple[str, list[int] | None, bool]:
        """The engine's crop settings: the mode, the resize before it, whether it letterboxes."""
        resize = None if self.crop_resize is None else list(self.crop_resize)
        return self.crop.value, resize, self.letterbox


@dataclass(frozen=True)
class _Audio:
    rate: int = 16000
    channels: int = 1
    max_seconds: float = 30.0
    window: float | None = None
    buckets: tuple[float, ...] | None = None
    blob: str = "audio"
    budget: Budget | None = None


@dataclass(frozen=True)
class _Video:
    frames: int = 16
    stride: int | None = None
    fps: float | None = None
    #: None: the stored size (no transform sized the column), resolved when the pipeline is built.
    size: tuple[int, int] | None = None
    manifest: str | None = None
    align: _Align = _Align.RANDOM
    short: Short = Short.PAD
    buckets: tuple[tuple[int, int, int], ...] | None = None
    sample_buckets: tuple[int, ...] | None = None
    decode: VideoDecode = VideoDecode.AUTO
    crop: _VideoCrop | Sequence[Sequence[float]] | None = None
    crop_jitter: tuple[float, float] = (0.0, 0.0)
    fit: Fit = Fit.SQUASH
    pad: tuple[int, int, int] | None = None
    #: A transform chain sized the column; a second one may not.
    sized: bool = False
    audio_rate: int | None = None
    audio_channels: int = 1
    audio_seconds: float | None = None
    # Tensor columns per clip: (column, rows per second or None: the row's tensor from its start,
    # seconds per clip or None: frames / fps, dtype, item shape (rows, *row))
    feats: "tuple[tuple[str, float | None, float | None, DType, tuple[int, ...]], ...]" = ()
    offsets: tuple[float, ...] | None = None
    spread: float | None = None
    whole: bool = False
    column: str = "media"
    #: The camera whose videos the clips' starts are drawn on (`None`: this one).
    clock: str | None = None


@dataclass(frozen=True)
class _Tokens:
    """`.tokens()`: the blob column of token ids, the window length, boundaries and FIM."""

    column: str
    seq_len: int
    documents: Documents | None = None
    fim: FIM | None = None
    loss_mask: bool = False
    packing: DocumentPacking | None = None
    dtype: DType = DType.INT64
    document_order: DocumentOrder = DocumentOrder.STORAGE


@dataclass(frozen=True)
class _Patches:
    size: tuple[int, int, int] = (96, 96, 96)
    samples: int = 4
    pos: float = 1.0
    neg: float = 1.0
    ratios: tuple[float, ...] | None = None
    pad_value: float = 0.0
    #: (a_min, a_max, b_min, b_max[, clip]).
    intensity: tuple[float, ...] | None = None
    decompress: On = On.AUTO
    #: Centres anywhere in the volume (`forebay.Anywhere`), not by label.
    uniform: bool = False


#: The token lane's source code of a row in no stream (`Plan(rows=)` leaves it out).
_UNSELECTED = (1 << 32) - 1


#: Iterators that may still run (closed or freed ones drop out).
_LIVE_ITERATORS: weakref.WeakSet[Generator[Any, None, None]] = weakref.WeakSet()


@atexit.register
def _close_live_iterators() -> None:
    """Close the iterators still open at interpreter exit.

    Closing runs their cleanup (the engines stop and their native threads are joined) while the
    interpreter is still whole; native threads left running into interpreter teardown abort the
    process."""
    for g in list(_LIVE_ITERATORS):
        with contextlib.suppress(Exception):
            g.close()


def _check_rule_feasible(rule: Rule, groups: NDArray, batch: int) -> None:
    """Fail (`STRICT`) or warn (`CARRY` / `RELAX`) when no batch can satisfy `rule` over `groups`.

    Raises:
        ValueError: A `STRICT` rule needs more distinct values in a batch than the kept rows
            have."""
    import warnings

    n = len(np.unique(groups))
    need = (
        batch
        if isinstance(rule, Distinct)
        else batch // rule.k
        if isinstance(rule, PerBatch)
        else 0
    )
    if n >= need:
        return
    msg = (
        f"{type(rule).__name__}(attr={rule.attr!r}) needs {need} distinct values per batch of "
        f"{batch}, but the kept rows have {n}"
    )
    if rule.policy is RulePolicy.STRICT:
        raise ValueError(msg + ": no batch can satisfy it")
    warnings.warn(msg + f": batches will break the rule ({rule.policy!r})", stacklevel=4)


@dataclass(frozen=True, repr=False, init=False)
class Pipeline:
    """Build batches from a plan: read and decode sources, transform, and deliver to a library.

    ```python
    pipe = (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))  # read and decode
        .transform(forebay.RandomResizedCrop(224), forebay.HFlip())       # transform
        .to_torch("cuda:0")                                               # deliver
    )
    for step, batch in pipe.epoch(0):
        images, labels = batch["image"], batch["label"]
    ```

    The plan decides which samples exist and which piece of which row each one is; each source
    decodes that piece of its column (see [`forebay.sources`](../reference/pipeline.md)). When the
    pipeline is put together, each source checks that it can read the plan's unit, and raises naming
    the `units=` it needs.

    Each method returns a new pipeline and leaves the original unchanged. Nothing is read until you
    iterate: [`epoch`][forebay.Pipeline.epoch] yields the batches of one epoch, and
    [`steps`][forebay.Pipeline.steps] continues across epochs without end.

    Args:
        plan: The samples of each step, and this rank's share of them.
        *sources: What to read: [`Image`][forebay.Image], [`Video`][forebay.Video],
            [`Audio`][forebay.Audio], [`Tokens`][forebay.Tokens], [`Text`][forebay.Text],
            [`Tensor`][forebay.Tensor], [`Fields`][forebay.Fields], [`Bytes`][forebay.Bytes] or
            [`Python`][forebay.Python]. Each delivers its output under its `name=` (a batch key; by
            default its column's name, or `"video"`, `"audio"`, `"tokens"`).

    Raises:
        TypeError: A source is not one of these.
        ValueError: A source cannot read the plan's unit, two sources name one column or one batch
            key, or the sources cannot be combined."""

    plan: Plan
    _image: _Image | None = None
    _video: _Video | None = None
    #: Further video columns (cameras) over the same plan: .video(column=...) again.
    _more_videos: tuple[_Video, ...] = ()
    _audio: _Audio | None = None
    #: .tensor() columns: (name, dtype, shape, ragged, decompress).
    _tensors: tuple[tuple[str, DType, list[int], bool, On], ...] = ()
    _patches: _Patches | None = None
    _python: _Python | None = None
    #: `Tensor(decoder=)` columns: one decode engine each, joined with the other engines.
    _decoders: tuple[Decoded, ...] = ()
    _tokens: _Tokens | None = None
    #: .raw_bytes() columns: one decode lane each (`forebay._decode.RAW_BYTES`).
    _bytes: tuple[str, ...] = ()
    #: Further image lanes (.image(column=...) on other blob columns), combined per step.
    _more_images: tuple[_Image, ...] = ()
    _manifest: str | None = None
    #: The CUDA device batches are made on; None: host batches (the default).
    _device: int | None = None
    #: "torch", "jax", "dlpack" (forebay's tensors) or "numpy" (host arrays; the default).
    _library: str = "numpy"
    #: Decode / worker threads per lane; None: forebay.host.cores() (see _worker_threads).
    _threads: int | None = None
    _lookahead: int = 4
    _max_batches_out: int = 4
    _io_limit: int = 16
    _tuning: Tuning | None = None
    #: Columns whose stored bytes cut window blocks, so every lane plans the same windows.
    _window_columns: tuple[str, ...] | None = None
    #: The window plan shared by a join's one-lane pipelines and by step-resumed copies.
    _window_plan: _forebay.WindowPlan | None = None
    #: Uses per row per epoch (`Patches(per_row=)`, or each row's patches of a grid), which every
    #: lane of a join plans.
    _box_uses: int | NDArray = 1
    #: The token plan shared by the planners, the lane and step-resumed copies.
    _token_plan: _forebay.TokenPlan | None = None
    #: prime.block_plan's choice for a primed pipeline: (Window, its tradeoffs row), or None.
    _prime_plan: tuple[StorageWindow | None, TradeoffRow, dict[str, float]] | None = None
    #: Batches gathered and mapped ahead on helper threads (0: inline, on the consumer's thread).
    _prefetch: int | None = None
    #: Resume point set by load_state_dict: the first step.
    _start_step: int = 0
    #: load_state_dict's step until an iteration starts: the epoch(e) holding it resumes there.
    _resume_step: int | None = None
    #: The data-parallel world size the loaded state was saved under (None: no state or none named).
    _resume_ranks: int | None = None
    _devices: tuple[int, ...] = ()
    #: The .map stages (batch -> batch): fn, Augment, Geometric, Text, ...
    _maps: tuple[Callable[[Batch], Batch], ...] = ()
    _fields: tuple[str, ...] = ()
    #: The list columns among `_fields` read as arrays (`forebay.Tensor`).
    _lists: tuple[_ListColumn, ...] = ()
    #: What a missing value of each field is delivered as (`Fields(missing=)`), where not -1.
    _missing: tuple[tuple[str, int], ...] = ()
    _map_overlap: bool = True
    _max_failures: int | None = None
    _max_failure_rate: float = 0.1
    _on_failure: OnFailure = OnFailure.REPLACE
    #: The failure log of the run whose engines this copy builds (`_iterate`); None: a run's own.
    _failure_log: _forebay.FailureLog | None = None
    # A batch for another pipeline's failed step: it takes no other's in turn, and says nothing.
    _stand_in: bool = False
    #: Media plan: the image and video engines take its steps in turn, or the tensor engine all.
    _media: MediaPlan | None = None
    #: Under a media plan: per used key, the tensor engine's item shapes; empty: each tensor's own.
    _shapes: tuple[tuple[tuple[int, ...], ...], ...] = ()
    #: Run-time progress and caches; not an init field, so dataclasses.replace copies start fresh.
    _state: dict[str, Any] = field(default_factory=dict, init=False, compare=False, repr=False)

    #: The sources the pipeline was made with (`forebay.Pipeline(plan, *sources)`).
    _sources: tuple[Any, ...] = ()
    #: The plan's video units as the video engine reads them (`forebay._bind`); None: one per row.
    _units: Any = None
    #: (engine key, batch key) of each source with its own `name=`, applied before the stages.
    _names: tuple[tuple[str, str], ...] = ()
    #: What the keys `.map` stages add are (`map(targets=)`), by key: `forebay._declare.Source`.
    _declared: tuple[Any, ...] = ()
    #: Each stage as the caller wrote it, for a checkpoint to compare.
    _written: tuple[str, ...] = ()

    def __init__(self, plan: Plan, *sources: Source, **fields: Any) -> None:
        for f in dataclasses.fields(self):
            if not f.init:
                continue
            if f.name == "plan":
                v: Any = plan
            elif f.name in fields:
                v = fields.pop(f.name)
            elif f.default is not dataclasses.MISSING:
                v = f.default
            else:
                v = cast("Callable[[], Any]", f.default_factory)()
            object.__setattr__(self, f.name, v)
        object.__setattr__(self, "_state", {})
        if fields:
            raise TypeError(
                f"forebay.Pipeline: unexpected arguments {sorted(fields)}: give sources "
                "positionally, after the plan"
            )
        if not isinstance(plan, Plan):
            raise TypeError(
                f"forebay.Pipeline(plan, *sources): the first argument is a forebay.Plan, not "
                f"{type(plan).__name__}"
            )
        if sources:
            from forebay import _bind

            bound = _bind.bind(self, sources)
            for f in dataclasses.fields(self):
                if f.init:
                    object.__setattr__(self, f.name, getattr(bound, f.name))

    def __repr__(self) -> str:
        src = self.plan.dataset
        srcs = [repr(x) for x in self._sources] or ["(none)"]
        stages = [type(f).__name__ for f in self._maps]
        out = {"numpy": "to_numpy()", "torch": "to_torch", "jax": "to_jax", "dlpack": "to_dlpack"}[
            self._library
        ]
        if self._library != "numpy":
            out += f"({'cpu' if self._device is None else f'cuda:{self._device}'})"
        return (
            f"forebay.Pipeline({type(src).__name__}({src._root!r}), "
            f"global_batch_size={self.plan.global_batch_size}, units={self.plan.units!r}, "
            f"sources=[{', '.join(srcs)}], stages={stages}, output={out})"
        )

    def _declarations(self) -> list[Any]:
        """What the batch's keys are, by key.

        The sources' images, followers and companions (`role=`, `belongs_to=`), then the keys the
        `.map` stages declare (`map(targets=)`)."""
        from forebay import sources as _sources

        return [*_sources.declared(self._sources, by_key=True), *self._declared]

    def _key_of(self, engine_key: str) -> str:
        """The batch key of a key an engine writes, after the sources' names (`_names`)."""
        return _renamed(self._names, engine_key)

    def _engine_key(self, key: str) -> str:
        """The key an engine writes for batch key `key` (the inverse of `_key_of`)."""
        return _renamed(tuple((n, e) for e, n in self._names), key)

    def _add_image(
        self,
        column: str = "image",
        format: ImageFormat = ImageFormat.AUTO,
        decompress: On = On.AUTO,
        jpeg: On = On.CPU,
        jpeg_share: float = 0.25,
        resize_on: On = On.AUTO,
        dct_scaling: bool = True,
        clips: FrameClips | None = None,
        buckets: Sequence[Sequence[int]] | None = None,
        bucket_of: Sequence[int] | NDArray | str | None = None,
        pixels: Pixels | None = None,
        jpeg2000: On = On.CPU,
        tiff: On = On.CPU,
        mask: bool = False,
        name: str = "",
        salt: int = 0,
    ) -> Pipeline:
        """Read a column of images (`forebay.Image`, bound by `forebay._bind`)."""
        resize_on = On.of_any(resize_on, "Image(resize_on=)", AUTO_ON)
        format = ImageFormat.of(format, "Image(format=)")
        decompress = On.of_any(decompress, "Image(decompress=)", AUTO_ON)
        jpeg = On.of_any(jpeg, "Image(jpeg=)", JPEG_ON)
        jpeg2000 = On.of_any(jpeg2000, "Image(jpeg2000=)", DECODE_ON)
        tiff = On.of_any(tiff, "Image(tiff=)", DECODE_ON)
        for gpu, what in (
            (jpeg2000 is On.GPU, "jpeg2000=forebay.On.GPU"),
            (tiff is On.GPU, "tiff=forebay.On.GPU"),
        ):
            if gpu and resize_on is On.CPU:
                raise ValueError(f"{what} needs resize_on=forebay.On.GPU")
        if not 0.0 <= jpeg_share <= 1.0:
            raise ValueError("jpeg_share: a fraction in [0, 1]")
        if jpeg is not On.CPU and resize_on is On.CPU:
            raise ValueError(f"jpeg={jpeg!r} needs resize_on=forebay.On.GPU")
        if clips is not None:
            if not isinstance(clips, FrameClips):
                raise TypeError(f"Image(clips=): expected FrameClips (got {type(clips).__name__})")
            clips = clips.windowed()
        if pixels is None and not mask:
            pixels = Pixels()
        if not isinstance(pixels, (Pixels, type(None))):
            raise TypeError(
                f"Image(pixels=): expected forebay.Pixels (got {type(pixels).__name__})"
            )
        if pixels is None or not pixels.rgb8:
            read = (
                "a role of values, such as forebay.Role.MASK,"
                if pixels is None
                else f"pixels={pixels!r}"
            )
            for bad, why in (
                (jpeg is not On.CPU, f"jpeg={jpeg!r}"),
                (format is not ImageFormat.AUTO, "FBZC"),
                (clips is not None, "clips"),
            ):
                if bad:
                    raise ValueError(
                        f"Image({read}): {why} decodes 8-bit RGB only"
                        + ("; read it with pixels=forebay.Pixels()" if pixels is None else "")
                    )
        bk = None if buckets is None else tuple((int(h), int(w)) for h, w in buckets)
        # No transform yet: the stored size (None, resolved at build), or the largest bucket.
        size = None if bk is None else (max(h for h, _ in bk), max(w for _, w in bk))
        spec = _Image(
            size,
            (0.08, 1.0),
            (3 / 4, 4 / 3),
            False,
            dct_scaling,
            resize_on,
            clips,
            format,
            decompress,
            _Crop.NONE,
            None,
            False,
            bk,
            bucket_of,
            column,
            jpeg,
            Interpolation.BILINEAR,
            float(jpeg_share),
            pixels=pixels,
            mask=mask,
            jpeg2000=jpeg2000,
            tiff=tiff,
            name=name,
            salt=salt,
        )
        p = self._without_implicit_lane()
        if p._image is not None and p._image.key != spec.key:
            if any(m.key == spec.key for m in p._more_images):
                return replace(
                    p,
                    _more_images=tuple(spec if m.key == spec.key else m for m in p._more_images),
                )
            return replace(p, _more_images=p._more_images + (spec,))
        return replace(p, _image=spec)

    def _sized(self, im: _Image, fused: Fused) -> _Image:
        """`im` with a chain's opening sizing run (forebay.sizing.fuse) as its decoder settings."""
        what = ", ".join(type(o).__name__ for o in fused.ops)
        if im.sized:
            raise ValueError(
                f"transform: {what}: column {im.key!r} is sized already; one chain sizes it"
            )
        size = fused.size
        if im.buckets is not None:
            if size is not None:
                raise ValueError(
                    f"transform: {what}: with Buckets(sizes=) or RandomSize each batch's shape is "
                    f"its bucket's: give the sizing transform no size, as in forebay.Resize(None)"
                )
            size = im.size
        elif size is None:
            raise ValueError(f"transform: {what}: a size, or Buckets(sizes=) or RandomSize")
        if fused.fill is not None:
            raise ValueError(f"transform: {what}: images letterbox in black; fill= is for video")
        if im.clips is not None and (fused.crop is not _Crop.NONE or fused.letterbox):
            raise ValueError(
                f"transform: {what}: image clips are cropped to their units' boxes; size them with "
                f"forebay.Resize((height, width))"
            )
        crop = _Crop.RANDOM_RESIZED if im.clips is not None else fused.crop
        if im.name and fused.at is not None:
            raise ValueError(
                f"transform: {what}: at=forebay.Point(...) applies to a column that one image reads"
            )
        if im.name and crop is _Crop.SHORT_EDGE:
            raise ValueError(
                f"transform: {what}: several images read column {im.column!r}, and each needs one "
                "size: use forebay.Resize or a crop"
            )
        return replace(
            im,
            size=size,
            crop=crop,
            crop_resize=fused.crop_resize,
            letterbox=fused.letterbox,
            scale=fused.scale,
            ratio=fused.ratio,
            flip=fused.flip,
            interpolation=fused.interpolation,
            stored_crop=fused.stored_crop,
            at=fused.at,
            sized=True,
            sized_by=", ".join(type(o).__name__ for o in fused.ops),
        )

    def _sized_video(self, vd: _Video, fused: Fused) -> _Video:
        """`vd` with a transform chain's opening sizing run as its decoder's output size and fit."""
        what = ", ".join(type(o).__name__ for o in fused.ops)
        if vd.sized:
            raise ValueError(
                f"transform: {what}: video column {vd.column!r} is sized already; one chain sizes "
                "it"
            )
        if fused.crop is not _Crop.NONE:
            raise ValueError(
                f"transform: {what}: the video decoder resizes each clip's region to a size, so a "
                "video chain opens with forebay.Resize((height, width)), fit=forebay.Fit.CONTAIN "
                "for a letterbox; random crops follow it on the decoded clips "
                "(forebay.RandomCrop, forebay.RandomAffine)"
            )
        size = fused.size
        if vd.buckets is not None:
            if size is not None:
                raise ValueError(
                    f"transform: {what}: with Buckets(sizes=) or RandomSize each batch's shape is "
                    f"its bucket's: forebay.Resize(None)"
                )
            size = vd.size
        elif size is None:
            raise ValueError(f"transform: {what}: a size, or Buckets(sizes=) or RandomSize")
        pad = fused.fill if fused.fill is not None else ((0, 0, 0) if fused.letterbox else None)
        return replace(
            vd, size=size, fit=Fit.CONTAIN if fused.letterbox else Fit.SQUASH, pad=pad, sized=True
        )

    def _resolved_video(self, vd: _Video) -> _Video:
        """`vd` with its stored size filled in (a video column no transform sized)."""
        return vd if vd.size is not None else replace(vd, size=self._stored_size(vd.column))

    def _left_behind(self, targets: Mapping[str, Role | str] | None) -> dict[str, Role]:
        """Return the spatial targets decoder-side sizing would not handle.

        Those are the masks, points, boxes, depth, flow or camera matrices `targets` declares (the
        sources' and the stages' declarations), the sized columns themselves included: the decoder
        resamples them as photos, which would blend mask labels and leave flow values unscaled."""
        from forebay.geometric import _targets_of

        if targets is None:
            return {}
        return {c: r for c, r in _targets_of(targets).items() if r not in (Role.IMAGE, Role.NONE)}

    def _refuse_left_behind(self, what: str, left: Mapping[str, Role], why: str) -> None:
        """Raise for spatial targets that cannot follow decoder-side sizing (see `_left_behind`)."""
        if left:
            listed = ", ".join(f"{c} ({r.name})" for c, r in sorted(left.items()))
            raise ValueError(
                f"transform: {what} run in the decoder, before the batch exists, and {listed} "
                f"cannot follow them: {why}. Size everything after decoding instead: keep the "
                "images' stored size and use a geometric op such as RandomCrop, which moves "
                "every target by its role"
            )

    def _followers(
        self,
        what: str,
        specs: Sequence[_Image],
        cols: Sequence[str],
        left: Mapping[str, Role],
        video: bool,
    ) -> tuple[dict[str, Role], list[str]]:
        """Split a sizing chain's spatial targets into those `FollowCrops` moves and mask images.

        The decoder sizes mask image columns itself, by nearest neighbour, with the images' crops.

        Raises:
            ValueError: A target cannot follow: the chain sizes video, image clips or only masks, or
                an image column holds a spatial target other than a mask."""
        if not left:
            return {}, []
        if video:
            self._refuse_left_behind(
                what, left, "video clips are sized in the video decoder, which moves no targets"
            )
        if any(m.clips is not None and m.key in cols for m in specs):
            self._refuse_left_behind(
                what, left, "image clips are cropped to their units' boxes, which move no targets"
            )
        by_col = {m.key: m for m in specs}
        images = {c: r for c, r in left.items() if c in by_col}
        bad = {c: r for c, r in images.items() if r not in VALUES}
        if bad:
            self._refuse_left_behind(
                what,
                bad,
                "only masks and depth follow as image columns; read the others with Tensor",
            )
        masks = [c for c in images if by_col[c].sized]
        if masks:
            self._refuse_left_behind(
                what, {c: images[c] for c in masks}, "they are sized by an earlier chain"
            )
        if not any(c in by_col and c not in images for c in cols):
            raise ValueError(
                f"transform: {what}: {list(cols)} are masks; the chain sizes an image column, and "
                "its masks follow it"
            )
        return {c: r for c, r in left.items() if c not in by_col}, list(images)

    def _following(self, targets: Mapping[str, Role]) -> Pipeline:
        """This pipeline with `targets` following the decoder's crops (earlier chain sized images).

        Raises:
            ValueError: A target is an image column that the decoder did not size as a mask."""
        from forebay.geometric import FollowCrops

        specs = ([self._image] if self._image is not None else []) + list(self._more_images)
        sized = [m for m in specs if m.sized]
        owner = self._owners()
        cropped = {self._key_of(m.key) for m in sized}
        spatial = {
            self._engine_key(c): r
            for c, r in targets.items()
            if r not in (Role.IMAGE, Role.NONE) and owner.get(c) in cropped
        }
        if not sized or not spatial:
            return self
        by_col = {m.key: m for m in specs}
        bad = {
            c: r
            for c, r in spatial.items()
            if c in by_col
            and (r not in VALUES or by_col[c].interpolation is not Interpolation.NEAREST)
        }
        self._refuse_left_behind(
            sized[0].sized_by or "the sizing transforms",
            bad,
            "the decoder sized them as photos; name them in the targets of the chain that sizes "
            "the images",
        )
        maps = list(self._maps)
        for m in sized:
            image = self._key_of(m.key)
            keys = {self._key_of(c): r for c, r in spatial.items() if c not in by_col}
            follow = {k: r for k, r in keys.items() if owner.get(k) == image}
            if not follow:
                continue
            found = (
                i for i, f in enumerate(maps) if isinstance(f, FollowCrops) and f.image == image
            )
            at = next(found, None)
            if at is None:
                crop = ImageKey.CROP.value if specs[0] is m else meta_of(m.key, ImageKey.CROP)
                # (first: before any stage changes the batch)
                maps.insert(0, FollowCrops(follow, image, self._key_of(crop)))
            else:
                maps[at] = cast("FollowCrops", maps[at]).with_targets(follow)
        return replace(self, _maps=tuple(maps))

    def _owners(self) -> dict[str, str]:
        """The image each spatial target belongs to, by batch key."""
        from forebay import _declare

        return {
            s.column: s.belongs_to
            for s in self._declarations()
            if s.role in _declare.FOLLOWING and s.belongs_to is not None
        }

    def _alike(
        self, cols: Sequence[str], targets: Mapping[str, Role] | None, moves: bool
    ) -> list[tuple[int, tuple[str, ...], dict[str, Role] | None]]:
        """A chain's columns split into those one stage transforms together.

        Images of one random group share a stage and, when the chain moves targets, so do those of
        one size. Each entry is the group's draw salt, its columns and the targets that belong to
        them."""
        images = ([self._image] if self._image is not None else []) + list(self._more_images)
        specs = {self._key_of(m.key): m for m in images}
        parts: dict[tuple[int, object], list[str]] = {}
        for c in cols:
            m = specs.get(c)
            at = (0, None) if m is None else (m.salt, m.size if moves and m.sized else None)
            parts.setdefault(at, []).append(c)
        owner = self._owners()
        return [
            (
                salt,
                tuple(names),
                None
                if targets is None
                else {c: r for c, r in targets.items() if owner.get(c) in names},
            )
            for (salt, _), names in parts.items()
        ]

    def _check_built_targets(self) -> None:
        """Check, on the finished pipeline, that every spatial target follows decoder-side sizing.

        Columns read after the transform, and the targets of later stages, count too.

        Raises:
            ValueError: A spatial target would not follow the decoder's sizing."""
        from forebay.geometric import FollowCrops

        specs = ([self._image] if self._image is not None else []) + list(self._more_images)
        sized = [m for m in specs if m.sized]
        self._warn_still_coordinates(bool(sized))
        if not sized:
            return
        # Later stages' targets count when the lanes read them; a key a .map makes after decoding is
        # already in the sized images' coordinates.
        read = {t[0] for t in self._tensors} | set(self._fields) | {m.key for m in specs}
        stage_targets: dict[str, Role | str] = {}
        for m in self._maps:
            t = getattr(m, "targets", None)
            if isinstance(t, Mapping) and not isinstance(m, FollowCrops):
                stage_targets.update(
                    {e: v for k, v in t.items() if (e := self._engine_key(k)) in read}
                )
        left = self._left_behind(stage_targets or None)
        followed: set[str] = set()
        for f in self._maps:
            if isinstance(f, FollowCrops):
                followed |= {self._engine_key(k) for k in (*f.targets, *f.masks)}
        by_col = {m.key: m for m in specs}
        owner = self._owners()
        cropped = {self._key_of(m.key) for m in sized}
        missed = {
            c: r
            for c, r in left.items()
            if c not in followed
            and owner.get(self._key_of(c)) in cropped
            and not (
                c in by_col and r in VALUES and by_col[c].interpolation is Interpolation.NEAREST
            )
        }
        self._refuse_left_behind(
            sized[0].sized_by or "the sizing transforms",
            missed,
            "they were added after the chain that sizes the images; read them as sources (role=, "
            "belongs_to=) so they follow the chain that sizes the images",
        )

    def _warn_still_coordinates(self, sized: bool) -> None:
        """Warn about columns named as boxes or points that do not move with the image.

        They are list fields, and tensors without a role, beside transforms that move the image."""
        from forebay import sources as _sources
        from forebay.geometric import Geometric

        moved = sized or any(isinstance(m, Geometric) for m in self._maps)
        if not moved or "_still_warned" in self._state:
            return
        read = {s.column for s in self._lists}
        placed = {d.column for d in self._declarations()}
        still = [
            (n, f"forebay.Fields({n!r})")
            for n in _list_fields(self)
            if n not in read and _COORDINATES.search(n)
        ] + [
            (s.column, f"forebay.Tensor({s.column!r}) without a role=")
            for s in self._sources
            if isinstance(s, _sources.Tensor)
            and s.key not in placed
            and _COORDINATES.search(s.column)
        ]
        if still:
            self._state["_still_warned"] = True
            n, given = still[0]
            role = "BOXES" if "box" in n.lower() else "POINTS"
            warnings.warn(
                f"{given} is delivered as stored, and the image it goes with is "
                "resized, cropped or flipped. To move it with the image, read it as "
                f"forebay.Tensor({n!r}, role=forebay.Role.{role}, belongs_to=<the image>, pad=n)",
                stacklevel=2,
            )

    def _stored_size(self, column: str) -> tuple[int, int]:
        """The one `(height, width)` every image of `column` is stored at, from the recorded sizes.

        Raises:
            ValueError: The dataset records no sizes of `column`, or its images are not all one
                size."""
        k = f"_stored_size:{column}"
        if k in self._state:
            hw: tuple[int, int] = self._state[k]
            return hw
        a = self._attributes()
        names = _forebay.size_columns(column, list(a.keys()))
        src = self.plan.dataset
        if src.kind is SourceKind.MANIFEST and isinstance(src, Dataset):
            from forebay._manifest import read_meta

            have = read_meta(src._root.rstrip("/") + "/_forebay", src.endpoint)["blob_columns"]
            if column not in have:
                raise ValueError(
                    f"Image: the dataset stores no files or bytes in a column {column!r} (the "
                    f"columns that do: {', '.join(map(repr, have)) or 'none'})"
                )
        if names is None:
            raise ValueError(
                "Image: the images keep their stored size until a transform sizes them, and this "
                f"dataset records no sizes of column {column!r} (width, height) to check that they "
                "are all one size: open .transform() with a sizing transform such as "
                "forebay.Resize((224, 224)). forebay.index.files records the sizes of local images "
                "and warns which files it could not read"
            )
        both = np.stack([np.asarray(a[names[1]], np.int64), np.asarray(a[names[0]], np.int64)], 1)
        # (0 x 0: a file indexing could not read)
        read = both[(both > 0).all(1)]
        shapes, counts = np.unique(read if len(read) else both, axis=0, return_counts=True)
        if len(shapes) != 1:
            top = np.argsort(-counts)[:3]
            seen = ", ".join(
                f"{int(counts[i])} at {int(shapes[i][0])}x{int(shapes[i][1])}" for i in top
            )
            raise ValueError(
                f"Image: the images are not all one size, so they do not batch ({len(shapes)} "
                f"sizes, height x width: {seen}, ...): open .transform() with a sizing transform, "
                "such as forebay.Resize((224, 224)) or forebay.RandomResizedCrop(224)"
            )
        hw = (int(shapes[0][0]), int(shapes[0][1]))
        self._state[k] = hw
        return hw

    def _tensor_pixels(
        self, columns: Sequence[str], rest: Sequence[object]
    ) -> PixelNormalize | None:
        """The stage of `Normalize` alone on tensor columns `[C, H, W]` of other than 3 channels.

        `None` for other transforms and columns: `Augment` takes RGB."""
        from forebay.augment import Normalize
        from forebay.pixels import SCALE, PixelNormalize

        if len(rest) != 1 or not isinstance(rest[0], Normalize):
            return None
        kinds = {
            (int(shape[0]), dt)
            for name, dt, shape, ragged, _ in self._tensors
            if name in columns and len(shape) == 3 and not ragged
        }
        held = {name for name, *_ in self._tensors}
        if len(kinds) != 1 or not held.issuperset(columns):
            return None
        ((channels, dt),) = kinds
        if channels == 3 or dt not in SCALE:
            return None
        return PixelNormalize(rest[0], tuple(columns), channels, dt)

    def _pixel_stages(
        self,
        specs: Sequence[_Image],
        rest: Sequence[object],
        dtype: DTypeArg | None,
        cols: Sequence[str] = (),
        targets: Mapping[str, Target] | None = None,
    ) -> Pipeline:
        """Apply the transforms after the sizing ones to columns read with non-8-bit-RGB `Pixels`.

        Supports geometric ops (`RandomScale`, `RandomCrop`, `HFlip`, `VFlip`, `RandomAffine`)
        and `Normalize` (`forebay.pixels.PixelNormalize`), preserving dtype and bands.

        Raises:
            ValueError: Another transform follows the sizing ones, `dtype` is given, or the columns
                differ in their pixels."""
        from forebay.augment import HFlip, Normalize, VFlip
        from forebay.geometric import Geometric, RandomAffine, RandomCrop, RandomScale
        from forebay.pixels import PixelNormalize

        geo_types = (RandomScale, RandomCrop, HFlip, VFlip, RandomAffine)
        what = f"columns {[m.key for m in specs]} read with {specs[0].pixels!r}"
        others = [type(o).__name__ for o in rest if not isinstance(o, (*geo_types, Normalize))]
        norms = [o for o in rest if isinstance(o, Normalize)]
        geos = tuple(o for o in rest if isinstance(o, geo_types))
        if others or dtype is not None or len(norms) > 1:
            raise ValueError(
                f"transform: {what} take the sizing transforms, geometric ops "
                f"(RandomScale, RandomCrop, HFlip, VFlip, RandomAffine) and Normalize; "
                f"{others or (['Normalize'] if len(norms) > 1 else ['dtype='])} work on 8-bit RGB"
                + (
                    ". For one grey channel, read the images without pixels= and put "
                    "forebay.Grayscale() after them"
                    if specs[0].pixels is not None and specs[0].pixels.channels == 1
                    else ""
                )
            )
        if not rest:
            return self
        p = self
        if geos:
            target_cols = tuple(cols) if cols else tuple(m.key for m in specs)
            p = replace(
                p,
                _maps=p._maps
                + tuple(
                    Geometric(cast("tuple[_GeometricOp, ...]", geos), t, c, salt)
                    for salt, c, t in p._alike(target_cols, targets, True)
                ),
            )
        if not norms:
            return p
        if len({m.pixels for m in specs}) > 1:
            raise ValueError(
                f"transform: Normalize: {what} differ in their pixels; normalise them separately"
            )
        px = specs[0].pixels
        assert px is not None
        channels = (
            px.channels
            if px.channels is not None
            else _stored_pixels(p.plan.dataset, specs[0].column)[0]
        )
        stage = PixelNormalize(norms[0], tuple(m.key for m in specs), channels, px.dtype)
        return replace(p, _maps=p._maps + (stage,))

    def _pixels_wire(self, im: _Image) -> tuple[int, str, bool] | None:
        """The image engine's sample layout on the wire (`channels=None`: from the first header).

        Raises:
            ValueError: A mask column's first image stores colours."""
        if im.pixels is None:
            # A mask: one channel, in the type its first image stores.
            k = f"_mask_dtype:{im.column}"
            if k not in self._state:
                channels, alpha, stored = _stored_pixels(self.plan.dataset, im.column, True)
                if channels - alpha != 1:
                    raise ValueError(
                        f"Image({im.column!r}): the first image stores {channels - alpha} colour "
                        "channels, and a mask or depth map holds one value per pixel; "
                        "read colours with pixels=forebay.Pixels() and map them to classes "
                        "in a .map"
                    )
                self._state[k] = stored
            return 1, _PIXEL_DTYPES[self._state[k]], True
        if im.pixels.rgb8:
            return None
        n = im.pixels.channels
        if n is None:
            n = _stored_pixels(self.plan.dataset, im.column, im.mask)[0]
        return n, _PIXEL_DTYPES[im.pixels.dtype], im.mask

    def _resolved(self, im: _Image, plans: bool = False) -> _Image:
        """Return `im` with its stored size filled in.

        That is an image column no transform sized, or a centre crop of images stored at one
        size. `plans`: the images are only planned, not read.

        Raises:
            ValueError: Clips or boxes, which have no stored size, are read without a size."""
        if im.size is not None and not (im.stored_crop and im.crop_resize is None):
            return im
        if im.clips is not None and not plans:
            raise ValueError(
                "forebay.Image: clips, and images cropped to a box, need an output size: give one "
                "with transform(forebay.Resize((height, width))), after the CropBox if there is one"
            )
        hw = self._stored_size(im.column)
        if im.size is None:
            return replace(im, size=hw)
        # CenterCrop alone: the centre of the stored size, not resized.
        return replace(im, crop_resize=hw)

    def _reserved(self) -> dict[str, str]:
        """The keys this pipeline's engines write, each with what writes it (`forebay.keys`)."""
        from forebay import keys as K

        owned: dict[str, str] = {}

        def add(enum: type[StrEnum]) -> None:
            for m in enum:
                owned.setdefault(m.value, f"forebay.keys.{enum.__name__}.{m.name}")

        add(K.Meta)
        if self._on_failure is OnFailure.REPLACE:
            # Only batches that can hold zeroed samples carry it.
            del owned[K.Meta.VALID.value]
        if self._image is not None or self._more_images:
            add(K.ImageKey)
        if self._video is not None:
            add(K.VideoKey)
            for vd in (self._video, *self._more_videos):
                for feat in vd.feats:
                    owned.setdefault(
                        K.length_of(feat[0]),
                        f"the lengths of tensor {feat[0]!r} (forebay.keys.length_of)",
                    )
        if self._audio is not None:
            add(K.AudioKey)
        if self._media is not None:
            from forebay._media import MediaKey

            add(MediaKey)
        if self._patches is not None:
            add(K.PatchKey)
        if self._tokens is not None:
            add(K.TokenKey)
        for eng in self._engines():
            for k, what in eng.keys().items():
                owned.setdefault(k, what)
        if self._python is not None and self._windowed() is None:
            add(K.SampleKey)
        padded = self._padded_lists()
        for name in _list_fields(self):
            if name not in padded:
                owned.setdefault(
                    K.offsets_of(name),
                    f"the offsets of list field {name!r} (forebay.keys.offsets_of)",
                )
            owned.setdefault(
                K.length_of(name), f"the lengths of list field {name!r} (forebay.keys.length_of)"
            )
        for name, _dt, _shape, ragged, _dec in self._tensors:
            if ragged:
                owned.setdefault(
                    K.length_of(name), f"the lengths of tensor {name!r} (forebay.keys.length_of)"
                )
        return owned

    def _named(self) -> list[tuple[str, str]]:
        """The keys this pipeline's user-chosen names put in its batches: (key, what names it)."""
        from forebay import keys as K

        out: list[tuple[str, str]] = []
        for im in ([self._image] if self._image is not None else []) + list(self._more_images):
            out.append((im.key, "image" if im.name else "image column"))
            if im.clips is not None and im.clips.extra is not None:
                out.append((im.clips.extra.blob, "clip tensor column"))
        for vd in ([self._video] if self._video is not None else []) + list(self._more_videos):
            if self._more_videos:
                out.append((vd.column, "video column"))
            out.extend((feat[0], "tensor column") for feat in vd.feats)
        cut = {
            c
            for src in _routing.sources(self)
            if src.content in _routing.CHUNKED.values()
            for c in src.columns
        }
        out.extend((t[0], "tensor column") for t in self._tensors if t[0] not in cut)
        if (
            self._python is not None
            and self._python.columns is not None
            and self._windowed() is None
        ):
            out.extend((c, "column") for c in self._python.columns)
        out.extend((f, ".fields(...) name") for f in self._fields)
        out.extend(
            (K.is_null_of(f), ".fields(...) null mask (forebay.keys.is_null_of)")
            for f in self._fields
        )
        if self._python is None:
            out.extend((c, "Bytes column") for c in self._bytes)
        out = [(self._key_of(k), what) for k, what in out]
        for f in self._maps:
            writes = getattr(f, "writes", None)
            if callable(writes):
                out.extend((k, f"{type(f).__name__} output") for k in writes())
        return out

    def _check_names(self) -> None:
        """Raise when a user-chosen name is a key the pipeline's engines write.

        Raises:
            ValueError: A column, field or stage output has the name of a key forebay writes."""
        owned = self._reserved()
        for key, what in self._named():
            if key in owned:
                raise ValueError(
                    f"forebay: the {what} {key!r} is a key forebay writes into this pipeline's "
                    f"batches ({owned[key]}): give it another name (its source's name=, or a "
                    "stage's out=)"
                )

    def _route(self) -> _routing.Route:
        """The engines of this pipeline's sources, from the routing table (`forebay._routing`).

        Raises:
            ValueError: A source cannot be read on the plan's unit, or the sources' engines cannot
                be combined."""
        return _routing.route(self)

    def _check_lanes(self) -> None:
        """Raise unless the routing table gives every source an engine, and those engines combine.

        Raises:
            ValueError: The pipeline reads a source no engine reads on the plan's unit, or engines
                that do not join (another unit, or an engine without a join adapter)."""
        from forebay import _sets

        self._check_names()
        _sets.check_stages(self)
        if not _routing.sources(self):
            # A pipeline that reads nothing yet raises when iterated.
            return
        route = self._route()
        if route.joined and self._audio is not None:
            au, p = self._audio, self.plan
            given = [
                n
                for n, v in (
                    ("Buckets(seconds=)", au.buckets),
                    ("Budget", au.budget),
                    ("shuffle=StorageWindow", p._window),
                    (f"batching={type(p._rule).__name__}", p._rule),
                )
                if v is not None
            ]
            if given:
                raise ValueError(
                    "forebay: beside other sources, audio batches a fixed number of clips per "
                    f"step: {', '.join(given)} cannot be used with them"
                )
        if self._tokens is not None:
            self._check_token_plan()
        if self._fields and route.unit is _routing.Unit.TOKEN_WINDOWS:
            raise ValueError(
                "forebay: Fields: the tokens engine does not deliver dataset fields; read them "
                "from forebay.attributes by batch['row'] in a .map"
            )

    def _finalized(self) -> Pipeline:
        """Return this pipeline with every image column's stored size resolved.

        An image column that is not sized and not all one size fails here, when the pipeline is
        built, before anything is read, as does a combination of sources whose engines do not
        combine."""
        from forebay._decode import CHAT_IMAGES, UNSIZED, whole_option

        self._check_lanes()
        self._check_built_targets()
        for d in self._decoders:
            for k, v in d.decoder.options.items():
                if d.decoder.name == CHAT_IMAGES and v == UNSIZED:
                    key = k.removeprefix(whole_option(""))
                    raise ValueError(
                        f"forebay.Image({d.name!r}): the images of a conversation have sizes of "
                        f"their own: add .transform(forebay.Resize((height, width)), "
                        f"columns=[{key!r}]), or cut them into patches with "
                        "select=forebay.Patches()"
                    )
        p = self
        if self._image is not None:
            p = replace(
                p,
                _image=self._resolved(self._image),
                _more_images=tuple(self._resolved(m) for m in self._more_images),
            )
        if self._video is not None:
            p = replace(
                p,
                _video=self._resolved_video(self._video),
                _more_videos=tuple(self._resolved_video(m) for m in self._more_videos),
            )
        return p

    def _add_video(
        self,
        frames: int = 16,
        stride: int | None = None,
        fps: float | None = None,
        align: _Align = _Align.RANDOM,
        short: Short = Short.PAD,
        buckets: Sequence[Sequence[int]] | None = None,
        bucket_of: Sequence[int] | None = None,
        manifest: str | None = None,
        decode: VideoDecode = VideoDecode.AUTO,
        crop: _VideoCrop | Sequence[Sequence[float]] | None = None,
        crop_jitter: tuple[float, float] = (0.0, 0.0),
        offsets: Sequence[float] | None = None,
        spread: float | None = None,
        whole: bool = False,
        column: str = "media",
    ) -> Pipeline:
        """Read clips of a column of videos (`forebay.Video` under `forebay.Clips`)."""
        align = _Align.of(align, "Clips(at=)")
        short = Short.of(short, "Clips(short=)")
        decode = VideoDecode.of(decode, "Video(decode=)")
        if crop is not None and not isinstance(crop, (list, tuple)):
            crop = _VideoCrop.of(crop, "CropBox")
        if stride is not None and fps is not None:
            raise ValueError("give stride or fps, not both")
        shapes: tuple[tuple[int, int, int], ...] | None = None
        # The stored size, resolved at build.
        hw: tuple[int, int] | None = None
        if buckets is not None:
            shapes = tuple(
                (frames, int(s[0]), int(s[1])) if len(s) == 2 else (int(s[0]), int(s[1]), int(s[2]))
                for s in buckets
            )
            hw = (shapes[0][1], shapes[0][2])
        spec = _Video(
            frames,
            stride,
            fps,
            hw,
            manifest,
            align=align,
            short=short,
            decode=decode,
            crop=crop,
            crop_jitter=(crop_jitter[0], crop_jitter[1]),
            offsets=None if offsets is None else tuple(float(x) for x in offsets),
            spread=None if spread is None else float(spread),
            whole=bool(whole),
            buckets=shapes,
            sample_buckets=None if bucket_of is None else tuple(int(b) for b in bucket_of),
            column=column,
        )
        if self._video is not None and self._video.column != column:
            # Another camera: its own video lane, batched at the first camera's buckets.
            first = self._video
            if spec.buckets is not None and spec.buckets != first.buckets or bucket_of is not None:
                raise ValueError(
                    "Video: a further camera shares the first camera's buckets: give buckets= "
                    "and bucket_of= on the first .video() only"
                )
            spec = replace(
                spec,
                buckets=first.buckets,
                sample_buckets=first.sample_buckets,
                size=spec.size
                if first.buckets is None
                else (first.buckets[0][1], first.buckets[0][2]),
            )
            others = tuple(m for m in self._more_videos if m.column != column)
            return replace(self, _more_videos=others + (spec,))
        return replace(self._without_implicit_lane(), _video=spec)

    def _add_audio(
        self,
        rate: int = 16000,
        mono: bool = True,
        seconds: float | None = None,
        max_seconds: float = 30.0,
        buckets: Sequence[float] | None = None,
        column: str = "audio",
        budget: "Budget | None" = None,
    ) -> Pipeline:
        """Read an audio column (`forebay.Audio`), or a video's clip audio after `_add_video`.

        The latter is `ClipAudio`."""
        if self._video is not None:
            return replace(
                self,
                _video=replace(
                    self._video,
                    audio_rate=rate,
                    audio_channels=1 if mono else 2,
                    audio_seconds=seconds,
                ),
            )
        out = replace(
            self._without_implicit_lane(),
            _audio=_Audio(
                rate,
                1 if mono else 2,
                max_seconds,
                seconds,
                None if buckets is None else tuple(float(b) for b in buckets),
                column,
                budget,
            ),
        )
        out._check_resume_layout(out._start_step, out._resume_ranks)
        return out

    def _add_patches(
        self,
        size: int | tuple[int, int, int] = (96, 96, 96),
        samples: int = 4,
        pos: float = 1.0,
        neg: float = 1.0,
        ratios: Sequence[float] | None = None,
        pad_value: float = 0.0,
        intensity: Sequence[float] | None = None,
        decompress: On = On.AUTO,
        uniform: bool = False,
    ) -> Pipeline:
        """Cut patches of a volume dataset's arrays (`forebay.Patches` with `forebay.Tensor`)."""
        decompress = On.of_any(decompress, "Tensor(decompress=)", AUTO_ON)
        sz = (size,) * 3 if isinstance(size, int) else tuple(int(x) for x in size)
        if len(sz) != 3:
            raise ValueError("size: (D, H, W) or an int")
        if intensity is not None and len(intensity) not in (4, 5):
            raise ValueError("intensity: (a_min, a_max, b_min, b_max[, clip])")
        return replace(
            self._without_implicit_lane(),
            _patches=_Patches(
                (sz[0], sz[1], sz[2]),
                int(samples),
                float(pos),
                float(neg),
                None if ratios is None else tuple(float(r) for r in ratios),
                float(pad_value),
                None if intensity is None else tuple(intensity),
                decompress,
                bool(uniform),
            ),
        )

    def _add_python(
        self,
        fn: Callable[..., Any],
        columns: Sequence[str] | None = None,
        collate: Callable[[list[Any]], Any] | None = None,
        device: _DeviceArg | None = None,
        on_error: OnError = OnError.RAISE,
        blobs: Blobs = Blobs.VIEW,
        worker_init: Callable[[Worker], Any] | None = None,
    ) -> Pipeline:
        """Run a per-sample Python function (`forebay.Python`)."""
        from forebay.python_stage import _Python

        if self._decoders or self._windowed() is not None:
            raise ValueError(
                "forebay: Python on a pipeline with a decode or window engine (Tensor(decoder=), a "
                "column of rows of different lengths, forebay.Tensor of a Zarr array): a Python "
                "source joins no other engine; read those columns in its function, or the ragged "
                "ones padded (forebay.Tensor(column, pad=n))"
            )
        on_error = OnError.of(on_error, "Python(on_error=)")
        blobs = Blobs.of(blobs, "Python(blobs=)")
        return replace(
            self,
            _python=_Python(
                fn,
                None if columns is None else tuple(columns),
                collate,
                device,
                on_error,
                blobs,
                worker_init,
            ),
        )

    def _patch_args(self) -> tuple[tuple[str, int, tuple[int, int, int]], _LaneKw]:
        """This pipeline's box engine (`BoxLane.boxes`) and planner (`PatchPlanner`) arguments."""
        pa, p = self._patches, self.plan
        assert pa is not None
        kw: _LaneKw = dict(
            samples=pa.samples,
            pos=pa.pos,
            neg=pa.neg,
            ratios=None if pa.ratios is None else list(pa.ratios),
            uniform=pa.uniform,
            pad_value=pa.pad_value,
            seed=p.seed,
            start_step=self._start_step,
            dp_size=p.world_size,
            dp_rank=p.rank,
            shuffle=p.shuffle.value,
            threads=self._worker_threads(),
            lookahead=self._lookahead,
            device=self._device,
            max_batches_out=self._max_batches_out,
            io_limit=max(self._io_limit, 32),
            endpoint=p.dataset.endpoint,
            region=p.dataset.region,
        )
        pools = None if self._tuning is None else self._tuning.pools
        host_pool = pools is not None and bool(pools.decoded_pool_mb)
        gpu_pool = pools is not None and bool(pools.gpu_pool_mb)
        if gpu_pool and (host_pool or self._device is None or pa.decompress is On.CPU):
            raise ValueError(
                "forebay.tuning.Pools(gpu_pool_mb=) keeps the chunks that the GPU decompresses: it "
                "needs an output on a GPU, not decompress=forebay.On.CPU, and no "
                "decoded_pool_mb"
            )
        if host_pool and pa.decompress is On.GPU:
            raise ValueError(
                "forebay.tuning.Pools(decoded_pool_mb=) keeps chunks in host memory, and "
                "decompress=forebay.On.GPU never has them there: set gpu_pool_mb instead"
            )
        if self._device is None or host_pool:
            # CPU workers decompress.
            pass
        elif pa.decompress is On.AUTO and not gpu_pool and _volume_frame_kb(p.dataset) > 16:
            # Large or unknown frames: CPU.
            pass
        elif pa.decompress is not On.CPU:
            lib = _nvcomp_path()
            if lib is None and (gpu_pool or pa.decompress is On.GPU):
                raise ImportError(
                    "decompressing patches on the GPU needs nvCOMP: pip install "
                    "nvidia-libnvcomp-cu13 or -cu12"
                )
            if lib is not None:
                kw.update(gpu_decompress=True, nvcomp_lib=lib)
                # Choose the device first so the default pool never forces AUTO onto the GPU.
                if pools is None or (pools.gpu_pool_mb is None and pools.decoded_pool_mb is None):
                    kw["decoded_pool_mb"] = 256
        if pa.intensity is not None:
            a0, a1, b0, b1 = (float(x) for x in pa.intensity[:4])
            kw.update(
                intensity=(a0, a1, b0, b1, bool(pa.intensity[4]) if len(pa.intensity) > 4 else True)
            )
        kw.update(self._spec_kw())
        if self._tuning is not None:
            kw.update(self._tuning._engine_kw("patches"))
        return (p.dataset._root, p.local_batch_size, pa.size), kw

    def _iter_patches(self, lanes: list[_Lane]) -> _Gen:
        lane, batch_of = self._patch_lane(lanes)
        while True:
            step, batch = _trace.next_batch(lane, batch_of)
            self._propose(step + 1)
            yield step, batch

    def _patch_lane(
        self, lanes: list[_Lane], feed: _forebay.JoinFeed | None = None
    ) -> tuple[Any, Callable[[Any], _Step]]:
        """The box engine of this pipeline's patches (appended to `engines`) and its batch function.

        The function turns the engine's `next()` into a step's batch. `feed`: the engine takes its
        groups from a native join's shared feed and reports its failures to that join."""
        lib = self._lib
        args, kw = self._patch_args()
        lane = _forebay.BoxLane.boxes(
            *args,
            **kw,
            fields=_lane_fields(self),
            on_failure=self._engine_policy(),
            failure_log=self._log_as(PatchKey.IMAGE.value),
            report_failures=feed is not None,
            feed=feed,
        )
        lanes.append(lane)

        def batch_of(got: Any) -> _Step:
            (
                step,
                (image, label),
                (row_b, pos_b, epoch_b, _),
                (start_b, class_b, centre_b),
                failures,
                valid,
                (replaced, zeroed),
                field_ts,
            ) = got
            batch = {
                # float32 with intensity: the engine maps it.
                PatchKey.IMAGE.value: lib.wrap(image),
                PatchKey.LABEL.value: lib.wrap(label),
                Meta.ROW.value: np.frombuffer(row_b, np.int64),
                Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64),
                PatchKey.CLASS.value: lib.host(np.frombuffer(class_b, np.int64)),
                PatchKey.CENTER.value: lib.host(np.frombuffer(centre_b, np.int64).reshape(-1, 3)),
                PatchKey.START.value: lib.host(np.frombuffer(start_b, np.int64).reshape(-1, 3)),
                Meta.FAILURES.value: failures,
                PatchKey.REPLACED.value: replaced,
                "_valid": valid,
            }
            batch.update({n: lib.column(t) for n, t in field_ts})
            if zeroed:
                batch[_ZEROED] = zeroed
            return step, batch

        return lane, batch_of

    def _add_bytes(self, *columns: str) -> Pipeline:
        """Deliver the stored bytes of blob columns (`forebay.Bytes`)."""
        if not columns:
            raise ValueError("Bytes: name at least one blob column")
        cols = tuple(dict.fromkeys((*self._bytes, *columns)))
        return replace(self._without_implicit_lane(), _bytes=cols)

    def _without_implicit_lane(self) -> Self:
        """This pipeline without the rows engine that `fields` alone runs on, for another to take.

        The fields come with the other engine's batches."""
        from forebay.python_stage import FieldsOf

        if self._python is not None and isinstance(self._python.fn, FieldsOf):
            return replace(self, _python=None)
        return self

    def _has_lane(self) -> bool:
        """Whether the pipeline reads more than its fields.

        That is a media, tensor, token, patch or Python engine."""
        from forebay.python_stage import FieldsOf

        return (
            self._image is not None
            or bool(self._more_images)
            or bool(self._tensors)
            or self._video is not None
            or self._audio is not None
            or self._patches is not None
            or self._tokens is not None
            or bool(self._bytes)
            or bool(self._decoders)
            or (self._python is not None and not isinstance(self._python.fn, FieldsOf))
        )

    def _ragged_decoded(self) -> list[str]:
        """The ragged outputs of this pipeline's decoders."""
        return [o.name for d in self._decoders for o in d.outputs() if o.ragged]

    def _windowed(self) -> Windowed | None:
        """The window engine of this pipeline (`forebay.Tensor` of a Zarr array), if it has one."""
        from forebay._windows import Windowed

        fn = self._python.fn if self._python is not None else None
        return fn if isinstance(fn, Windowed) else None

    def _engines(self) -> list[Decoded | Windowed]:
        """The engines whose own declarations give their outputs: the window engine, decoders'."""
        w = self._windowed()
        return [*([w] if w is not None else []), *self._decoders]

    def _add_windows(self) -> Pipeline:
        """Read a Zarr array's windows, indexed one row per window.

        This is `forebay.Tensor` of a Zarr column."""
        from forebay.python_stage import _Python
        from forebay._windows import Windowed, sidecar

        base = self._without_implicit_lane()
        if (base._python is not None and base._windowed() is None) or base._decoders:
            raise ValueError(
                "forebay: forebay.Tensor of a Zarr array on a pipeline with a .python stage or a "
                "decode engine: a grid's windows join tensor and raw byte columns only"
            )
        side = sidecar(base)
        fn = Windowed(str(side["name"]), DType(side["dtype"]), tuple(int(n) for n in side["size"]))
        return replace(base, _python=_Python(fn, (), on_error=OnError.REPLACE))

    def _add_lane(self, decoder: Decoder, key: str | None = None) -> Pipeline:
        """Decode a column with a registered decoder.

        This is `forebay.Tensor(decoder=)`, `.npy` rows and `Image(select=)`.

        Args:
            decoder: The decoder, with its column.
            key: The source's batch key, which the first output takes. `None`: the outputs keep the
                decoder's names for them."""
        from forebay._decode import Decoded
        from forebay.kinds import kinds

        if not isinstance(decoder, Decoder):
            raise TypeError(f"Tensor(decoder=): a forebay.Decoder, not {type(decoder).__name__}")
        src = self.plan.dataset
        kind = (
            kinds(src).get(decoder.column)
            if isinstance(src, Dataset) and src.kind is SourceKind.MANIFEST
            else None
        )
        # Validated now, before anything is read.
        decoder.outputs(kind)
        base = self._without_implicit_lane()
        if base._python is not None:
            raise ValueError(
                "forebay: Tensor(decoder=) or a column of rows of different lengths on a pipeline "
                "with a .python stage or a window engine: those join no decode engine; read the "
                "column in the Python function, or padded (forebay.Tensor(column, pad=n))"
            )
        lane = Decoded(decoder, kind, key)
        others = tuple(d for d in base._decoders if d.name != lane.name)
        return replace(base, _decoders=(*others, lane))

    def _add_tokens(
        self,
        seq_len: int,
        column: str = "tokens",
        documents: Documents | None = None,
        fim: FIM | None = None,
        loss_mask: bool = False,
        packing: DocumentPacking | None = None,
        dtype: DType = DType.INT64,
        document_order: DocumentOrder = DocumentOrder.STORAGE,
    ) -> Pipeline:
        """Read windows of a token stream (`forebay.Tokens` under `forebay.TokenWindows`)."""
        if int(seq_len) < 1:
            raise ValueError("Tokens(seq_len=): a positive number of tokens")
        if (
            documents is not None
            and fim is not None
            and None not in (documents.eos, fim.eos)
            and documents.eos != fim.eos
        ):
            raise ValueError("Tokens: Documents(eos=) and FIM(eos=) differ")
        if loss_mask and fim is not None:
            raise ValueError(
                "Tokens: loss_mask and fim together: the rewrite moves the ids the mask covers"
            )
        if packing is not None and fim is not None:
            raise ValueError(
                "Tokens: packing and fim together: pack the documents, or rewrite them"
            )
        dtype = dtype_of(dtype, "Tokens(dtype=)")
        if dtype not in (DType.INT64, DType.INT32):
            raise ValueError("Tokens(dtype=): forebay.DType.INT64 or forebay.DType.INT32")
        if not isinstance(document_order, DocumentOrder):
            raise TypeError("TokenWindows(order=): a forebay.DocumentOrder")
        if packing is not None and document_order is DocumentOrder.SHUFFLED:
            raise ValueError(
                "Tokens: packing and DocumentOrder.SHUFFLED together: packing orders the "
                "documents itself"
            )
        return replace(
            self._without_implicit_lane(),
            _tokens=_Tokens(
                column,
                int(seq_len),
                documents,
                fim,
                bool(loss_mask),
                packing,
                dtype,
                document_order,
            ),
        )

    def _add_tensor(
        self,
        column: str,
        dtype: DType = DType.BFLOAT16,
        shape: Sequence[int] = (),
        ragged: bool = False,
        rate: float | None = None,
        seconds: float | None = None,
        decompress: On = On.AUTO,
    ) -> Pipeline:
        """Read a tensor column, or a clip's tensor after `_add_video` (`forebay.Tensor`)."""
        dtype = dtype_of(dtype, "Tensor(dtype=)")
        decompress = On.of_any(decompress, "Tensor(decompress=)", AUTO_ON)
        if self._video is not None:
            if any(f[0] == column for f in self._video.feats):
                raise ValueError(f"Tensor after .video(): {column!r} is already delivered")
            shp = tuple(int(x) for x in shape)
            entry: tuple[str, float | None, float | None, DType, tuple[int, ...]]
            if rate is None:
                if not shp:
                    raise ValueError("Tensor after .video() without rate: give the item's shape")
                if seconds is not None:
                    raise ValueError("Tensor(seconds=) is for a window (rate=)")
                entry = (column, None, None, dtype, shp)
            else:
                if not rate > 0:
                    raise ValueError(
                        "Tensor after .video(): rate= must be positive (rows per second)"
                    )
                if seconds is None and self._video.fps is None:
                    raise ValueError(
                        "Tensor after .video(stride=): give seconds= (a clip's span in "
                        "seconds differs per video)"
                    )
                entry = (column, float(rate), seconds, dtype, shp)
            return replace(self, _video=replace(self._video, feats=self._video.feats + (entry,)))
        if rate is not None or seconds is not None:
            raise ValueError(
                "Tensor(rate=, seconds=) are for a window per clip: call .video() first"
            )
        p = self._without_implicit_lane()
        return replace(
            p, _tensors=p._tensors + ((column, dtype, list(shape), bool(ragged), decompress),)
        )

    def to_torch(
        self,
        device: _DeviceArg | list[_DeviceArg] | tuple[_DeviceArg, ...] = "cuda",
        max_failures: int | None = None,
        max_failure_rate: float | None = None,
        on_failure: OnFailure | None = None,
        tuning: Tuning | None = None,
    ) -> Pipeline:
        """Deliver batches as PyTorch tensors.

        ```python
        train = pipe.to_torch("cuda:0")
        # stop at the first unreadable sample
        val = val_pipe.to_torch("cuda:0", max_failures=0)
        cpu = pipe.to_torch("cpu")
        ```

        The tensors are ready to use on your current CUDA stream, so the loop needs no `.cuda()` or
        `pin_memory`. Metadata such as `batch["row"]` stays on the host as NumPy arrays.

        Args:
            device: A device string, index or `torch.device`. With a list of CUDA devices, each step
                yields a list with one batch per device. With `n` devices, device `i` takes
                data-parallel rank `rank * n + i`.
            max_failures: Raise [`TooManyFailures`][forebay.errors.TooManyFailures] once more than
                this many samples failed. `None` sets no limit.
            max_failure_rate: Raise it once more than this fraction of the newest samples failed
                (default 0.1; 1 sets no limit). They are the last 5,000 to 10,000, or a shorter
                run's from the 1,000th sample on. The loop warns at a tenth of it.
            on_failure: What a sample that cannot be read or decoded becomes. `OnFailure.REPLACE`,
                the default, puts another sample of the batch in its place, which suits training.
                `ZERO` sets it to zero, which suits evaluation. `REPLACE_OR_ZERO` replaces it, and
                sets a step to zero when all of its samples failed. The last two add
                `batch["valid"]`, a bool per sample on the output device that is False for the
                samples set to zero.
            tuning: Settings for threads, prefetching and IO, as a [`Tuning`][forebay.Tuning].
                [`forebay.tune`][forebay.tune] measures good values. `None` keeps the current ones.

        Returns:
            A pipeline that delivers PyTorch tensors.

        Raises:
            TypeError: `tuning` or `on_failure` has the wrong type.
            ValueError: `device` is not a device, `max_failures` is negative, or `max_failure_rate`
                is not from 0 to 1."""
        return self._output(
            "to_torch",
            device,
            max_failures=max_failures,
            max_failure_rate=max_failure_rate,
            on_failure=on_failure,
            tuning=tuning,
        )

    def _output(
        self,
        method: str,
        device: _DeviceArg | list[_DeviceArg] | tuple[_DeviceArg, ...],
        max_failures: int | None,
        max_failure_rate: float | None,
        on_failure: OnFailure | None,
        tuning: Tuning | None,
    ) -> Pipeline:
        """This pipeline with the settings that every `to_*` takes; errors name `method`."""
        _check_tuning(tuning, f"{method}(tuning=)")
        if max_failures is not None:
            at_least(max_failures, 0, f"{method}(max_failures=)")
        if max_failure_rate is not None:
            fraction(max_failure_rate, f"{method}(max_failure_rate=)")
        tuning = self._tuning if tuning is None else tuning
        knobs: dict[str, Any] = tuning.pipeline_overrides() if tuning is not None else {}
        fail: dict[str, Any] = dict(
            _max_failures=self._max_failures if max_failures is None else max_failures,
            _max_failure_rate=self._max_failure_rate
            if max_failure_rate is None
            else max_failure_rate,
            _on_failure=self._on_failure
            if on_failure is None
            else OnFailure.of(on_failure, f"{method}(on_failure=)"),
            _tuning=tuning,
        )
        if isinstance(device, (list, tuple)):
            idx = [_device_index(x) for x in device]
            devs = tuple(d for d in idx if d is not None)
            if len(devs) != len(idx):
                raise ValueError(
                    f"{method}(device=[...]): a list of CUDA devices (one CPU pipeline: "
                    "device='cpu')"
                )
            return replace(
                self, _devices=devs, _device=devs[0], _library="torch", **knobs, **fail
            )._finalized()
        return replace(
            self, _device=_device_index(device), _library="torch", **knobs, **fail
        )._finalized()

    def to_jax(
        self,
        device: int = 0,
        max_failures: int | None = None,
        max_failure_rate: float | None = None,
        on_failure: OnFailure | None = None,
        tuning: Tuning | None = None,
    ) -> Pipeline:
        """Deliver batches as JAX arrays on a GPU.

        ```python
        for step, batch in pipe.to_jax().epoch(0):
            # a jitted function
            state, loss = train_step(state, batch["image"], batch["label"])
        ```

        The arrays are passed to JAX without a copy. Metadata such as `batch["row"]` stays on the
        host as NumPy arrays. PyTorch is not needed. [`map`][forebay.Pipeline.map] functions run
        when the batch is delivered, not ahead of time.

        Args:
            device: The index of the GPU in `jax.devices("gpu")`.
            max_failures: Raise once more than this many samples could not be read. `None` sets no
                limit.
            max_failure_rate: Raise once more than this fraction of the newest samples could not be
                read, as in [`to_torch`][forebay.Pipeline.to_torch].
            on_failure: What a sample that cannot be read or decoded becomes, as in
                [`to_torch`][forebay.Pipeline.to_torch].
            tuning: Settings for threads, prefetching and IO. `None` keeps the current ones.

        Returns:
            A pipeline that delivers JAX arrays."""
        p = self._output(
            "to_jax",
            device,
            max_failures=max_failures,
            max_failure_rate=max_failure_rate,
            on_failure=on_failure,
            tuning=tuning,
        )
        return replace(p, _library="jax")._finalized()

    def to_dlpack(
        self,
        device: int | None = 0,
        max_failures: int | None = None,
        max_failure_rate: float | None = None,
        on_failure: OnFailure | None = None,
        tuning: Tuning | None = None,
    ) -> Pipeline:
        """Deliver batches as forebay's own tensors, for libraries reading DLPack or a raw pointer.

        ```python
        for step, batch in pipe.to_dlpack(0).epoch(0):
            x = cupy.from_dlpack(batch["image"])                    # through DLPack

        for step, batch in pipe.to_dlpack(0).epoch(0):
            with batch["image"].export(stream) as view:             # as a raw pointer
                launch(view.ptr, view.shape, view.dtype)
        ```

        Each array is a [`GpuTensor`][forebay._forebay.GpuTensor], or a `HostTensor` with
        `device=None`. A `GpuTensor` can be handed over only once, in one of the two ways above. In
        both, the consumer's CUDA stream waits for the batch, and forebay reuses the memory only
        after the work queued on that stream.

        With `export`, run all work on the memory on the stream you passed, and stop using the
        pointer when the `with` block ends. [Raw pointers and streams](../guides/dlpack.md) explains
        the rules.

        View a `HostTensor` in place with `np.asarray(t)`.

        Args:
            device: The CUDA device index. `None` runs the pipeline on the CPU.
            max_failures: Raise once more than this many samples could not be read. `None` sets no
                limit.
            max_failure_rate: Raise once more than this fraction of the newest samples could not be
                read, as in [`to_torch`][forebay.Pipeline.to_torch].
            on_failure: What a sample that cannot be read or decoded becomes, as in
                [`to_torch`][forebay.Pipeline.to_torch].
            tuning: Settings for threads, prefetching and IO. `None` keeps the current ones.

        Returns:
            A pipeline that delivers forebay tensors."""
        p = self._output(
            "to_dlpack",
            "cpu" if device is None else device,
            max_failures=max_failures,
            max_failure_rate=max_failure_rate,
            on_failure=on_failure,
            tuning=tuning,
        )
        return replace(p, _library="dlpack")._finalized()

    def to_numpy(
        self,
        device: int | None = None,
        max_failures: int | None = None,
        max_failure_rate: float | None = None,
        on_failure: OnFailure | None = None,
        tuning: Tuning | None = None,
    ) -> Pipeline:
        """Deliver batches as NumPy arrays in host memory.

        ```python
        for step, batch in pipe.to_numpy().epoch(0):
            print(batch["image"].shape)
        ```

        By default the whole pipeline runs on the CPU. Pass a GPU index to decode and transform on
        that GPU and copy the results back, for example to inspect what training would see.

        Args:
            device: The CUDA device to run on. `None` runs on the CPU.
            max_failures: Raise once more than this many samples could not be read. `None` sets no
                limit.
            max_failure_rate: Raise once more than this fraction of the newest samples could not be
                read, as in [`to_torch`][forebay.Pipeline.to_torch].
            on_failure: What a sample that cannot be read or decoded becomes, as in
                [`to_torch`][forebay.Pipeline.to_torch].
            tuning: Settings for threads, prefetching and IO. `None` keeps the current ones.

        Returns:
            A pipeline that delivers NumPy arrays.

        Raises:
            RuntimeError: The pipeline runs on the CPU but uses a GPU-only feature, such as NVDEC or
                a Triton kernel.
            TypeError: An array is bfloat16, which NumPy does not have."""
        p = self._output(
            "to_numpy",
            "cpu" if device is None else device,
            max_failures=max_failures,
            max_failure_rate=max_failure_rate,
            on_failure=on_failure,
            tuning=tuning,
        )
        return replace(replace(p, _library="dlpack")._finalized(), _library="numpy")

    @property
    def _lib(self) -> Library:
        """This pipeline's array library adapter (forebay._arrays.Library), made once."""
        lib = self._state.get("_lib")
        if lib is None or lib.index != self._device or lib.name != self._library:
            from forebay._arrays import adapter

            lib = self._state["_lib"] = adapter(self._library, self._device)
        return lib

    def tuned(self, tuning: Tuning | None) -> Pipeline:
        """Apply runtime settings without choosing an output.

        Use this for a pipeline that has no `to_*` call. The `to_*` methods take `tuning=`
        themselves.

        Args:
            tuning: The [`Tuning`][forebay.Tuning] to apply. `None` restores the defaults.

        Returns:
            A pipeline with the settings."""
        _check_tuning(tuning, "tuned(tuning=)")
        overrides: dict[str, Any] = tuning.pipeline_overrides() if tuning is not None else {}
        return replace(self, _tuning=tuning, **overrides)

    def _add_fields(self, *names: str, missing: int = -1) -> Pipeline:
        """Deliver dataset columns (`forebay.Fields`)."""
        from forebay.python_stage import FieldsOf, _Python

        p = replace(self, _fields=self._fields + tuple(names))
        if missing != -1:
            p = replace(p, _missing=self._missing + tuple((n, missing) for n in names))
        if names and not p._has_lane() and p._python is None:
            p = replace(p, _python=_Python(FieldsOf(), ()))
        return p

    def _padded_lists(self) -> set[str]:
        """The list columns delivered padded (`forebay.Tensor(pad=)`): they have no offsets."""
        return {s.column for s in self._lists if s.pad is not None}

    def _attributes(self) -> Attributes:
        """The dataset's columns and annotations, one value per row.

        `forebay.attributes` of the plan's dataset; for a grid, its dataset of windows."""
        from forebay.annotations import attributes

        src = self.plan.dataset
        if src.kind in (SourceKind.FOLDER, SourceKind.PACK):
            # Read once per pipeline.
            if "_listed" not in self._state:
                self._state["_listed"] = attributes(src)
            listed: Attributes = self._state["_listed"]
            return listed
        return attributes(src)

    def _unit_attributes(self) -> UnitAttributes | None:
        """Return the attributes of each unit, when the plan samples annotated spans.

        Each unit also has its video's `row` and its `start` and `end` in seconds.

        Returns:
            The attributes, or `None` unless the plan's `units` are `Intervals` or `TimeWindows`."""
        from forebay.spec import unit_attributes

        u = self._units
        if not isinstance(u, (_Intervals, _TimeWindows)):
            return None
        if "_units" not in self._state:
            self._state["_units"] = unit_attributes(self._attributes(), u)
        ua: UnitAttributes = self._state["_units"]
        return ua

    def _distribution(self, by: str | None = None) -> tuple[I64, NDArray] | None:
        """Each row's group under `by`, and the plan's intended uses per epoch of each group.

        `by`: a category attribute or one of integer values, such as a camera or source; `None`
        groups by the attribute the plan's batch rule groups by, else by `label`. The intended uses
        are the rows' expected uses after `where`, `rows` and the weights, summed per group. None
        when the rows have no such attribute or the plan samples units.

        Raises:
            ValueError: `by` names an attribute that does not group rows (fractions or tags)."""
        if self._units is not None:
            return None
        attr = (
            by
            if by is not None
            else (
                self.plan._rule.attr
                if self.plan._rule is not None and self.plan._rule.attr is not None
                else "label"
            )
        )
        try:
            a = self._attributes()
        except (FileNotFoundError, KeyError, ValueError):
            # No attribute table.
            return None
        if attr not in a:
            if by is not None:
                raise ValueError(
                    f"by={by!r}: the dataset has no such attribute (have {sorted(a.keys())})"
                )
            return None
        from forebay.spec import _groups

        # Grouped as the batch rules group: a category, or integer values.
        try:
            codes_or_none, tags, _ = _groups(a, attr)
        except ValueError as e:
            if by is None and self.plan._rule is None:
                # The default attribute of a regression dataset groups nothing.
                return None
            raise ValueError(f"by={attr!r}: {e}") from e
        if codes_or_none is None or tags is not None:
            raise ValueError(f"by={attr!r}: tags give a row several groups; group by a category")
        codes = np.asarray(codes_or_none).astype(np.int64)
        import warnings

        # Rule warnings are raised once, at the plan check.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w_list, _, _, _ = self._spec()
        w = np.ones(len(codes)) if w_list is None else np.asarray(w_list, np.float64)
        if len(w) != len(codes):
            return None
        keep = (codes >= 0) & (w > 0)
        if not keep.any():
            return None
        return codes, np.bincount(codes[keep], weights=w[keep])

    def _label_distribution(self) -> NDArray | None:
        """The plan's intended label frequencies (`_distribution()`'s), or None."""
        d = self._distribution()
        return None if d is None else d[1]

    def _spec(self) -> tuple[NDArray | None, str | None, str, NDArray | None]:
        """(weights or None, the engines' rule and policy names (None: no rule), groups or None).

        Weights are float64 and groups uint32 arrays: the planners read them through the buffer
        protocol."""
        from forebay.spec import Homogeneous, Term, compile_weights, rule_groups

        p = self.plan
        if self._image is not None and self._image.buckets:
            # Variable-size batches: every batch one bucket (strict: never mixed shapes).
            bucket_groups = np.ascontiguousarray(self._image_buckets(), np.uint32)
            bucket_w: NDArray | None = None
            if (
                p.where is not None
                or p.rows is not None
                or isinstance(p.weights, Term)
                or p.epoch_size is not None
            ):
                attrs: Attributes | UnitAttributes = self._attributes()
                wa = compile_weights(
                    attrs,
                    p.where,
                    p.weights if isinstance(p.weights, Term) else None,
                    keep=None if p.rows is None else _working.selection(p.rows, attrs.rows),
                )
                if p.weights is not None and not isinstance(p.weights, Term):
                    wa = wa * np.asarray(p.weights, float)
                if p.epoch_size is not None:
                    wa = wa * (p.epoch_size / wa.sum())
                bucket_w = np.ascontiguousarray(wa, np.float64)
            elif p.weights is not None:
                bucket_w = np.asarray(p.weights, np.float64)
            return bucket_w, Homogeneous().spec(), RulePolicy.STRICT.value, bucket_groups
        rule = None if p._rule is None else p._rule.spec()
        policy = RulePolicy.CARRY.value if p._rule is None else p._rule.policy.value
        on_attr = p._rule is not None and p._rule.attr is not None
        uses_attrs = (
            p.where is not None
            or p.rows is not None
            or isinstance(p.weights, Term)
            or on_attr
            or p.epoch_size is not None
        )
        if not uses_attrs:
            plain_w = (
                None
                if p.weights is None or isinstance(p.weights, Term)
                else np.asarray(p.weights, np.float64)
            )
            self._check_label_rule(plain_w)
            return plain_w, rule, policy, None
        # Cached per plan and dataset version: a hit skips loading attributes unless a rule needs
        # them.
        wkey = None if on_attr else _working.key(p, self._units)
        cached = None if wkey is None else _working.load(wkey)
        if cached is not None:
            w = cached
            if p._rule is not None:
                self._check_label_rule(w)
            return np.ascontiguousarray(w, np.float64), rule, policy, None
        units = self._unit_attributes()
        attrs = units or self._attributes()
        keep = None
        if p.rows is not None:
            sel = _working.selection(p.rows, self._attributes().rows)
            keep = sel[units.row] if units is not None else sel
        w = compile_weights(
            attrs, p.where, p.weights if isinstance(p.weights, Term) else None, keep=keep
        )
        if p.weights is not None and not isinstance(p.weights, Term):
            pw = np.asarray(p.weights, float)
            w = w * (pw[units.row] if units is not None and len(pw) != attrs.rows else pw)
        if p.epoch_size is not None:
            w = w * (p.epoch_size / w.sum())
        if wkey is not None:
            _working.save(wkey, w)
        groups = rule_groups(attrs, p._rule) if on_attr and p._rule is not None else None
        if groups is not None and p._rule is not None:
            _check_rule_feasible(
                p._rule, np.asarray(groups)[np.asarray(w) > 0], p.global_batch_size
            )
        elif p._rule is not None and not isinstance(self._units, _UnitTable) and units is None:
            self._check_label_rule(np.asarray(w))
        if isinstance(self._units, _UnitTable):
            # Row-level spec over a unit table: one value per unit (the lane weights per unit).
            vid = np.asarray(self._units.video, np.int64)
            w = w[vid]
            groups = None if groups is None else groups[vid]
        return (
            np.ascontiguousarray(w, np.float64),
            rule,
            policy,
            None if groups is None else np.ascontiguousarray(groups, np.uint32),
        )

    def _check_label_rule(self, w: NDArray | None) -> None:
        """Check a rule over the labels (`attr=None`) against the kept rows' labels (`w > 0`)."""
        rule = self.plan._rule
        if rule is None or rule.attr is not None or not isinstance(rule, (Distinct, PerBatch)):
            return
        try:
            a = self._attributes()
        except (
            FileNotFoundError,
            KeyError,
        ):
            # No attribute table: the planner reads the labels itself.
            return
        if "label" not in a:
            return
        labels = np.asarray(a["label"])
        _check_rule_feasible(
            rule,
            labels if w is None or len(w) != len(labels) else labels[w > 0],
            self.plan.global_batch_size,
        )

    def transform(
        self,
        *ops: _TransformOp,
        columns: Sequence[str] | None = None,
        dtype: DTypeArg | None = None,
    ) -> Pipeline:
        """Resize, crop, flip and augment images or video, then convert them to floating point.

        The transforms match torchvision's, and their random draws come from the plan's seed, so a
        resumed run repeats them exactly.

        ```python
        train = forebay.Pipeline(plan, forebay.Image()).transform(
            forebay.RandomResizedCrop(224),
            forebay.HFlip(),
            forebay.ColorJitter(0.4, 0.4, 0.4),
            forebay.Normalize(MEAN, STD),
        )
        ```

        List the transforms in this order, with at most one of each kind:

        | stage | transforms |
        |---|---|
        | a box | `CropBox` |
        | sizing | `Resize`, `CenterCrop`, `RandomResizedCrop`, `ResizeShortestEdge`, `Pad` |
        | geometric | `RandomScale`, flips, `RandomCrop`, `RandomAffine`; or `RandAugment` alone |
        | colour | `ColorJitter`, `RandomGrayscale`, `RandomGamma` |
        | blur and noise | `GaussianBlur` or `BoxBlur`, `RandomSolarize`, `RandomNoise` |
        | one grey channel | `Grayscale` |
        | normalisation | `Normalize` |
        | erasing | `RandomErasing`, `Occlude` |

        Sizing transforms, and an `HFlip` right after them, run inside the decoder. The rest run on
        the whole batch.

        A chain of transforms keeps `uint8` images as `uint8` (`[0, 255]`, a quarter of the size
        of `float32`) unless `Normalize` or an explicit `dtype=` is given. Internally, photometric
        ops compute in `float32` and round back to `uint8` once at the end. `dtype=torch.float32`
        (or `forebay.DType.FLOAT32`) converts them to `[0, 1]`. Passing `uint8` with `Normalize`
        raises `ValueError`. Images that an earlier `.map` made may be `uint8`, or `float32` in
        `[0, 1]`.

        Masks, boxes, points and optical flow follow the image's crop, flip and other geometric
        changes: the ones their sources declare (`role=`, `belongs_to=`), and the keys an earlier
        `.map` declares (`map(targets=)`):

        ```python
        pipe = (
            forebay.Pipeline(
                plan,
                forebay.Image(),
                forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=100),
            )
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
        )
        ```

        `pad=100` delivers up to 100 boxes per image, with `batch["boxes_len"]` real ones; leave it
        out when every image has the same number.

        Read such columns before the chain that sizes the images. The
        [Transforms guide](../guides/augment.md) shows the effect of each transform and how targets
        follow.

        Args:
            *ops: The transforms, in the order above.
            columns: The batch keys to transform. The default is the pipeline's only image (an
                `Image` of `Role.IMAGE`), or `"video"` for clips. All frames of a clip get the same
                draw.
            dtype: The output type, such as `torch.bfloat16`. With no transforms, this only converts
                the images, to `[0, 1]`.

        Returns:
            A pipeline with the transforms.

        Raises:
            TypeError: An argument is not a transform.
            ValueError: The transforms are out of order or repeated, an image column is sized twice,
                a transform's options are invalid, or a target cannot follow the transforms."""
        ops = tuple(frozen(o) for o in ops)
        from forebay.augment import Augment
        from forebay.geometric import lowered
        from forebay.sizing import fuse

        from forebay import _bind, _declare

        # (the followers declared on the sources and by earlier maps move with their images)
        targets: Mapping[str, Role] | None = _declare.targets(self._declarations()) or None
        cols = tuple(columns) if columns is not None else self._default_columns()
        ecols = tuple(self._engine_key(c) for c in cols)
        if (conversations := self._sized_conversations(cols, ops, dtype)) is not None:
            return conversations
        written, box = ops, None
        if ops and isinstance(ops[0], CropBox):
            box, ops = ops[0], ops[1:]
        fused, rest = fuse(ops)
        # (a chain of scales and crops that the engine cannot run raises here)
        lowered(rest)
        p = replace(self, _written=(*self._written, _as_written("transform", written)))
        from forebay._offsets import Offsets
        from forebay.text import Text as _TextStage

        # (row gathers and texts: any order, they read no pixels; nor do the transforms of other
        # images read these)
        own = {*cols, *(c for c, image in self._owners().items() if image in cols)}
        before = [
            m
            for m in self._maps
            if not isinstance(m, (Offsets, _TextStage)) and not own.isdisjoint(_transformed(m, own))
        ]
        opening = ((box,) if box is not None else ()) + (fused.ops if fused is not None else ())
        if opening and before:
            raise ValueError(
                f"transform: {', '.join(type(o).__name__ for o in opening)} run in the decoder, "
                f"before every stage, so they cannot follow the {type(before[-1]).__name__} "
                "stage added before them: put the transform chain that sizes the images before "
                ".map() and the other stages"
            )
        if box is not None:
            p = _bind.boxed(p, box, ecols)
        from forebay.geometric import (
            FollowCrops,
            Geometric,
            HFlip,
            RandomAffine,
            RandomCrop,
            RandomScale,
            VFlip,
        )

        if fused is not None:
            what = ", ".join(type(o).__name__ for o in fused.ops)
            specs = ([p._image] if p._image is not None else []) + list(p._more_images)
            videos = ([p._video] if p._video is not None else []) + list(p._more_videos)
            # (a video's engine key: "video" for the one camera, each camera's column for several)
            vcols = [
                m for m in videos if (m.column if p._more_videos else VideoKey.VIDEO.value) in ecols
            ]
            if not any(m.key in ecols for m in specs) and not vcols:
                raise ValueError(
                    f"transform: {what} size image and video columns, and none of {list(cols)} is "
                    "one"
                )
            etargets = (
                None if targets is None else {self._engine_key(k): r for k, r in targets.items()}
            )
            owner = self._owners()
            left = {
                c: r
                for c, r in self._left_behind(etargets).items()
                if owner.get(self._key_of(c)) in cols
            }
            follow, masks = p._followers(what, specs, ecols, left, bool(vcols))
            if specs:
                nearest = replace(fused, interpolation=Interpolation.NEAREST)
                sized = [
                    self._sized(m, nearest if m.key in masks else fused)
                    if m.key in ecols or m.key in masks
                    else m
                    for m in specs
                ]
                p = replace(p, _image=sized[0], _more_images=tuple(sized[1:]))
            if videos:
                vs = [self._sized_video(m, fused) if m in vcols else m for m in videos]
                p = replace(p, _video=vs[0], _more_videos=tuple(vs[1:]))
            key_of = self._key_of
            for m in specs:
                image = key_of(m.key)
                moved = {key_of(c): r for c, r in follow.items() if owner[key_of(c)] == image}
                drawn = tuple(k for c in masks if owner[k := key_of(c)] == image)
                if moved or drawn:
                    crop = ImageKey.CROP.value if m is specs[0] else meta_of(m.key, ImageKey.CROP)
                    stage = FollowCrops(moved, image, key_of(crop), drawn)
                    p = replace(p, _maps=p._maps + (stage,))
        elif targets is not None:
            from forebay.geometric import _targets_of

            # A later chain's targets follow the decoder's crops too if an earlier chain sized them.
            p = p._following(_targets_of(targets))

        native = [
            m
            for m in ([p._image] if p._image is not None else []) + list(p._more_images)
            if m.key in ecols and not m.mask and m.pixels is not None and not m.pixels.rgb8
        ]
        if native:
            return p._pixel_stages(native, rest, dtype, cols, targets)
        if dtype is None and (arrays := p._tensor_pixels(ecols, rest)) is not None:
            return replace(p, _maps=p._maps + (arrays,))
        if (
            rest
            and dtype is None
            and all(
                isinstance(o, (RandomScale, RandomCrop, HFlip, VFlip, RandomAffine)) for o in rest
            )
        ):
            # Geometric ops only: every target, columns included, keeps its dtype (uint8 stays).
            geo = cast("tuple[_GeometricOp, ...]", rest)
            return replace(
                p,
                _maps=p._maps
                + tuple(Geometric(geo, t, c, salt) for salt, c, t in p._alike(cols, targets, True)),
            )
        # Keep uint8 [0, 255] unless Normalize or an explicit dtype= requests float scaling.
        if rest or dtype is not None:
            # fuse() leaves no sizing transform in the rest.
            aug = cast("tuple[_AugmentOp, ...]", rest)
            out_dtype = (
                DType.UINT8
                if dtype is None and not any(isinstance(o, Normalize) for o in aug)
                else dtype
            )
            moves = targets is not None and bool(Augment(aug, cols, targets)._geo)
            stages = tuple(
                Augment(aug, c, t, out_dtype, salt) for salt, c, t in p._alike(cols, targets, moves)
            )
            p = replace(p, _maps=p._maps + stages)
        return p

    def _sized_conversations(
        self, cols: Sequence[str], ops: tuple[object, ...], dtype: DTypeArg | None
    ) -> Pipeline | None:
        """This pipeline with the images of conversations sized, None when `cols` names none.

        Raises:
            ValueError: The chain is not one `Resize((height, width))` of whole images."""
        from forebay import _decode

        lanes = [d for d in self._decoders if d.decoder.name == _decode.CHAT_IMAGES]
        read = {o.name for d in lanes for o in d.outputs()}
        if read.isdisjoint(cols):
            return None
        whole = {_decode.whole_option(c) for c in cols}
        found = whole & {k for d in lanes for k in d.decoder.options}
        a = ops[0] if len(ops) == 1 else None
        if (
            len(found) != len(whole)
            or dtype is not None
            or not isinstance(a, Resize)
            or not isinstance(a.size, tuple)
            or a.fit is not Fit.SQUASH
            or a.interpolation not in _decode.FILTERS
        ):
            raise ValueError(
                f"transform: {list(cols)}: the whole images of conversations take one "
                "forebay.Resize((height, width)), bilinear, bicubic or Lanczos, and their patches "
                "(select=) none: transform the batch in a .map"
            )
        size = [int(a.size[0]), int(a.size[1]), _decode.FILTERS[a.interpolation]]
        done = []
        for d in self._decoders:
            mine = found & set(d.decoder.options)
            if any(d.decoder.options[k] != _decode.UNSIZED for k in mine):
                raise ValueError(f"transform: {list(cols)}: an image column is sized twice")
            options = {**d.decoder.options, **dict.fromkeys(mine, size)}
            done.append(replace(d, decoder=replace(d.decoder, options=options)) if mine else d)
        written = (*self._written, _as_written("transform", ops))
        return replace(self, _decoders=tuple(done), _written=written)

    def _default_columns(self) -> tuple[str, ...]:
        """The batch keys a transform chain takes by default: the only image, or the clips.

        Raises:
            ValueError: The pipeline reads several images."""
        from forebay.sources import Image as _ImageSrc, Video as _VideoSrc

        videos = [s.key for s in self._sources if isinstance(s, _VideoSrc)]
        if self._video is not None and len(videos) > 1:
            raise ValueError(
                f"transform: the pipeline reads several videos ({', '.join(map(repr, videos))}): "
                "name the ones to transform with columns="
            )
        if self._video is not None:
            return (videos[0],) if videos else (VideoKey.VIDEO.value,)
        images = [s.key for s in self._sources if isinstance(s, _ImageSrc) and s.role is Role.IMAGE]
        if len(images) > 1:
            raise ValueError(
                f"transform: the pipeline reads several images ({', '.join(map(repr, images))}): "
                "name the ones to transform with columns="
            )
        return (images[0],) if images else ("image",)

    def mosaic(self, mosaic: Mosaic) -> Pipeline:
        """Combine four images into one, as YOLO's Mosaic and RandomPerspective do.

        Resize the images with `ResizeShortestEdge` first, so that their long side is `imgsz`:

        ```python
        m = forebay.Mosaic(imgsz=640)
        pipe = (
            forebay.Pipeline(
                plan,
                forebay.Image(),
                forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=300),
                forebay.Tensor("cls", belongs_to="boxes", pad=300),
            )
            .transform(forebay.ResizeShortestEdge(640, max_size=640), forebay.Pad(multiple_of=640))
            .mosaic(m)
        )
        ```

        Each image is combined with three others of its batch, and the boxes move with the pixels.
        The stage finds its columns by role: the image's one `BOXES` follower (a source's, or a key
        a `.map` declares with `targets=`), its first companion as the classes, and its other
        companions, which move with the boxes. `batch[forebay.keys.kept_of(boxes)]` then gives each
        kept box's slot and index before the mosaic. See [`Mosaic`][forebay.Mosaic] for the
        settings.

        Args:
            mosaic: The mosaic settings.

        Returns:
            A pipeline with the stage.

        Raises:
            ValueError: The image has no boxes follower, or several, the boxes have no companion
                (the classes), or the image has a mask, points or another target, which a mosaic
                does not move."""
        mosaic = frozen(mosaic)
        from forebay import _declare

        image = self._default_columns()[0]
        stage = _declare.mosaic(mosaic, self._declarations(), image)
        self._refuse_unmoved(
            "mosaic",
            (image,),
            "leave them out, or combine the images and their targets yourself in a .map",
            moved=(stage.boxes,),
        )
        return replace(
            self,
            _maps=self._maps + (stage,),
            _written=(*self._written, _as_written("mosaic", (mosaic,))),
        )

    def kernel(self, *kernels: Kernel) -> Pipeline:
        """Run your own Triton kernels on each batch.

        A [`Kernel`][forebay.kernel.Kernel] declares which columns a kernel reads and writes.
        forebay compiles it once per GPU, and launches it for each batch without Python code in
        between. Its outputs are added to the batch. Kernels can take the plan's seed and the
        samples' draw keys, for reproducible random numbers.

        [Custom kernels and .map](../guides/kernels.md) has complete examples, and compares this
        with [`map`][forebay.Pipeline.map]. Needs a CUDA output.

        Args:
            *kernels: The kernels, in order.

        Returns:
            A pipeline with the stage."""
        from forebay.kernel import KernelStage

        stage = KernelStage(kernels, self.plan.seed)
        names = ", ".join(getattr(k.fn, "__qualname__", str(k.fn)) for k in kernels)
        return replace(
            self,
            _maps=self._maps + (stage,),
            _written=(*self._written, f"kernel({names})"),
        )

    def heatmaps(self, heatmaps: Heatmaps) -> Pipeline:
        """Draw landmark points as Gaussian heatmaps, the targets of many landmark detectors.

        ```python
        pipe = (
            forebay.Pipeline(
                plan,
                forebay.Image(),
                forebay.Tensor("points", role=forebay.Role.POINTS, belongs_to="image"),
            )
            .transform(forebay.RandomResizedCrop(256))
            .heatmaps(forebay.Heatmaps(sigma=1.5, stride=4))
        )
        ```

        Adds `batch["heatmap"]`, one map per point: float32 `(B, K, H / stride, W / stride)`. Video
        clips have `T` after `B`. The stage draws the one points follower of `Heatmaps(image=)` (a
        source's, or a key a `.map` declares with `targets=`), in the coordinates its role says:
        `Role.POINTS` continuous, `Role.POINTS_INDEX` pixel indices. Add this stage after the
        transforms that move the points. See [`Heatmaps`][forebay.Heatmaps] for the settings.

        Args:
            heatmaps: The heatmap settings.

        Returns:
            A pipeline with the stage.

        Raises:
            ValueError: The image has no points follower, or several."""
        heatmaps = frozen(heatmaps)
        from forebay import _declare

        return replace(
            self,
            _maps=self._maps + (_declare.heatmaps(heatmaps, self._declarations()),),
            _written=(*self._written, _as_written("heatmaps", (heatmaps,))),
        )

    def block_masks(self, masks: BlockMasks) -> Pipeline:
        """Mask blocks of each image's patches, for masked image modelling as in BEiT and DINOv2.

        ```python
        pipe = (
            forebay.Pipeline(plan, forebay.Image())
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize())
            .block_masks(forebay.BlockMasks((14, 14), ratio=(0.1, 0.5), p=0.5))
        )
        batch["image_mask"]  # bool (B, 196), True for a masked patch
        ```

        For each image it adds `batch[forebay.keys.mask_of(name)]`, bool `(B, rows * columns)` on
        the output device, and `batch[forebay.keys.count_of(mask)]`, the number of masked patches
        per sample, in host memory. The masks follow the image's random group, so images with
        different [`random_group`][forebay.Image] labels get independent masks. See
        [`BlockMasks`][forebay.BlockMasks] for the settings.

        Args:
            masks: The mask settings.

        Returns:
            A pipeline with the stage.

        Raises:
            ValueError: A column is not an image of the pipeline, or a key that it would write is
                taken."""
        from forebay.masks import BlockMaskStage
        from forebay.sources import Image as _ImageSrc, draw_salt, random_groups

        images = [s.key for s in self._sources if isinstance(s, _ImageSrc)]
        groups = random_groups(self._sources)
        cols = self._default_columns() if masks.columns is None else masks.columns
        if other := [c for c in cols if c not in images]:
            raise ValueError(
                f"block_masks: {other[0]!r} is not an image of the pipeline (images: {images})"
            )
        stage = BlockMaskStage(masks, [(c, draw_salt(groups.get(c))) for c in cols])
        taken = {s.key for s in self._sources if hasattr(s, "key")} | {
            k for m in self._maps for k in getattr(m, "writes", tuple)()
        }
        if both := [k for k in stage.writes() if k in taken]:
            raise ValueError(
                f"block_masks: the batch has a key {both[0]!r} already: name that source or image "
                "otherwise (name=)"
            )
        return replace(
            self,
            _maps=self._maps + (stage,),
            _written=(*self._written, _as_written("block_masks", (masks,))),
        )

    def mixup(self, mixup: Mixup) -> Pipeline:
        """Blend pairs of images and their labels with Mixup or CutMix, as timm does.

        ```python
        pipe = (
            forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
            .transform(forebay.RandomResizedCrop(224), forebay.Normalize())
            .mixup(forebay.Mixup(num_classes=1000, mixup_alpha=0.8, cutmix_alpha=1.0))
        )
        for step, batch in pipe.epoch(0):
            loss = soft_cross_entropy(model(batch["image"]), batch["target"])
        ```

        Adds `batch["target"]`, the soft labels `(B, num_classes)`. Add this stage after
        `transform`. `uint8` images become `float32` in `[0, 1]`. See [`Mixup`][forebay.Mixup] for
        the settings.

        Args:
            mixup: The Mixup settings.

        Returns:
            A pipeline with the stage.

        Raises:
            ValueError: The image has boxes, a mask or another target, which this does not mix. The
                loop raises it too when a label is not from 0 to `num_classes - 1`."""
        mixup = frozen(mixup)
        from forebay.mixup import MixupStage

        self._refuse_unmoved(
            "mixup",
            (mixup.column,),
            "leave them out, or mix the images and their targets yourself in a .map",
        )
        return replace(
            self,
            _maps=self._maps + (MixupStage(mixup),),
            _written=(*self._written, _as_written("mixup", (mixup,))),
        )

    def _check_mixup_labels(self) -> None:
        """Check the labels each Mixup turns into targets, where they are a dataset's own.

        Labels that a `.map` may have made or changed are not known here.

        Raises:
            ValueError: A label the plan delivers is not a class of `num_classes`."""
        from forebay.mixup import MixupStage

        for at, m in enumerate(self._maps):
            if not isinstance(m, MixupStage) or not all(map(_built_in, self._maps[:at])):
                continue
            name = self._engine_key(m.mx.label)
            if name not in self._fields:
                continue
            labels = _resolve_fields(self).get(name)
            if labels is None or labels.ndim != 1 or labels.dtype.kind not in "biu":
                continue
            weights = self._spec()[0]
            if weights is not None and len(weights) == len(labels):
                labels = labels[np.asarray(weights) > 0]
            if not len(labels):
                continue
            lo, hi, n = int(labels.min()), int(labels.max()), m.mx.num_classes
            if lo < 0 or hi >= n:
                bad = hi if hi >= n else lo
                raise ValueError(
                    f"Mixup(num_classes={n}): the labels in {m.mx.label!r} run from {lo} to "
                    f"{hi}, and {bad} is not a class from 0 to {n - 1}"
                    + ("" if lo >= 0 else ": leave out rows without a label with Plan(where=)")
                )

    def _refuse_unmoved(
        self, what: str, columns: Sequence[str], instead: str, moved: Sequence[str] = ()
    ) -> None:
        """Raise for targets of `columns` that `what` would leave behind as it moves the images.

        Raises:
            ValueError: There is one, other than those in `moved`."""
        from forebay import _declare

        left = [
            f"{c!r} ({s.role.name})"
            for c, s in _declare.by_column(self._declarations()).items()
            if s.role in _declare.FOLLOWING and s.belongs_to in columns and c not in moved
        ]
        if left:
            raise ValueError(
                f"{what} would change {', '.join(map(repr, columns))} and leave {', '.join(left)} "
                f"as they were, so they would no longer fit the image: {instead}"
            )

    def _text_outputs(self) -> list[str]:
        """The token keys of this pipeline's tokenizing `Text` sources (keys in `Tuning.text`)."""
        from forebay.text import Text

        return [f.out for f in self._maps if isinstance(f, Text) and f.tokenizer is not None]

    def _maps_tuned(self) -> tuple[Any, ...]:
        """The map stages as they run: `Text` stages with `Tuning.text[out].workers` (copies, once).

        Raises:
            ValueError: `Tuning.text` names a stage this pipeline does not have."""
        import copy

        from forebay.text import Text

        t = self._tuning
        cached = self._state.get("_maps_tuned")
        if cached is not None and cached[0] is t and cached[1] is self._maps:
            return cached[2]  # type: ignore[no-any-return]
        if t is not None and t.text:
            unknown = sorted(set(t.text) - set(self._text_outputs()))
            if unknown:
                raise ValueError(
                    f"forebay.Tuning(text=): no forebay.Text source tokenizes into {unknown}; this "
                    f"pipeline's tokens are {self._text_outputs()} (forebay.keys.tokens_of(name))"
                )
        out: list[Any] = []
        for f in self._maps:
            if isinstance(f, Text):
                w = t.text[f.out].workers if t is not None and f.out in t.text else None
                if (w or 0) != f.workers:
                    f = copy.copy(f)
                    f.workers, f._pool = int(w or 0), None
            out.append(f)
        maps = tuple(out)
        self._state["_maps_tuned"] = (t, self._maps, maps)
        return maps

    def map(
        self,
        fn: Callable[[Batch], Batch],
        overlap: bool = True,
        targets: Mapping[str, Target] | None = None,
    ) -> Pipeline:
        """Call your own function on each batch.

        The function receives the batch dict, and returns it with entries added or changed.

        ```python
        def add_mean(batch):
            batch["mean"] = batch["image"].float().mean(dim=(1, 2, 3))
            return batch

        pipe = forebay.Pipeline(plan, forebay.Image()).map(add_mean).to_torch("cuda:0")
        ```

        Several calls run in order. The function must not remove or replace entries that forebay
        writes, such as `row`; write results under new keys.

        On a PyTorch CUDA pipeline, the function runs ahead of time on a separate CUDA stream, so
        its GPU work overlaps the training step. To benefit, it should only queue GPU work. Calls
        that wait for the GPU, such as `.item()` and `.cpu()`, hold up the loop.

        A key the function adds that follows an image's geometry (boxes, points, a mask) declares
        what it is in `targets`, as a source would with `role=` and `belongs_to=`: later transforms
        move it with its image, and `mosaic` and `heatmaps` find it by its role.

        Args:
            fn: The function, from batch to batch.
            overlap: `False` runs the function on your own stream, when the batch is delivered.
            targets: What the keys the function adds are:
                `{key: forebay.Target(role, belongs_to=)}`.

        Returns:
            A pipeline with the stage.

        Raises:
            TypeError: `fn` is not callable, or a target is not a `forebay.Target`.
            ValueError: A target belongs to a key that is not declared an image (or, for a
                companion, a follower), or a key is declared twice."""
        from forebay import _declare

        if not callable(fn):
            raise TypeError(f"map({fn!r}): takes a function of the batch, not {type(fn).__name__}")
        declared = list(self._declared)
        for k, t in (targets or {}).items():
            check_option(t, (Target,), f"map(targets={{{k!r}: ...}})")
            declared.append(_declare.Source(k, t.role, t.belongs_to))
        name = getattr(fn, "__qualname__", type(fn).__qualname__)
        p = replace(
            self,
            _maps=self._maps + (fn,),
            _map_overlap=overlap,
            _declared=tuple(declared),
            _written=(*self._written, f"map({name})"),
        )
        # Checked together: each belongs to a declared image or follower.
        _declare.by_column(p._declarations())
        return p

    def _lanes_max_batches_out(self) -> int:
        """Return the output buffers per column the engines are given.

        `max_batches_out`, and with prefetch what is held ahead: both queues, the map thread's batch
        and its one-ahead launch, and the consumer's."""
        native = self._native_ahead()
        # The delivery thread's: one per batch ahead, one in the stage and one its kernels read.
        out = self._max_batches_out + (native + 2 if native else 0)
        whole = native and self._native_prefix() == len(self._maps)
        prefetch = 0 if whole else self._prefetch_depth()
        return out + (2 * prefetch + 2 if prefetch > 0 else 0)

    def _prefetch_depth(self) -> int:
        """Batches produced (and mapped) ahead on helper threads.

        to_torch(prefetch=) when set, else 2 without map stages, with only forebay's own stages, or
        when a map stage does GIL-free host work (e.g. .text with forebay.text.Tokenizer: ~8 ms per
        batch of 256 in Rust, then off the consumer's path; CLIP primed: inline 11.7k/s, 1 ahead
        12.5k, 2 ahead 12.9k = open_clip's tokenizer in 4 processes, 3 ahead 12.6k), else 0 (Python
        stages hold the GIL: a helper thread gained 0-3%)."""
        if self._prefetch is not None:
            return int(self._prefetch)
        if not self._maps:
            # No map stages: still 2 ahead, so uploads leave the loop's thread (A100 ResNet-18:
            # +17%).
            return 2
        if any(getattr(f, "host_work", False) for f in self._maps):
            return 2
        # Only forebay's stages (GIL-free): 2 ahead, 12.0k -> 15.0k/s (RTX 2060 SUPER).
        # A user .map runs inline: it holds the GIL.
        if all(map(_built_in, self._maps)):
            return 2
        return 0

    def _pipelined(self, make_src: Callable[[Pipeline], _Gen]) -> _Gen:
        """make_src(pipeline)'s batches after the map stages (if any), ahead when _prefetch > 0.

        Two helper threads: one gathers the engines' batches (issuing their uploads and kernels),
        one runs the maps, so the consumer's step overlaps both and each batch costs the slowest
        stage rather than their sum (RAFT primed: the engine gathers, Augment and uploads ran one
        after the other on the training thread). Each thread works on its own copy of the pipeline's
        state; every batch carries its step, restored when the consumer takes it, so
        state_dict() stays exact. The consumer's stream waits for the map thread's work."""
        prefetch = self._prefetch_depth()
        post = self._epoch_post()
        # Failed samples per step, counted before a map or collate can reshape the batch.
        self._state["_fails"] = collections.deque()
        if prefetch <= 0:
            src = self._per_step(make_src(self), post)
            try:
                yield from self._mapped(src)
            finally:
                # A raised map's traceback keeps the suspended source alive: close it.
                src.close()
            return
        import copy
        import queue
        import threading

        lib = self._lib
        cuda = False
        # Stream events: only libraries with CUDA streams.
        if lib.overlap:
            import torch

            cuda = torch.cuda.is_available() and self._device is not None

        def clone() -> Pipeline:
            p = copy.copy(self)
            # Shares "stats" for the map timings.
            object.__setattr__(p, "_state", dict(self._state))
            return p

        pg, pm = clone(), clone()
        # Lane buffers must cover every batch held ahead, or gather and consumer deadlock.
        object.__setattr__(pg, "_max_batches_out", self._lanes_max_batches_out())
        keys = (_NEXT_STEP, "_mapped_n")
        # Shutdown order: map thread (reads lane buffers), device sync, then gather thread.
        stop_m, stop_g, end = threading.Event(), threading.Event(), object()
        q1: queue.Queue[_Handoff] = queue.Queue(prefetch)
        q2: queue.Queue[_Handoff] = queue.Queue(prefetch)

        def put(q: queue.Queue[_Handoff], x: _Handoff, stop: threading.Event) -> bool:
            while not stop.is_set():
                try:
                    q.put(x, timeout=0.1)
                    return True
                except queue.Full:
                    pass
            return False

        import contextlib

        def side_stream() -> contextlib.AbstractContextManager[object]:
            """A private CUDA stream as this helper thread's current stream.

            Torch's current stream is per thread: the engines' DLPack hand-offs make the CURRENT
            stream wait for a batch's ready event, and on the shared default stream - the training
            loop's - that wait for a batch produced ahead stalled the step in flight until the
            batch's upload finished (A100 ResNet-18: +17% per step)."""
            if not cuda or self._device is None:
                return contextlib.nullcontext()
            torch.cuda.set_device(self._device)
            return torch.cuda.stream(_cuda_stream(self._device))

        def gather() -> None:
            with side_stream():
                src = make_src(pg)
                try:
                    for item in src:
                        evg = None
                        if cuda:
                            evg = _cuda_event()
                            # Recorded after the hand-off waits and label copies on the side stream.
                            evg.record()
                        if not put(
                            q1,
                            (item, {k: pg._state[k] for k in keys if k in pg._state}, evg),
                            stop_g,
                        ):
                            return
                    put(q1, (end, None, None), stop_g)
                except BaseException as e:  # noqa: BLE001
                    # Re-raised on the consumer's thread.
                    put(q1, (e, "error", None), stop_g)
                finally:
                    src.close()

        def gathered() -> _Gen:
            while True:
                try:
                    x, snap, evg = q1.get(timeout=0.1)
                except queue.Empty:
                    if stop_m.is_set():
                        return
                    continue
                if x is end:
                    return
                if snap == "error":
                    assert isinstance(x, BaseException)
                    try:
                        raise x
                    finally:
                        # (the error's traceback holds this frame: no cycle)
                        x = None
                if evg is not None:
                    torch.cuda.current_stream(self._device).wait_event(evg)
                assert isinstance(snap, dict)
                pm._state.update(snap)
                # A step: the end marker returned above.
                assert isinstance(x, tuple)
                yield x

        def mapper() -> None:
            with side_stream():
                g = pm._mapped(pm._per_step(gathered(), post))
                try:
                    for item in g:
                        ev = None
                        if cuda:
                            ev = _cuda_event()
                            # On the side stream: the maps' work is queued before it.
                            ev.record()
                        if not put(
                            q2,
                            (item, {k: pm._state[k] for k in keys if k in pm._state}, ev),
                            stop_m,
                        ):
                            return
                    put(q2, (end, None, None), stop_m)
                except BaseException as e:  # noqa: BLE001
                    put(q2, (e, "error", None), stop_m)
                finally:
                    g.close()

        tensors = _batch_tensors

        threads = [
            threading.Thread(target=gather, name="forebay-gather", daemon=True),
            threading.Thread(target=mapper, name="forebay-map", daemon=True),
        ]
        for t in threads:
            t.start()
        try:
            while True:
                try:
                    x, snap, ev = q2.get(timeout=0.5)
                except queue.Empty:
                    if not threads[1].is_alive():
                        raise RuntimeError(
                            "forebay: the map thread stopped without a batch or an error"
                        )
                    continue
                if x is end:
                    return
                if snap == "error":
                    assert isinstance(x, BaseException)
                    try:
                        raise x
                    finally:
                        # (the error's traceback holds this frame: no cycle)
                        x = None
                assert isinstance(snap, dict)
                self._state.update(snap)
                if ev is not None:
                    import torch

                    cs = torch.cuda.current_stream(self._device)
                    cs.wait_event(ev)
                    if cs != torch.cuda.default_stream(self._device):
                        for t in tensors(x, lib.is_array):
                            if t.is_cuda:
                                # Made on the map thread's stream.
                                t.record_stream(cs)
                # A step: the end marker returned above.
                assert isinstance(x, tuple)
                yield x
        finally:
            stop_m.set()
            threads[1].join(timeout=30)
            # Queued batches hold lane buffers: drop them and let the maps' GPU work finish first.
            while not q2.empty():
                q2.get_nowait()
            lib.synchronize()
            stop_g.set()
            threads[0].join(timeout=30)

    def _per_step(self, gen: _Gen, post: Callable[[_Step], _Step] | None) -> _Gen:
        """Give every engine batch the plan's per-step work, before the maps.

        That is `_epoch_post` (a partial epoch's padding trimmed, epochs, draw keys) and its failed
        samples counted into `_state["_fails"]`, so a map or a custom collate that returns another
        structure can neither see the padding nor hide a failure."""
        fails: collections.deque[int] = self._state["_fails"]
        # The python stage and window lane count their own: its output may not be a dict.
        route = self._route()
        own = len(route.branches) == 1 and route.engine is _routing.Engine.ROWS
        # Gather list fields of Python-assembled batches natively, overlapping the next batch.
        lists = _list_gather(self) if self._fields else None
        probe = length_of(next(iter(_list_fields(self)))) if lists is not None else ""
        lib = self._lib
        names = self._names
        renamed: dict[str, str] = {}
        for item in gen:
            t0 = _trace.start()
            b = item[1]
            if isinstance(b, dict) and _LOST in b:
                yield item
                continue
            lost = (
                self._on_failure is OnFailure.REPLACE
                and isinstance(b, dict)
                and bool(b.get(_ZEROED))
            )
            if post is not None:
                item = post(item)
            b = item[1]
            if not own and isinstance(b, dict):
                fails.append(_count(b.get("failures")))
            if lost:
                # (`_timed_loop` puts a batch in its place, which has been through the maps)
                like = {_renamed(names, k) for k in b}, _bucket_of(b)
                yield item[0], {_LOST: _count(b.get("failures")), _LIKE: like}
                continue
            if lists is not None and isinstance(b, dict) and Meta.ROW in b and probe not in b:
                got = _gathered(lists, np.asarray(b[Meta.ROW], np.int64))
                b.update({k: lib.device(v) for k, v in got.items()})
            # Rename before any stage.
            if names and isinstance(b, dict):
                for k in b.keys() - renamed.keys():
                    renamed[k] = _renamed(names, k)
                item = (item[0], {renamed[k]: v for k, v in b.items()})
            _trace.end("python.per_step", t0)
            yield item

    def _mapped(self, gen: _Gen) -> _Gen:
        """Apply self._maps to the batches of gen (see .map)."""
        from forebay import _sets

        many = isinstance(self.plan.units, RandomRows)
        if not self._maps and not many:
            yield from gen
            return
        lib = self._lib
        maps = self._maps_tuned()
        from forebay.augment import Augment as _Augment

        if many:
            # (forebay's own stages run on rows, the user's functions on samples)
            at = next((i for i, f in enumerate(maps) if not _forebay_stage(f)), len(maps))
            maps = (*maps[:at], _sets.grouped, *maps[at:])

        def count(b: object) -> int:
            if not isinstance(b, dict):
                return 0
            rows = len(b["row"] if "row" in b else b.get("position", []))
            return rows // int(b.get(_sets.COUNT, 1))

        import time as _time

        owned = self._reserved()
        # User stages are checked on their first batch.
        unchecked = {id(f) for f in maps if not _forebay_stage(f)}

        def run(f: Callable[[Batch], Batch], b: Batch) -> Batch:
            # Host time per stage (launches are async), for explain() and traces.
            # The clock of the python.wait / python.step spans.
            if _LOST in b:
                return b
            t0 = _time.monotonic_ns()
            if f is _sets.grouped:
                return _sets.grouped(b)
            # The lane's real items and the rows per sample: not columns of the batch.
            valid, rows = b.pop("_valid", None), b.pop(_sets.COUNT, None)
            before = {k: v for k, v in b.items() if k in owned} if id(f) in unchecked else None
            with _range(f"map.{type(f).__name__}"):
                out = f._run(b, rows or 1) if isinstance(f, _Augment) else f(b)
            if before is not None:
                unchecked.discard(id(f))
                _check_stage_keys(f, before, out, owned)
            if valid is not None and isinstance(out, dict):
                out["_valid"] = valid
            if rows is not None and isinstance(out, dict):
                out[_sets.COUNT] = rows
            t1 = _time.monotonic_ns()
            st = self._state.get("stats")
            # The first batches compile kernels.
            if st is not None and st["steps"] >= 2:
                m = st.setdefault("map_ns", {})
                ns, calls = m.get(type(f).__name__, (0, 0))
                m[type(f).__name__] = (ns + (t1 - t0), calls + 1)
            if _trace.RECORDING[0]:
                _forebay.trace_record(f"map.{type(f).__name__}", t0, t1)
            return out

        # CPU: inline, on this pipeline's stage pool.
        if self._device is None:
            from forebay.host import using_stage_pool

            pool = self._stage_pool()
            for step, b in gen:
                self._state["_mapped_n"] = count(b)
                with using_stage_pool(pool):
                    for f in maps:
                        b = run(f, b)
                yield step, b
            return
        if not (self._map_overlap and lib.overlap):
            for step, b in gen:
                self._state["_mapped_n"] = count(b)
                for f in maps:
                    b = run(f, b)
                yield step, b
            return
        import torch

        dev = torch.device("cuda", self._device)
        side = _cuda_stream(dev)

        def launch(item: _Step) -> tuple[int, Batch, Batch, dict[str, Any], torch.cuda.Event]:
            step, b = item
            snap: dict[str, Any] = {k: self._state[k] for k in (_NEXT_STEP,) if k in self._state}
            # The batch is ready on the current stream.
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                out = b
                for f in maps:
                    out = run(f, out)
            ev = _cuda_event()
            ev.record(side)
            return step, b, out, snap, ev

        tensors = _batch_tensors
        # Held inputs: released only after the consumer stream waited for their transforms.
        launched: list[tuple[int, Batch, Batch, dict[str, Any], torch.cuda.Event]] = []
        try:
            launched.append(launch(next(gen)))
            for nxt in gen:
                # Batch k+1's transforms queue before batch k is handed out.
                launched.append(launch(nxt))
                step, inp, out, snap, ev = launched.pop(0)
                cs = torch.cuda.current_stream(dev)
                cs.wait_event(ev)
                for t in tensors(out, lib.is_array):
                    if t.is_cuda:
                        # Made on the side stream, used on the consumer's.
                        t.record_stream(cs)
                after: dict[str, Any] = {
                    k: self._state[k] for k in (_NEXT_STEP,) if k in self._state
                }
                self._state.update(snap)
                self._state["_mapped_n"] = count(inp)
                # Released after the consumer stream's wait, which covers the side-stream reads.
                del inp
                yield step, out
                self._state.update(after)
            step, inp, out, snap, ev = launched.pop(0)
            cs = torch.cuda.current_stream(dev)
            cs.wait_event(ev)
            self._state.update(snap)
            self._state["_mapped_n"] = count(inp)
            del inp
            yield step, out
        finally:
            cs = torch.cuda.current_stream(dev)
            for item in launched:
                cs.wait_event(item[4])
            launched.clear()

    def _plan_fingerprint(self) -> tuple[str, dict[str, str]]:
        """The plan's fingerprint (forebay._resume) with this pipeline's sample settings.

        Computed once per plan."""
        cache = self._state.setdefault("_plan_fingerprints", {})
        key = id(self.plan)
        if key not in cache:
            from forebay import _resume

            tk, au, vd, im = self._tokens, self._audio, self._video, self._image
            own: dict[str, Any] = {}
            # Token settings choose each sample's tokens: window, boundaries, packing, FIM, mask.
            if tk is not None:
                own["tokens"] = {
                    "column": tk.column,
                    "seq_len": tk.seq_len,
                    "documents": tk.documents,
                    "fim": tk.fim,
                    "loss_mask": tk.loss_mask,
                    "packing": tk.packing,
                    "document_order": tk.document_order,
                }
            # A lane's buckets, an audio budget and its clip limit pick which samples share a batch.
            if im is not None and (im.buckets is not None or im.bucket_of is not None):
                bucket_of = (
                    im.bucket_of
                    if isinstance(im.bucket_of, (str, np.ndarray)) or im.bucket_of is None
                    else np.asarray(im.bucket_of, np.int64)
                )
                own["image_buckets"] = {"buckets": im.buckets, "bucket_of": bucket_of}
            if au is not None and (au.buckets is not None or au.budget is not None):
                own["audio_buckets"] = au.buckets
                own["audio_budget"] = au.budget
                own["audio_max_seconds"] = au.max_seconds
            if vd is not None and (vd.buckets is not None or vd.sample_buckets is not None):
                own["video_buckets"] = {"buckets": vd.buckets, "sample_buckets": vd.sample_buckets}
            # A .python stage that replaces failing samples delivers others than one that raises.
            if self._python is not None:
                own["failures"] = self._python.on_error
            elif self._decoders:
                # A decode engine replaces each failed example.
                own["failures"] = OnError.REPLACE
            # Keep the plan alive so ids stay unique.
            cache[key] = (
                self.plan,
                _resume.fingerprint(self.plan, own or None),
            )
        fp: tuple[str, dict[str, str]] = cache[key][1]
        return fp

    def _pin_fingerprint(self) -> None:
        """Fingerprint the plan as this iteration opens its dataset, for the checkpoints it saves.

        A manifest is versioned and can be re-published while an iterator reads the version it
        opened: the fingerprint taken at the first `state_dict()` would then name the new version's
        rows. Taken here, a checkpoint names what the iterator reads, and resuming on another
        version reports the difference. (Other sources hash their keys, which is costly: they keep
        the fingerprint taken once.)"""
        src = self.plan.dataset
        if not (isinstance(src, Dataset) and src.kind is SourceKind.MANIFEST):
            return
        from forebay import _resume

        self._state.setdefault("_plan_fingerprints", {}).pop(id(self.plan), None)
        try:
            self._plan_fingerprint()
        except TypeError:
            # Python-function Orders carry no fingerprint.
            pass
        self._state["_data"] = _resume.data_identity(self.plan)

    def _propose(self, step: int) -> None:
        """Record where the stream continues after the batch being made: the next step.

        A source calls it as it hands a batch on. Nothing is committed: `_commit` copies the
        proposal into the progress `state_dict()` reports only once the batch is about to reach the
        caller, after its maps, conversion and checks, so a batch that fails on the way is never
        counted as delivered."""
        self._state[_NEXT_STEP] = step

    def _commit(self) -> None:
        """Make the batch about to be yielded the delivered one.

        Its proposed step becomes progress."""
        st = self._state
        if _NEXT_STEP in st:
            st["step"] = st[_NEXT_STEP]

    def state_dict(self) -> ResumeState:
        """Return what is needed to resume after the last delivered batch.

        Save it with the model:

        ```python
        torch.save({"model": model.state_dict(), "data": pipe.state_dict()}, path)
        ```

        It holds the next step and a fingerprint of the plan.
        [`load_state_dict`][forebay.Pipeline.load_state_dict] explains when a state can be loaded.

        Returns:
            The state, as a [`ResumeState`][forebay.types.ResumeState]. It has no fingerprint when
            the plan's order is a Python function."""
        from forebay import _resume

        d: ResumeState = {"step": self._state.get("step", self._start_step)}
        d["ranks"], d["rank"] = int(self.plan.world_size), int(self.plan.rank)
        if not (self.plan.order is not None and callable(self.plan.order.source)):
            d["format"] = _resume.FORMAT
            d["plan"], d["plan_fields"] = self._plan_fingerprint()
        d["stages"] = list(self._written)
        data = self._state["_data"] if "_data" in self._state else self._data_identity()
        if data is not None:
            d["data"] = data
        return d

    def _data_identity(self) -> str | None:
        from forebay import _resume

        return _resume.data_identity(self.plan)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Resume from a saved state, at the batch after the last one delivered.

        ```python
        checkpoint = torch.load(path)
        pipe.load_state_dict(checkpoint["data"])
        for epoch in range(start_epoch, epochs):
            for step, batch in pipe.epoch(epoch):  # the first epoch continues mid-way
                train(batch)
        ```

        The state can be loaded on a different number of GPUs, except for an audio
        [`Budget`][forebay.Budget], whose batches depend on that number. It can be loaded with any
        [`Tuning`][forebay.Tuning], and after the dataset was copied or moved. The plan, the
        dataset's rows and the settings that decide which samples share a batch must be the same.
        See [Exact resume](../concepts/model.md#exact-resume).

        Other transforms, or a state without its plan's fingerprint, load with a warning: the
        samples still come in order, but the batches may not be the ones the first run would have
        had.

        Args:
            state: A state from [`state_dict`][forebay.Pipeline.state_dict].

        Raises:
            ValueError: The state belongs to another plan or dataset (the message lists the
                differences), comes from an incompatible forebay version, was saved on another world
                size under a `Budget`, or is not a pipeline's state."""
        if "step" not in state:
            hint = " (a forebay.Epochs state: load it with Epochs)" if "pipe" in state else ""
            raise ValueError(
                f"load_state_dict: not a state from Pipeline.state_dict{hint}: it has no 'step' "
                f"(its keys: {sorted(state)})"
            )
        if "plan" in state and not (
            self.plan.order is not None and callable(self.plan.order.source)
        ):
            from forebay import _resume

            if state.get("format") != _resume.FORMAT:
                raise ValueError(
                    "forebay: this state's plan fingerprint is of format "
                    f"{state.get('format', 1)}, and this forebay checks format {_resume.FORMAT}, "
                    "so it cannot tell whether the plan is the same; pass the state without its "
                    "'plan' key to resume at the step regardless"
                )
            fp, fields = self._plan_fingerprint()
            old = state.get("plan_fields") or {}
            changed = [k for k in sorted({*fields, *old}) if old.get(k) != fields.get(k)]
            # (a schedule's phases after the saved step may be added or changed)
            if changed == ["schedule"] and _resume.schedule_matches(
                old.get("schedule"), fields.get("schedule"), int(state["step"])
            ):
                changed = []
            if state["plan"] != fp and changed:
                parts = list(dict.fromkeys(_resume.part_of(k).value for k in changed))
                diff = [f"{k}: {old.get(k, '-')} -> {fields.get(k, '-')}" for k in changed]
                raise ValueError(
                    "forebay: this state was saved from a different plan ("
                    + ", ".join(parts or ["its fields"])
                    + " changed), so resuming here would train on another sequence of samples; "
                    "build the same plan ("
                    + "; ".join(diff or ["fields"])
                    + "), or pass the state "
                    "without its 'plan' key to resume at the step regardless"
                )
        if "data" in state:
            now = self._data_identity()
            if now is not None and now != state["data"]:
                raise ValueError(
                    "forebay: the dataset was indexed again since this state was saved, and its "
                    "rows' data changed (the manifest's rows and locations differ), so resuming "
                    "here would train on other samples; resume against the version it was saved "
                    "from, or pass the state without its 'data' key to resume at the step "
                    "regardless"
                )
        if "plan" not in state and not (
            self.plan.order is not None and callable(self.plan.order.source)
        ):
            warnings.warn(
                f"load_state_dict: the state has no 'plan', so this resumes at step "
                f"{state['step']} without checking that the plan is the same",
                stacklevel=2,
            )
        before, now_ = state.get("stages"), list(self._written)
        if before is not None and list(before) != now_:
            was = "; ".join(s for s in before if s not in now_) or "the same, in another order"
            new = "; ".join(s for s in now_ if s not in before) or "the same, in another order"
            warnings.warn(
                "load_state_dict: the state was saved with other transforms, so the samples "
                f"resume in order but are prepared differently (saved: {was}; now: {new})",
                stacklevel=2,
            )
        self._check_resume_layout(
            int(state["step"]), None if state.get("ranks") is None else int(state["ranks"])
        )
        object.__setattr__(self, "_start_step", int(state["step"]))
        self._state.pop(_NEXT_STEP, None)
        self._state["step"] = int(state["step"])
        # An epoch(e) loop continues from it.
        object.__setattr__(self, "_resume_step", int(state["step"]))
        log._emit(log.Level.INFO, "pipeline", f"resuming at step {int(state['step'])}")
        object.__setattr__(
            self, "_resume_ranks", None if state.get("ranks") is None else int(state["ranks"])
        )

    def _check_resume_layout(self, step: int, ranks: int | None) -> None:
        """Refuse a loaded state that this pipeline's plan cannot resume under its rank layout.

        A budgeted audio plan groups clips into batches of at most `local_batch_size` clips and
        gives each step `world_size` consecutive batches, so its batches past a step depend on the
        world size the run had before it: a state saved on one world size names no step of the
        schedule on another.

        Raises:
            ValueError: The state was saved past step 0 of a budgeted audio plan, or of one with
                `RandomRows(max_rows=)`, under another world size."""
        au, u = self._audio, self.plan.units
        if ranks is None or ranks == self.plan.world_size or step == 0:
            return
        if isinstance(u, RandomRows) and u.max_rows is not None:
            raise ValueError(
                f"forebay: this state was saved at step {step} on {ranks} ranks, and this pipeline "
                f"runs on {self.plan.world_size}; RandomRows(max_rows=) limits each rank's rows, "
                "so the samples of every step depend on the world size, and no step of this layout "
                f"continues the saved one. Resume on {ranks} ranks, or pass the state without its "
                "'ranks' key to replay this layout's schedule to the saved step regardless"
            )
        if au is None or au.budget is None:
            return
        raise ValueError(
            f"forebay: this state was saved at step {step} on {ranks} ranks, and this pipeline "
            f"runs on {self.plan.world_size}; a Budget plan's batches depend on the world size "
            "(each "
            "rank's batch holds at most global_batch_size // world_size clips, and a step takes "
            "world_size consecutive batches), so no step of this layout continues the saved one. "
            f"Resume on {ranks} ranks, or pass the state without its 'ranks' key to replay this "
            "layout's schedule to the saved step regardless"
        )

    def positions_of(self, row: int, epochs: Iterable[int] = (0,)) -> list[int]:
        """Find where a dataset row is delivered.

        Together with [`item_at`][forebay.Pipeline.item_at], this shows how training will see a
        sample, before it gets there:

        ```python
        position = pipe.positions_of(row=5, epochs=[89])[0]
        sample = pipe.item_at(position)  # cropped and augmented as in epoch 89
        ```

        A position is a sample's index in the plan's whole stream, over all epochs and ranks. It is
        the value in `batch["position"]`. In most plans its step is
        `position // plan.global_batch_size`. Nothing is read, and most plans find the answer
        without stepping through earlier epochs.

        Args:
            row: The dataset row. For video it names the video, and for patches the volume.
            epochs: The epochs to search, such as `[89]` or `range(3)`.

        Returns:
            The positions, in order. Empty if the plan never uses the row.

        Raises:
            TypeError: `epochs` is a single number."""
        import numpy as np

        if isinstance(epochs, int):
            raise TypeError(
                f"positions_of(epochs={epochs}): pass the epochs, such as [{epochs}] or "
                f"range({epochs})"
            )
        es = [int(e) for e in epochs]
        if self._media is not None:
            return self._media_positions(row, es)
        pl = self._planner()
        direct = None if isinstance(pl, _forebay.TokenPlanner) else pl.row_positions(row, es)
        if direct is not None:
            return [int(p) for _, p in direct]
        out: list[int] = []
        for e in es:
            a, b = self._epoch_bounds(e)
            for s0 in range(a, b, 2048):
                sm = self._view(steps=min(2048, b - s0), start=s0).samples
                out += [int(p) for p in np.asarray(sm["position"])[np.asarray(sm["row"]) == row]]
        return out

    def _media_positions(self, row: int, epochs: Sequence[int]) -> list[int]:
        """Positions of `row`'s real samples in a media plan's training `epochs`, every rank's."""
        mp = self._media
        assert mp is not None
        out: list[int] = []
        for e in epochs:
            a, b = mp.epoch_bounds(e)
            for s0 in range(a, b, 2048):
                v = mp.view(min(2048, b - s0), s0)
                out += [int(x) for x in v["position"][(v["row"] == row) & v["real"]]]
        return sorted(out)

    def batch_at(self, step: int) -> Batch:
        """Return one batch exactly as training will receive it.

        Use it to look at the batch behind a loss spike, from the step in your log:

        ```python
        batch = pipe.batch_at(41_200)
        ```

        Call it on the pipeline you train with, since CPU and GPU decoders can differ slightly. On
        several ranks, it returns this rank's part. The pipeline's own position does not change. For
        many steps, iterate [`steps`][forebay.Pipeline.steps] instead, since each call starts the
        pipeline anew.

        Args:
            step: The step.

        Returns:
            The batch, on the same device as in training.

        Raises:
            ValueError: `step` is negative."""
        from_zero(step, "batch_at(step)")
        it = self._iter_from(step)
        try:
            got, batch = next(it)
        finally:
            it.close()
        if got != step:
            raise RuntimeError(f"batch_at({step}): the pipeline delivered step {got}")
        return cast(Batch, batch)

    def _iter_from(self, step: int, progress: bool = False) -> _Gen:
        """Iterate a copy of this pipeline from `step`.

        The pipeline's own resume point is unchanged. With `progress`, the copy reports its progress
        to this pipeline (`state_dict`, `stats`): the step stream; without, it is an inspection that
        leaves it as it was."""
        sub = replace(
            self,
            _start_step=step,
            _resume_step=None,
            _window_plan=self._shared_window_plan(),
            _token_plan=self._shared_token_plan() if self._tokens is not None else None,
        )
        if progress:
            object.__setattr__(sub, "_state", self._state)
        return sub._run()

    def _step_of(self, position: int) -> int:
        """The step whose batch holds `position` on this rank, from the plan.

        A plan the planner inverts directly places position p in step p // batch. Duration buckets,
        budgets and window plans make their batches their own way, and reorder or regroup positions:
        the plan view is searched over the position's epoch and the next."""
        import numpy as np

        if self._media is not None:
            mp, rank = self._media, self.plan.rank
            e = 0
            # An epoch's steps deliver its own samples and, under Last.WRAP, the one before's.
            while True:
                a, b = mp.epoch_bounds(e)
                lowest = None
                for s0 in range(a, b, 2048):
                    v = mp.view(min(2048, b - s0), s0)
                    hit = np.flatnonzero(
                        (v["position"] == position) & (v["rank"] == rank) & v["real"]
                    )
                    if len(hit):
                        return int(v["step"][hit[0]])
                    if len(v["position"]):
                        m = int(v["position"].min())
                        lowest = m if lowest is None else min(lowest, m)
                if b <= a or (lowest is not None and lowest > position):
                    raise ValueError(
                        f"item_at({position}): rank {rank} of {self.plan.world_size} does not "
                        "deliver it"
                    )
                e += 1
        if self._positional():
            return position // self.plan.global_batch_size
        e = int(self._planner().epochs_of([position])[0])
        a, _ = self._epoch_bounds(e)
        _, b = self._epoch_bounds(e + 1)
        for s0 in range(a, b, 2048):
            sm = self._view(steps=min(2048, b - s0), start=s0).samples
            hit = np.flatnonzero(np.asarray(sm["position"]) == position)
            if len(hit):
                return int(sm["step"][hit[0]])
        raise ValueError(
            f"item_at({position}): no step of epochs {e} and {e + 1} delivers position {position} "
            f"on rank {self.plan.rank} of {self.plan.world_size}"
        )

    def item_at(self, position: int) -> dict[str, Any]:
        """Return one sample exactly as training will receive it, augmentation included.

        Use it to check an augmentation on a particular image, or to look at a sample named in a
        log:

        ```python
        sample = pipe.item_at(int(batch["position"][3]))
        ```

        For many samples, iterate [`steps`][forebay.Pipeline.steps] instead, since each call starts
        the pipeline anew.

        Args:
            position: The sample's position, as in `batch["position"]`.

        Returns:
            The sample's entries of its batch, with `step` added.

        Raises:
            ValueError: Another rank delivers this position, or the sample could not be read, so
                another was delivered in its place.
            TypeError: The batches are not dicts (a `.map` or `Python` function returns tuples)."""
        import numpy as np

        from_zero(position, "item_at(position)")
        p = self.plan
        size, rank = p.world_size, p.rank
        if self._media is None and self._positional():
            i = position % p.global_batch_size
            if i // p.local_batch_size != rank:
                raise ValueError(
                    f"item_at({position}): rank {i // p.local_batch_size} of {size} delivers it, "
                    f"not rank {rank}"
                )
        step = self._step_of(position)
        batch = self.batch_at(step)
        if not isinstance(batch, dict):
            raise TypeError(
                f"item_at({position}): the pipeline's batches are {type(batch).__name__}s, which "
                "do not say what position each sample has: return a dict from the function that "
                f"makes them, or index batch_at({step})"
            )
        # (RandomRows: one position per row of each sample)
        at = np.asarray(batch.get("position", []))
        hit = np.flatnonzero((at == position).reshape(len(at), -1).any(1))
        if not len(hit):
            raise ValueError(
                f"item_at({position}): step {step} delivers another sample in its place, since it "
                "could not be read or decoded; on_failure=forebay.OnFailure.ZERO keeps its slot"
            )
        item = self._sample_of(batch, int(hit[0]))
        item["step"] = step
        return item

    def _sample_of(self, batch: Batch, slot: int) -> dict[str, Any]:
        """One sample's entries of a batch, each key cut by its declaration (`_outputs`).

        A per-sample key gives the sample's entry. A token batch's `cu_seqlens`, offsets in the
        flattened `(B * seq_len)` inputs, gives the offsets within the sample's window, from 0, and
        `max_seqlen` the longest of those segments. The batch-wide count `failures` is left
        out."""
        from forebay._outputs import sample_of

        return sample_of(self._outputs(), batch, slot)

    def _outputs(self) -> dict[str, Output]:
        """The declarations of this pipeline's batch keys (`forebay._outputs.Output`, by key).

        The metadata every batch carries, the token engine's keys, each tensor and its lengths, and
        each field with its null mask when the column has nulls. Other engines' keys are undeclared:
        a sample takes a key whose length is the batch's."""
        from forebay import keys as K
        from forebay._outputs import Output, Place, Slicing

        sample, host = Slicing.SAMPLE, Place.HOST
        out: dict[str, Output] = {
            k.value: Output(sample, DType.INT64, host)
            for k in (K.Meta.ROW, K.Meta.POSITION, K.Meta.EPOCH, K.Meta.DRAW)
        }
        out[K.Meta.FAILURES.value] = Output(Slicing.BATCH)
        if self._on_failure is not OnFailure.REPLACE:
            out[K.Meta.VALID.value] = Output(sample, DType.BOOL, Place.OUTPUT)
        tk = self._tokens
        if tk is not None:
            T, dev = K.TokenKey, Place.OUTPUT
            out[T.TOKENS.value] = Output(sample, tk.dtype, dev)
            for k in (T.SOURCE, T.WINDOW, T.SOURCE_EPOCH):
                out[k.value] = Output(sample, DType.INT64, host)
            if tk.loss_mask:
                out[T.LOSS_MASK.value] = Output(sample, place=dev)
            docs = tk.documents
            if docs is not None and docs.segment_ids:
                out[T.SEGMENT_IDS.value] = Output(sample, DType.INT32, dev)
            if docs is not None and docs.position_ids:
                out[T.POSITION_IDS.value] = Output(sample, DType.INT32, dev)
            if docs is not None and docs.cu_seqlens:
                out[T.CU_SEQLENS.value] = Output(
                    Slicing.OFFSETS, DType.INT32, dev, of=T.TOKENS.value, span=tk.seq_len
                )
                out[T.MAX_SEQLEN.value] = Output(Slicing.LONGEST, of=T.CU_SEQLENS.value)
        for name, dt, _shape, ragged, _dec in self._tensors:
            out[name] = Output(sample, dt, Place.OUTPUT)
            if ragged:
                out[K.length_of(name)] = Output(sample, place=Place.OUTPUT)
        for eng in self._engines():
            out.update(eng.declarations())
        lists = _list_fields(self)
        padded = self._padded_lists()
        for n, (vals, _) in lists.items():
            dtype = DType(vals.dtype.name)
            if n in padded:
                out[n] = Output(sample, dtype, Place.OUTPUT)
            else:
                out[n] = Output(Slicing.RAGGED, dtype, Place.OUTPUT, offsets=K.offsets_of(n))
                out[K.offsets_of(n)] = Output(Slicing.OFFSETS, DType.INT64, Place.OUTPUT, of=n)
            out[K.length_of(n)] = Output(sample, DType.INT64, Place.OUTPUT)
        if self._fields:
            values = _resolve_fields(self)
            missing = dict(self._missing)
            for n in self._fields:
                if n in lists:
                    continue
                mask = K.is_null_of(n)
                nullable = mask in values
                out[n] = Output(
                    sample,
                    DType(values[n].dtype.name),
                    Place.OUTPUT,
                    null_mask=mask if nullable else None,
                    null_value=missing.get(n, -1) if values[n].dtype.kind != "b" else 0,
                )
                if nullable:
                    out[mask] = Output(sample, DType.BOOL, Place.OUTPUT, mask_of=n)
        # The sources' names, as every batch has them.
        if self._names:

            def ren(k: str | None) -> str | None:
                return None if k is None else self._key_of(k)

            out = {
                self._key_of(k): replace(
                    o,
                    null_mask=ren(o.null_mask),
                    mask_of=ren(o.mask_of),
                    of=ren(o.of),
                    offsets=ren(o.offsets),
                )
                for k, o in out.items()
            }
        from forebay.text import Text as TextStage, Tokenizer

        for f in self._maps:
            # Its strings; the tokens of a tokenizer that declares them.
            if isinstance(f, TextStage):
                out[f.key] = Output(sample)
                if isinstance(f.tokenizer, Tokenizer):
                    out[f.out] = Output(sample, DType.INT64, Place.OUTPUT)
        return out

    def steps(self, start_step: int | None = None) -> _Gen:
        """Iterate over steps without end, continuing from one epoch into the next.

        Use it when the training loop counts steps rather than epochs:

        ```python
        for step, batch in pipe.steps():
            train(batch)
            if step + 1 == total_steps:
                break
        ```

        Args:
            start_step: The first step. `None` starts at the step loaded by
                [`load_state_dict`][forebay.Pipeline.load_state_dict], or at 0.

        Returns:
            A generator of `(step, batch)` pairs. Closing it releases the pipeline's threads and
            buffers."""
        if start_step is None:
            return self._run()
        from_zero(start_step, "steps(start_step=)")
        return self._iter_from(start_step, progress=True)

    def stats(self) -> PipelineStats:
        """Return counters for the batches delivered so far.

        They include the steps and samples delivered, the rate, how long the loop waited for
        batches, and a summary of IO. Batches that raised before they reached the loop are not
        counted. [`explain`][forebay.Pipeline.explain] interprets these numbers.

        Returns:
            The counters. Empty before the first batch."""
        st = self._state.get("stats")
        if not st:
            return {}
        wall = max(st["last"] - st["t0"], 1e-9)
        waits, steps = st["times"].counts()
        return {
            "steps": st["steps"],
            "samples": st["samples"],
            "samples_per_s": st["samples"] / wall,
            "wait_ms_mean": 1e3 * st["wait_s"] / max(st["steps"], 1),
            "wait_ms_p50": _telemetry.ms(waits, 0.5),
            "wait_ms_p95": _telemetry.ms(waits, 0.95),
            "wait_ms_p99": _telemetry.ms(waits, 0.99),
            "step_ms_p50": _telemetry.ms(steps, 0.5),
            "step_ms_p95": _telemetry.ms(steps, 0.95),
            "io": [lane.io_stats() for lane in st["lanes"]],
        }

    def batch_schema(self) -> _schema.BatchSchema:
        """Show the keys, types, shapes and devices of this pipeline's batches.

        ```python
        print(pipe.batch_schema())
        ```

        It builds the next batch to find out, so your own [`map`][forebay.Pipeline.map] functions
        are included. The pipeline's position does not change.

        Returns:
            A [`BatchSchema`][forebay.schema.BatchSchema], which prints one line per key.

        Raises:
            ValueError: The pipeline is invalid, for the same reasons as when you iterate it."""
        from forebay.schema import BatchSchema, describe

        sub = replace(self)
        for k in ("_planner", "_window_plan", "_token_plan", "_order", "_order_errors"):
            if k in self._state:
                sub._state[k] = self._state[k]
        it = sub.steps()
        try:
            step, b = next(it)
        finally:
            it.close()
        # Several devices: the first device's batch.
        if isinstance(b, list):
            b = b[0]
        if not isinstance(b, dict):
            return BatchSchema({"batch": describe(b)}, step)
        return BatchSchema({k: describe(v) for k, v in b.items()}, step)

    def explain(self) -> Report:
        """Report whether training waited for data, and what to change if it did.

        Call it after a few hundred steps of real training:

        ```python
        for step, batch in pipe.epoch(0):
            train(batch)
        print(pipe.explain())
        ```

        [Explain and check](../concepts/explain.md) shows a report and how to read it.

        Returns:
            The report. `print` shows it, and its `findings` list what to change, with the largest
            estimated gain first.

        Raises:
            RuntimeError: The pipeline has not delivered any batches."""
        from forebay.explain import explain

        return explain(self)

    def _timed(
        self, gen: _Gen, lanes: list[_Lane], n_of: Callable[[_Step], int]
    ) -> Iterator[_Step]:
        import time

        t0 = time.perf_counter()
        st: _Stats = {
            "steps": 0,
            "samples": 0,
            "times": _forebay.LoopTimes(),
            "wait_s": 0.0,
            "lanes": lanes,
            "t0": t0,
            "last": t0,
        }
        self._state["stats"] = st
        import os

        # Set by Nsight Systems itself.
        nsys = bool(os.environ.get("NVTX_INJECTION64_PATH"))
        rec = _forebay.trace_record
        failed = True
        try:
            yield from self._timed_loop(gen, st, nsys, rec, n_of)
            failed = False
        except GeneratorExit:
            failed = False
            raise
        except Exception as e:
            log._emit(
                log.Level.DEBUG if self._stand_in else log.Level.ERROR,
                "pipeline",
                f"the loop stopped after {st['steps']} batches: {type(e).__name__}: "
                + str(e).partition("\n")[0],
            )
            raise
        finally:
            level = log.Level.INFO if st["last"] - t0 >= log._SUMMARY_S else log.Level.DEBUG
            if st["steps"] and "_part" not in self._state and _forebay.log_enabled(level.value):
                epoch = self._state.get("_epoch")
                what = "the loop" if epoch is None else f"epoch {epoch}"
                p = self.plan
                what += f", rank {p.rank}" if p.world_size > 1 else ""
                log._emit(level, "pipeline", _telemetry.summary(what, st))
            # Signal every lane before waiting on any (a helper may block in `next`), then drop
            # them.
            closing = list(lanes)
            for lane in closing:
                lane.stop()
            st["lanes"] = [_LaneSnapshot(lane) for lane in st["lanes"]]
            gen.close()
            late: RuntimeError | None = None
            for lane in closing:
                try:
                    lane.close()
                except RuntimeError as e:
                    late = late or e
            # An error after the last delivered batch, raised unless another is already on its way.
            if late is not None and not failed:
                raise late

    def _timed_loop(
        self,
        gen: _Gen,
        st: _Stats,
        nsys: bool,
        rec: Callable[[str, int, int], None],
        n_of: Callable[[_Step], int],
    ) -> Iterator[_Step]:
        import time

        lib = self._lib
        quiet = "_part" in self._state
        mark = _telemetry.Mark(st)
        times = st["times"]
        work = self._gpu_work()

        while True:
            # Every wait at first, then one in eight: recording takes some microseconds.
            probe = work if 1 <= st["steps"] < 32 or st["steps"] % 8 == 1 else None
            if probe is not None:
                probe.record()
            t = time.perf_counter()
            if _trace.RECORDING[0] or nsys or _trace.torch_profiler() is not None:
                w0 = time.monotonic_ns()
                # Absent on the first traced step.
                if "step_ns" in st:
                    # The consumer's time between batches.
                    rec("python.step", st["step_ns"], w0)
                with _range("wait"):
                    item = self._next(gen)
                st["step_ns"] = time.monotonic_ns()
                rec("python.wait", w0, st["step_ns"])
            else:
                item = self._next(gen)
            busy = probe is not None and not probe.query()  # type: ignore[no-untyped-call]
            t0 = _trace.start()
            # to_numpy: the host copies count as loader time.
            item = lib.finish(item)
            _trace.end("python.export", t0)
            lost = item[1].get(_LOST) if isinstance(item[1], dict) else None
            n = n_of(item) if lost is None else lost
            # Failures counted before the maps; device sub-pipelines' batches count their own.
            fails = self._state.get("_fails")
            self._check_failures(st, item, fails.popleft() if fails else None, n)
            if lost is not None:
                item = item[0], self._batch_nearby(item[0], item[1])
            now = time.perf_counter()
            sup = self._state.get("_supervised")
            # The commit point: progress and delivery counters change together.
            wait = now - t
            st["wait_s"] += wait
            if probe is not None:
                st["checked_s"] = st.get("checked_s", 0.0) + wait
                st["busy_s"] = st.get("busy_s", 0.0) + wait * busy
            st["steps"] += 1
            st["samples"] += n
            previous, st["last"] = st["last"], now
            # Time to the first batch (planning, lane start-up).
            if st["steps"] == 1:
                st["first"], st["first_samples"], st["first_wait"] = now, st["samples"], wait
                mark = _telemetry.Mark(st)
            else:
                times.add(wait, now - previous)
                if now - mark.at >= log._progress_s and not quiet:
                    log._emit(log.Level.INFO, "pipeline", _telemetry.progress(item[0], st, mark))
                    mark = _telemetry.Mark(st)
            if sup:
                counted, slots = sup.popleft()
                st["supervised"] = st["supervised"] + counted if "supervised" in st else counted
                st["target_slots"] = st["target_slots"] + slots if "target_slots" in st else slots
            self._commit()
            yield item

    def _gpu_work(self) -> torch.cuda.Event | None:
        """An event to record on the training loop's stream, for a torch pipeline on one GPU.

        Still pending once the next batch has arrived, the loop's earlier steps kept the GPU busy
        for the whole wait."""
        if self._library != "torch" or self._device is None or len(self._devices) > 1:
            return None
        import torch

        return _cuda_event() if torch.cuda.current_device() == self._device else None

    def _epoch_post(self) -> Callable[[_Step], _Step] | None:
        """What every delivered batch gets from the plan.

        Its items' `epoch` and only its real items (each per-item value cut to them: views, no
        copies): at a `Last.PARTIAL` epoch's end, and wherever an engine reports fewer than it holds
        (a budgeted epoch's last step for a rank it has no batch left for).

        None for a pipeline of device sub-pipelines (theirs did it)."""
        if self._devices and len(self._devices) > 1:
            return None
        from forebay import _sets

        partial = self.plan._last is Last.PARTIAL
        local = self.plan.local_batch_size
        many = isinstance(self.plan.units, RandomRows)
        sized = isinstance(self.plan.batching, RandomSize)
        planner: list[_Planner] = []

        def get() -> _Planner:
            if not planner:
                if "_planner" not in self._state:
                    self._state["_planner"] = self._planner()
                planner.append(self._state["_planner"])
            return planner[0]

        p = self.plan
        if (
            p._last is Last.DROP
            and p._window is None
            and p.weights is None
            and p.where is None
            and p.epoch_size is None
            and self._media is None
            and not _sets.drawn(p)
        ):
            rows = int(get().len)
            if rows < p.global_batch_size:
                raise ValueError(
                    f"Plan(last=forebay.Last.DROP): an epoch of {rows} items holds no whole batch "
                    f"of {p.global_batch_size}"
                )

        # Made before the lanes' threads copy the state, so their order errors reach this thread.
        errors: list[BaseException] = self._state.setdefault("_order_errors", [])
        # An order's next epoch is computed here between batches, so lanes never wait for the GIL.
        order = self._order_source() if p.order is not None else None
        seen_epoch = [-1]
        # Every key a lane writes is declared (a .python function's batches hold what it returns).
        # Before the names.
        declared: set[str] | None = (
            None
            if self._python is not None
            else (
                set(self._reserved())
                | {self._engine_key(k) for k, _ in self._named()}
                | self._state.get("_native_writes", set())
            )
        )
        ragged = self._ragged_keys()
        deliver = self._on_failure is not OnFailure.REPLACE
        # Meta.VALID goes to the output device: the loss is masked there.
        lib = self._lib if deliver else None
        mirrored = self._video_flips()

        def post(item: _Step) -> _Step:
            if errors:
                raise errors[0]
            step, b = item
            if not isinstance(b, dict):
                return item
            # Set by a lane that reports its batch's real items.
            valid = b.pop("_valid", None)
            zeroed = b.pop(_ZEROED, None)
            if declared is not None:
                undeclared = b.keys() - declared
                if undeclared and not all(_derived(k, declared) for k in undeclared):
                    raise RuntimeError(
                        f"forebay: an engine wrote {sorted(undeclared)}, which forebay.keys does "
                        "not declare for this pipeline (a forebay bug: please report it)"
                    )
            if Meta.EPOCH not in b and Meta.POSITION in b:
                b[Meta.EPOCH.value] = np.asarray(
                    get().epochs_of(np.asarray(b[Meta.POSITION], np.int64).tolist()), np.int64
                )
            if Meta.DRAW not in b and Meta.POSITION in b:
                b[Meta.DRAW.value] = _draw_keys(p.draws, p.seed, b)
            if mirrored is not None and Meta.DRAW in b:
                b[VideoKey.FLIP.value] = mirrored(b[Meta.DRAW])
            if order is not None and b.get("epoch") is not None and len(b["epoch"]):
                e = int(b["epoch"][-1])
                if e != seen_epoch[0]:
                    seen_epoch[0] = e
                    order.prefetch(e + 1)
            held = len(b["position"]) if "position" in b else local
            # Per item, before the padding is cut: narrowed with the rest.
            if lib is not None and Meta.ROW in b:
                b[Meta.VALID.value] = lib.device(_valid_mask(held, zeroed), "bool")
            # A lane that reports its real items: a budget's filler, a trimmed tail.
            if valid is not None:
                if valid < held:
                    b = _narrow(b, valid, held, ragged)
            elif partial:
                n = get().valid(step)
                if n < local:
                    b = _narrow(b, n, local, ragged)
            if many or sized:
                count, size, _, _ = cast(_forebay.SetPlanner, get()).step(step)
                if many:
                    b[_sets.COUNT] = count
                if sized:
                    b[ImageKey.BUCKET.value] = size
            return step, b

        return post

    def _video_flips(self) -> Callable[[NDArray], NDArray] | None:
        """Which clips the pipeline's HFlip mirrors, from their draw keys (None: it has none).

        The decoder does not flip video, so no engine reports it as it does for images."""
        from forebay import geometric
        from forebay.augment import Augment

        # (beside images, `flip` is the images')
        if self._video is None or self._image is not None:
            return None
        flip = next(
            (
                o
                for m in self._maps
                if isinstance(m, (geometric.Geometric, Augment))
                for o in m.ops
                if isinstance(o, geometric.HFlip)
            ),
            None,
        )
        if flip is None:
            return None
        # (a flip's draw does not depend on the size)
        return lambda draws: np.asarray(geometric.params((flip,), draws, 8, 8)["fx"]) < 0

    def _ragged_keys(self) -> dict[str, str]:
        """{offsets key: values key} of the outputs whose padding items hold empty lists.

        They are the list fields and the decoders' ragged outputs."""
        padded = self._padded_lists()
        lists = [n for n in _list_fields(self) if n not in padded]
        return {offsets_of(n): n for n in [*lists, *self._ragged_decoded()]}

    def _log_as(self, column: str) -> _forebay.FailureLog:
        """This run's failure log for the engine that writes `column`, under its batch key."""
        # (an engine opened outside a loop, to measure or describe it, has a log of its own)
        log = self._failure_log or self._state.get("_failures") or _forebay.FailureLog()
        return log.named(self._key_of(column))

    def failed_samples(self) -> list[FailedSample]:
        """Return the samples that could not be read or decoded in the current or last loop.

        ```python
        for s in pipe.failed_samples():
            print(s.step, s.row, s.path, s.reason)
        ```

        The list covers the steps delivered so far, and at most the newest 1,024 failures of the
        loop. A sample that failed in two sources is listed for each.

        Returns:
            A [`FailedSample`][forebay.errors.FailedSample] for each failure, by step."""
        # Engines work ahead of the loop: their later steps are left out.
        end = max(int(self._state.get("step", 0)), int(self._state.get("_refused", -1)) + 1)
        return self._failed(0, end)

    def _failed(self, start: int, end: int) -> list[FailedSample]:
        """The run's recorded failures in steps `start` to `end` (exclusive), by step."""
        log: _forebay.FailureLog | None = self._state.get("_failures")
        rows = [f for f in log.failures() if start <= f[1] < end] if log is not None else []
        rows.sort(key=lambda f: (f[1], f[0], f[2]))
        paths = self._paths_of([(source, row) for source, _, row, _, _ in rows])
        return [
            FailedSample(step, row, source, Stage(stage), reason, path)
            for (source, step, row, stage, reason), path in zip(rows, paths)
        ]

    def _paths_of(self, at: Sequence[tuple[str, int]]) -> list[str | None]:
        """The file of each `(batch key, row)`, from the manifest; None where it names none."""
        out: list[str | None] = [None] * len(at)
        src = self.plan.dataset
        if not at or not (isinstance(src, Dataset) and src.kind is SourceKind.MANIFEST):
            return out
        from forebay import _manifest as M

        for key in {k for k, _ in at}:
            slots = [i for i, (k, _) in enumerate(at) if k == key]
            # (a Python function's first column: the manifest's first without `columns=`)
            read = self._python.columns if self._python is not None else (self._engine_key(key),)
            column = read[0] if read else None
            try:
                uris = M.blob_uris(src.dataset_dir, column, [at[i][1] for i in slots], src.endpoint)
            except (OSError, KeyError, ValueError, RuntimeError):
                # A message still helps without its paths.
                continue
            for i, uri in zip(slots, uris):
                out[i] = uri
        return out

    def _engine_policy(self) -> str:
        """`on_failure` as the engines take it.

        They deliver a step whose every sample failed zeroed, for the loop to replace."""
        if self._on_failure is OnFailure.REPLACE:
            return str(OnFailure.REPLACE_OR_ZERO.value)
        return str(self._on_failure.value)

    def _batch_nearby(self, step: int, lost: Batch) -> Batch:
        """The batch of a step near `step`, whose every sample failed.

        It is made as training would receive it at its own step, so it is whole: every source, label
        and map result belongs to the samples in its `row`. Which step it is follows from the plan,
        so a resumed run takes the same one.

        Args:
            step: The step.
            lost: What stands for its batch (`_LOST`).

        Raises:
            StepFailed: The steps nearby failed as well, or hold no batch like it."""
        n: int = lost[_LOST]
        keys, bucket = lost.get(_LIKE, (set(), None))
        cause: BaseException | None = lost.get(_CAUSE)
        why = "and no step near it has a batch to take its place"
        kept = ("_planner", "_window_plan", "_token_plan", "_order", "_order_errors")
        for at in (step + sign * d for d in range(1, 9) for sign in (-1, 1)):
            if at < 0 or self._stand_in:
                continue
            sub = replace(
                self,
                _start_step=at,
                _resume_step=None,
                _window_plan=self._shared_window_plan(),
                _token_plan=self._shared_token_plan() if self._tokens is not None else None,
                _max_failures=None,
                _max_failure_rate=1.0,
                _failure_log=_forebay.FailureLog(),
                _stand_in=True,
            )
            sub._state.update({k: self._state[k] for k in kept if k in self._state})
            sub._state.update(_checked=True, _part=True)
            it = sub._run()
            try:
                _, b = next(it)
            except (StepFailed, StopIteration):
                continue
            except RuntimeError as e:
                why, cause = f"and step {at} could not be read in its place: {e}", cause or e
                break
            finally:
                it.close()
            if not isinstance(b, dict) or Meta.ROW not in b:
                # (a collate function's own structure: a whole batch only)
                if n == self.plan.local_batch_size:
                    return b
                continue
            held = len(b[Meta.ROW])
            # (a step of another medium, shape or size would not suit the model, or the other ranks)
            at_key = _renamed(self._names, ImageKey.BUCKET.value)
            if held < n or not keys <= b.keys() or _bucket_of(b, at_key) != bucket:
                continue
            if held > n:
                ragged = {
                    _renamed(self._names, k): _renamed(self._names, v)
                    for k, v in self._ragged_keys().items()
                }
                b = _narrow(b, n, held, ragged)
            return {**b, _renamed(self._names, Meta.FAILURES.value): n}
        self._state["_refused"] = step
        raise StepFailed(
            f"forebay: every sample of step {step} failed, {why}. "
            f"to_{self._library}(on_failure=forebay.OnFailure.REPLACE_OR_ZERO) delivers such a "
            "step with its samples zeroed and batch['valid'] False",
            self._failed(step, step + 1),
            step,
        ) from cause

    def _next(self, gen: _Gen) -> _Step:
        """`next(gen)`, an engine's error raised as its `forebay.errors` type."""
        try:
            return next(gen)
        except _forebay.StepLost as e:
            message, step = e.args
            self._state["_refused"] = step
            self._check_stop(step)
            raise StepFailed(message, self._failed(step, step + 1), step) from None
        except _forebay.ReadStopped as e:
            raise ReadFailed(str(e)) from None

    def _check_stop(self, step: int) -> None:
        """Raise if a read of `step` failed for a reason that is not the sample's fault.

        A store is down, or an option is too small: no sample is replaced for it."""
        log: _forebay.FailureLog | None = self._state.get("_failures")
        stop = log.stop() if log is not None else None
        if stop is not None and stop[0] <= step:
            self._state["_refused"] = stop[0]
            raise ReadFailed(
                f"forebay: reading stopped at step {stop[0]}: {stop[1]}",
                self._failed(stop[0], stop[0] + 1),
            )

    def _check_failures(
        self, st: _Stats, item: _Step, counted: int | None = None, samples: int = 0
    ) -> None:
        """Warn at the loop's first failed sample, and raise once the failure budget is exceeded.

        The budget is `to_torch(max_failures=, max_failure_rate=)`, checked against the totals this
        batch would make: `samples` is its delivered samples, not yet counted. `counted` is the
        step's failures counted before the maps (`_per_step`); without it they are read from the
        batch (device sub-pipelines' dicts). The failures are added to the statistics even when the
        batch is refused, so `stats()` and `explain()` show them."""
        bs = item[1] if isinstance(item[1], list) else [item[1]]
        new = (
            counted
            if counted is not None
            else sum(_count(b.get("failures")) for b in bs if isinstance(b, dict))
        )
        log: _forebay.FailureLog | None = self._state.get("_failures")
        for source, message in log.take_warnings() if log is not None else ():
            warnings.warn(f"forebay: {source}: {message}", stacklevel=4)
        if not new:
            return
        step = item[0]
        self._check_stop(step)
        if self._stand_in:
            return
        before = st.get("failures", 0)
        st["failures"] = before + new
        f, n = st["failures"], st["samples"] + samples
        if not before and self._max_failures != 0:
            if self._on_failure is OnFailure.ZERO:
                became = "was set to zero, with batch['valid'] False"
            elif isinstance(item[1], dict) and _LOST in item[1]:
                became = "is replaced by one of a step nearby, as the whole step failed"
            else:
                became = "was replaced by another sample of the batch"
            warnings.warn(
                f"forebay: {new} sample(s) of step {step} failed to read or decode, and each "
                f"{became} (to_{self._library}(on_failure=)). pipe.failed_samples() lists every "
                f"failure, and to_{self._library}(max_failures=0) raises instead. Warned "
                "once per loop." + listing(self._failed(step, step + 1)),
                RuntimeWarning,
                skip_file_prefixes=(os.path.dirname(os.path.abspath(__file__)),),
            )
        # The failure rate of the newest samples, between two marks of the totals set 5,000 apart.
        marks = st.setdefault("failure_marks", [(0, 0), (0, 0)])
        if n - marks[1][0] >= 5_000:
            marks[:] = [marks[1], (n, f)]
        recent, bad = n - marks[0][0], f - marks[0][1]
        rate = bad / recent if recent >= 1_000 else 0.0
        limit = self._max_failure_rate
        if rate > limit / 10 and "failures_warned" not in st:
            st["failures_warned"] = True
            warnings.warn(
                f"forebay: {rate:.2%} of the last {recent:,} samples failed to read or decode. The "
                f"run stops above {limit:.0%} (to_{self._library}(max_failure_rate=)). "
                "pipe.failed_samples() lists them.",
                RuntimeWarning,
                skip_file_prefixes=(os.path.dirname(os.path.abspath(__file__)),),
            )
        over = None
        if self._max_failures is not None and f > self._max_failures:
            over = f"{f} failed samples in {n} delivered exceeds max_failures={self._max_failures}"
        elif rate > limit:
            over = (
                f"failure rate {rate:.2%} ({bad} of the last {recent}) exceeds "
                f"max_failure_rate={limit:.2%}"
            )
        if over is not None:
            self._state["_refused"] = step
            raise TooManyFailures(f"forebay: {over}", self._failed(0, step + 1), f, n)

    def check(
        self,
        plan: bool = True,
        steps: int = 300,
        raise_on: _options.Severity | None = _options.Severity.ERROR,
    ) -> CheckReport:
        """Look for mistakes in the plan and pipeline, before training.

        ```python
        print(pipe.check())  # raises on an error
        ```

        It reports, for example, batch rules that the data cannot satisfy, oversampling that repeats
        reads, high request counts, and documents that packing cuts off before any token that counts
        in the loss. Each issue comes with a suggested fix. See
        [Explain and check](../concepts/explain.md).

        Args:
            plan: Also plan some steps and check what they contain. `False` checks only the
                settings.
            steps: The number of steps to plan.
            raise_on: Raise for issues of this severity or worse. `None` never raises.

        Returns:
            The issues, most severe first. `print` shows them with their fixes.

        Raises:
            forebay.errors.CheckFailed: An issue is at least as severe as `raise_on`."""
        from forebay.check import check

        return check(self, plan=plan, steps=steps, raise_on=raise_on)

    def diversity(
        self, windows: int = 8, steps: int = 50, epochs: int = 2, by: str | None = None
    ) -> Across:
        """Measure how well a plan mixes its batches, without reading data.

        A plan can mix well at the start and badly later on, or on another rank. This samples
        several stretches of the first epochs, across all ranks, and compares their batches with
        independent random sampling.

        ```python
        pipe.diversity(by="camera")
        ```

        Args:
            windows: The number of stretches to plan.
            steps: The steps in each stretch.
            epochs: The number of epochs to spread them over.
            by: The column whose groups should mix, such as a camera or a source. The default is the
                column of the plan's batch rule, or else the label.

        Returns:
            For each stretch, its diversity (the distinct groups in a batch, where 1 means as many
            as in independent random sampling), its spread (how much the counts of each group vary
            between batches, as a multiple of independent sampling's) and the groups it missed. Also
            the lowest and median diversity, the largest and median spread, and how far apart
            repeats of a row are. Large batches hold every group and reach a diversity of 1 even
            when they mix badly: the spread shows that.

        Raises:
            ValueError: `by` is not a column that groups rows, or the dataset has no labels and `by`
                is not given."""
        from forebay._diversity import diversity_across

        return diversity_across(self, windows, steps, epochs, by)

    def tradeoffs(
        self,
        candidates: list[Candidate] | None = None,
        steps: int = 300,
        **estimate_kw: Unpack[EstimateKw],
    ) -> Tradeoffs:
        """Compare ways to shuffle: what each costs in reads, and how well it mixes batches.

        ```python
        print(pipe.tradeoffs())  # nothing is read
        ```

        For each candidate, the table gives the estimated samples/s and what limits it, requests and
        MB per sample, the cost of an epoch's requests, and the diversity of the batches. Candidates
        that no other beats on every count are marked. See
        [Shuffling and IO cost](../concepts/shuffle.md).

        Args:
            candidates: The plans to compare, each a dict of `Plan` arguments to change. `None`
                compares the shuffle modes and several window sizes.
            steps: The number of steps to plan for each.
            **estimate_kw: Measurements of your setup, passed to
                [`PlanView.estimate`][forebay.plan_view.PlanView.estimate], such as `step_ms=` or
                `decode_ms_per_sample=`.

        Returns:
            The table, one row per candidate. `print` shows it."""
        from forebay.tradeoffs import tradeoffs

        return tradeoffs(self, candidates, steps=steps, **estimate_kw)

    def _check_cpu(self) -> None:
        """A CPU pipeline (device None) runs only CUDA-free parts; GPU-only parts raise (named)."""
        if self._patches is not None and self._patches.decompress is On.GPU:
            raise RuntimeError(
                "forebay: Tensor(decompress=forebay.On.GPU) needs a CUDA device, and this "
                "pipeline runs on the CPU (to_numpy(), to_torch('cpu'), or no to_*() call): "
                "decompress on the CPU (decompress=forebay.On.CPU / AUTO) or pick a GPU "
                "with to_torch('cuda')"
            )
        for vd in [self._video, *self._more_videos] if self._video is not None else []:
            gpu_only = [
                (vd.decode in (VideoDecode.NVDEC, VideoDecode.HYBRID), f"decode={vd.decode!r}"),
                (
                    self._tuning is not None and bool(self._tuning.video.gpu_pool_mb),
                    "a GPU decoded pool (forebay.tuning.Video(gpu_pool_mb=))",
                ),
            ]
            for on, what in gpu_only:
                if on:
                    raise RuntimeError(
                        f"forebay: Video({what}) needs a CUDA device, and this pipeline runs on "
                        "the CPU (to_numpy(), to_torch('cpu'), or no to_*() call): decode on the "
                        "CPU "
                        "(decode=forebay.VideoDecode.CPU / AUTO) or pick a GPU with "
                        "to_torch('cuda')"
                    )
        for f in self._maps:
            if getattr(f, "cuda_only", False):
                raise RuntimeError(
                    f"forebay: the {type(f).__name__} stage runs on a CUDA device only so far; the "
                    "CPU path (to_numpy(), to_torch('cpu'), or no to_*() call) runs .map stages "
                    "and forebay.Text sources: pick a GPU with to_torch('cuda')"
                )

    def _placed(self, steps: _Gen) -> _Gen:
        """`steps`, its threads started on the cores of `Loader(placement=)`.

        A thread runs where the one that starts it may run, and every engine starts its threads
        before the first step, so the loop's thread is restricted until then."""
        from forebay.tuning import loop_cache_cpus

        near = loop_cache_cpus()
        if near is None:
            yield from steps
            return
        allowed = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, near)
            try:
                first = next(steps, None)
            finally:
                os.sched_setaffinity(0, allowed)
            if first is not None:
                yield first
                yield from steps
        finally:
            steps.close()

    if TYPE_CHECKING:
        # (type checkers then refuse `for ... in pipe`)
        __iter__: ClassVar[None]
    else:

        def __iter__(self) -> NoReturn:
            raise TypeError(
                "a forebay.Pipeline is not iterable: use pipe.epoch(e) for the batches of epoch e, "
                "forebay.Epochs(pipe) for a loader that a trainer iterates once per epoch, or "
                "pipe.steps() for batches without end"
            )

    def _run(self) -> _Gen:
        """Yield the steps from the loaded one, or 0, without end."""
        g = self._iterate()
        if (
            self._tuning is not None
            and self._tuning.loader.placement is _options.Placement.LOOP_CACHE
        ):
            g = self._placed(g)
        # Closed at exit: see _close_live_iterators.
        _LIVE_ITERATORS.add(g)
        return g

    def _summary(self) -> str:
        """The pipeline in one line, for the log."""
        p = self.plan
        where = self._devices or (self._device,)
        on = ", ".join("the CPU" if d is None else f"cuda:{d}" for d in where)
        ranks = f", rank {p.rank} of {p.world_size}" if p.world_size > 1 else ""
        root = getattr(p.dataset, "_root", type(p.dataset).__name__)
        columns = dict.fromkeys(c for s in _routing.sources(self) for c in s.columns)
        columns |= dict.fromkeys([t[0] for t in self._tensors] + [c.column for c in self._lists])
        return (
            f"{', '.join(columns) or 'fields'} of {root}: "
            f"{p.global_batch_size:,} samples a step{ranks}, on {on}"
        )

    def _iterate(self) -> _Gen:
        """The steps; an allocation that fails on the GPU says what the pipeline holds there."""
        try:
            yield from self._iterate_lanes()
        except RuntimeError as e:
            if "CUDA_ERROR_OUT_OF_MEMORY" in str(e) and "_part" not in self._state:
                from forebay.resources import gpu_note

                raise RuntimeError(f"{gpu_note(self)} ({e})") from e
            raise

    def _iterate_lanes(self) -> _Gen:
        # This iteration starts at the resume point itself.
        object.__setattr__(self, "_resume_step", None)
        # A proposal of an earlier iteration is not this one's progress.
        self._state.pop(_NEXT_STEP, None)
        # A token lane's loss-mask counts: this iteration's own, if any.
        self._state.pop("_supervised", None)
        # This run's failed samples, recorded by every engine it opens.
        self._state["_failures"] = self._failure_log or _forebay.FailureLog()
        self._pin_fingerprint()
        self._check_lanes()
        self._check_built_targets()
        if not self._state.get("_checked"):
            from forebay.check import warn_on_start

            self._state["_checked"] = True
            warn_on_start(self)
        if self._library == "numpy" and any(
            dt is DType.BFLOAT16 for _, dt, _, _, _ in self._tensors
        ):
            from forebay._arrays import BFLOAT16_NUMPY

            raise TypeError(BFLOAT16_NUMPY)
        self._check_mixup_labels()
        if len(self._devices) <= 1:
            # Built before the lanes open, so every lane reads it.
            self._shared_window_plan()
        if self._device is None and not self._devices:
            self._check_cpu()
        else:
            # Compile the Triton kernels for this GPU before a lane loads them (else baseline PTX).
            from forebay.kernels import ensure_compiled

            devices = self._devices or ((self._device,) if self._device is not None else ())
            _check_gpus(devices)
            for d in devices:
                ensure_compiled(d)
        log._emit(log.Level.INFO, "pipeline", self._summary(), once=True)
        if self._device is not None and len(self._devices) <= 1:
            from forebay.resources import refuse_short

            refuse_short(self)
        lanes: list[_Lane] = []
        if self._devices and len(self._devices) > 1:
            # One lane per device in this process: device i is data-parallel rank r * n + i.
            n, size, r = len(self._devices), self.plan.world_size, self.plan.rank
            subs = [
                _checked(
                    replace(
                        self,
                        plan=replace(self.plan, world_size=size * n, rank=r * n + i),
                        _devices=(),
                        _device=d,
                        _failure_log=self._state["_failures"],
                    )
                )
                for i, d in enumerate(self._devices)
            ]
            for sp in subs:
                # The whole loop's log covers them.
                sp._state["_part"] = True
            its = [sp._run() for sp in subs]

            def gen() -> _Gen:
                while True:
                    outs = [next(it) for it in its]
                    # The sub-pipelines' lanes exist once they have started.
                    if not lanes:
                        lanes.extend(lane for sp in subs for lane in sp._state["stats"]["lanes"])
                    self._propose(outs[0][0] + 1)
                    yield outs[0][0], [b for _, b in outs]

            def n_of_devices(item: _Step) -> int:
                return sum(len(b["row"] if "row" in b else b.get("position", [])) for b in item[1])

            yield from self._timed(gen(), lanes, n_of_devices)
            return

        ran = self

        def n_of(item: _Step) -> int:
            b = item[1]
            if ran._maps or isinstance(self.plan.units, RandomRows):
                return int(self._state.get("_mapped_n", 0))
            if isinstance(b, dict):
                return len(b["row"] if "row" in b else b.get("position", []))
            # A custom collate's non-dict batch.
            return self.plan.local_batch_size

        route = self._route()
        if route.joined:
            ran, joined = self._native_run(lanes, Pipeline._iter_joined)
            yield from self._timed(ran._pipelined(joined), lanes, n_of)
            return
        if route.stepped:
            yield from self._timed(self._pipelined(lambda p: p._iter_media(lanes)), lanes, n_of)
            return
        E = _routing.Engine
        engine = route.engine
        if engine is E.TOKENS:
            assert self._tokens is not None
            # Per-source supervised targets, summed in _timed_loop.
            if self._tokens.loss_mask:
                self._state["_supervised"] = collections.deque()
        if engine in (E.ROWS, E.DECODE):
            from forebay.python_stage import iter_python

            run: Callable[[Pipeline], _Gen] = lambda p: iter_python(p, lanes)
        elif engine is E.BOXES and self._patches is None:
            from forebay._windows import iter_windows

            run = lambda p: iter_windows(p, lanes)
        elif engine is E.IMAGE:
            ran, run = self._native_run(lanes, Pipeline._iter_image)
        elif engine is E.TENSOR:
            ran, run = self._native_run(lanes, Pipeline._iter_tensors)
        elif engine is E.TOKENS:
            ran, run = self._native_run(lanes, Pipeline._iter_tokens)
        else:
            run = {
                E.BOXES: lambda p: p._iter_patches(lanes),
                E.AUDIO: lambda p: p._iter_audio(lanes),
                E.VIDEO: lambda p: p._iter_video(lanes),
            }[engine]
        yield from self._timed(ran._pipelined(run), lanes, n_of)

    def _several_lanes(self) -> bool:
        """Whether the pipeline runs several engines over one plan, joined natively."""
        return self._route().joined

    def _joinable_rows(self) -> bool:
        """Whether every engine has a join adapter and reads a window plan a join shares."""
        route = self._route()
        joins = _routing.JOINS.get(route.unit, frozenset())
        return all(
            b.engine in joins and b.engine not in _routing.OWN_WINDOWS for b in route.branches
        )

    def _sized_columns(self) -> tuple[str, ...] | None:
        """The columns whose stored bytes size the window plan's blocks.

        The plan's (`StorageWindow(columns=)`, else every stored column) for engines of rows; audio
        and video size their own by their column. `None` leaves each engine its own column's
        bytes."""
        w = self.plan._window
        if w is None:
            return self._window_columns
        # Audio and video plan their own windows.
        if not self._joinable_rows():
            if w.columns is not None:
                raise ValueError(
                    "StorageWindow(columns=): windows sized by named columns plan rows of images, "
                    "tensors, decoded and raw byte columns only"
                )
            return self._window_columns
        named = w._columns_of(self.plan.dataset)
        return self._window_columns if named is None else named

    def _shared_window_plan(self) -> _forebay.WindowPlan | None:
        """The window plan every planner and engine of this pipeline reads, built once.

        `None`: no window plan, or engines that build their own. The pipeline's planner builds it
        (`_planner`); previews, epoch bounds, every engine of a join and the copies that iterate
        from a step then all compose the same batches from this one plan."""
        if self._window_plan is not None:
            return self._window_plan
        if (self.plan._window is None and self.plan._rule is None) or not self._joinable_rows():
            return None
        if "_window_plan" not in self._state:
            if "_planner" not in self._state:
                self._state["_planner"] = self._planner()
            self._state.setdefault("_window_plan", None)
        shared: _forebay.WindowPlan | None = self._state["_window_plan"]
        return shared

    def _shared_token_plan(self) -> _forebay.TokenPlan:
        """The token plan every planner and the engine of this token pipeline read, computed once.

        Its windows or its packed bins: a corpus is packed once, whatever previews, counts or
        delivers its samples."""
        if self._token_plan is not None:
            return self._token_plan
        if "_token_plan" not in self._state:
            if "_planner" not in self._state:
                self._state["_planner"] = self._planner()
            self._state["_token_plan"] = cast(
                _forebay.TokenPlanner, self._state["_planner"]
            ).token_plan
        shared: _forebay.TokenPlan = self._state["_token_plan"]
        return shared

    def _known_window_plan(self) -> _forebay.WindowPlan | None:
        """The shared window plan once built (`_shared_window_plan`), without building it."""
        known: _forebay.WindowPlan | None = self._window_plan or self._state.get("_window_plan")
        return known

    def _camera_buckets(self) -> tuple[int, ...]:
        """Each row's bucket for every camera of a bucketed join.

        `bucket_of=`, else the bucket whose aspect ratio is nearest (log scale; the first of equals)
        the first camera's, from its sizes in the manifest.

        Raises:
            ValueError: The manifest records no sizes of the first camera."""
        vd = self._video
        assert vd is not None and vd.buckets is not None
        if vd.sample_buckets is not None:
            return vd.sample_buckets
        if "_camera_buckets" not in self._state:
            a = self._attributes()
            names = _forebay.size_columns(vd.column, list(a.keys()))
            if names is None:
                raise ValueError(
                    f"Video: bucketed cameras take each clip's bucket from the first camera's "
                    f"size, and the dataset records no sizes of {vd.column!r}: give bucket_of="
                )
            w, h = (np.asarray(a[n], np.float64) for n in names)
            ar = np.log(np.maximum(w, 1) / np.maximum(h, 1))
            shapes = np.log(np.asarray([s[2] / s[1] for s in vd.buckets]))
            self._state["_camera_buckets"] = tuple(
                int(x) for x in np.abs(ar[:, None] - shapes[None, :]).argmin(1)
            )
        out: tuple[int, ...] = self._state["_camera_buckets"]
        return out

    def _lane_subs(self) -> list[tuple[str, Self]]:
        """The one-engine pipelines a joined pipeline runs, per route branch: `(name, pipeline)`.

        Execution and `plan_view` both use them, so a preview reads what the engines read. Every
        engine plans the same rows, by the bytes of all their columns when a window or rule groups
        the reads (or the columns the plan names), and reads the one window plan the pipeline
        shares; the first delivers the fields, except list fields, which the join gathers by its
        delivered rows."""
        p = self.plan
        route = self._route()
        cols = tuple(c for b in route.branches for src in b.sources for c in src.columns)
        wc = cols if (p._window is not None or p._rule is not None) else None
        shared = self._known_window_plan()
        lists = _list_fields(self)
        own = tuple(n for n in self._fields if n not in lists)
        bare = replace(
            self,
            _image=None,
            _more_images=(),
            _tensors=(),
            _bytes=(),
            _python=None,
            _decoders=(),
            _fields=(),
            _maps=(),
            _patches=None,
            _audio=None,
            _video=None,
            _more_videos=(),
            _window_columns=wc,
            _failure_log=self._state.get("_failures"),
            _window_plan=shared,
            _box_uses=self._box_uses if self._patches is None else self._patches.samples,
        )
        images = ([self._image] if self._image is not None else []) + list(self._more_images)
        videos = {
            m.column: m
            for m in ([self._video] if self._video is not None else []) + list(self._more_videos)
        }
        E, C = _routing.Engine, _routing.Content
        subs: list[tuple[str, Self]] = []
        for i, b in enumerate(route.branches):
            fields = own if i == 0 else ()
            src = b.sources[0]
            if b.engine is E.IMAGE:
                # (every image of the column: one engine's outputs)
                im, *more = (m for m in images if m.column == src.columns[0])
                sub = replace(bare, _image=im, _more_images=tuple(more), _fields=fields)
            elif b.engine is E.VIDEO:
                # A camera: the first reads the clip's audio and tensors too.
                vd = videos[src.columns[0]]
                # Every camera shows the moment drawn on the first camera's video.
                assert self._video is not None
                if vd.column != self._video.column:
                    vd = replace(vd, clock=self._video.column)
                # Every camera at the first camera's bucket of each clip.
                if vd.buckets is not None:
                    vd = replace(vd, sample_buckets=self._camera_buckets())
                sub = replace(bare, _video=vd, _more_videos=(), _fields=fields)
            elif b.engine is E.AUDIO:
                sub = replace(bare, _audio=self._audio, _fields=fields)
            elif b.engine is E.TENSOR:
                # The per-row tensors: the box engine cuts the chunked ones.
                sub = replace(
                    bare,
                    _tensors=tuple(t for t in self._tensors if t[0] in src.columns),
                    _fields=fields,
                )
            elif b.engine is E.BOXES and src.content is C.VOLUME:
                sub = replace(bare, _patches=self._patches, _fields=fields, _box_uses=1)
            elif b.engine is E.BOXES:
                sub = replace(bare, _python=self._python, _fields=fields)
            elif b.engine is E.DECODE and src.content is C.DECODED:
                sub = replace(
                    bare,
                    _decoders=tuple(d for d in self._decoders if d.name == src.name),
                    _fields=fields,
                )
            elif b.engine is E.DECODE:
                sub = replace(bare, _bytes=src.columns, _fields=fields)
            else:
                raise AssertionError(f"no join adapter for the {b.engine.value} engine")
            subs.append((b.name, sub))
        return subs

    def _plan_view_lanes(
        self, steps: int, start: int | None, shuffle: ShuffleSpec | None
    ) -> PlanView:
        """The plan view of a pipeline of several engines.

        The first engine's samples and steps, with every engine's bytes and requests as columns of
        their own (`bytes_<engine>`, `gets_<engine>`, ...) and summed into `bytes`, `reads`, `gets`
        and `fetched`."""
        from forebay.plan_view import PlanView

        views = [(name, sub._plan_view(steps, start, shuffle)) for name, sub in self._lane_subs()]
        first = views[0][1]
        samples, steps_t = dict(first.samples), dict(first.steps)
        for name, v in views:
            if not np.array_equal(v.samples["row"], first.samples["row"]):
                raise RuntimeError(
                    f"forebay: plan_view: the {name} engine plans other rows than the "
                    f"{views[0][0]} engine"
                )
            samples[f"bytes_{name}"] = v.samples["bytes"]
            for k in ("reads", "bytes", "gets", "fetched"):
                if k in v.steps:
                    steps_t[f"{k}_{name}"] = v.steps[k]
        samples["bytes"] = np.sum(
            [np.asarray(v.samples["bytes"], np.int64) for _, v in views], axis=0
        )
        for k in ("reads", "bytes", "gets", "fetched"):
            if all(k in v.steps for _, v in views):
                steps_t[k] = np.sum([np.asarray(v.steps[k], np.int64) for _, v in views], axis=0)
        return PlanView(
            samples,
            steps_t,
            kind=first.kind,
            shuffle=first.shuffle,
            epoch_samples=first.epoch_samples,
            dataset_dir=first.dataset_dir,
            batch=first.batch,
            ceiling=first.ceiling,
        )

    def _iter_joined(self, lanes: list[_Lane], todo: _Ahead | None = None) -> _Gen:
        """The engines of a joined route over one plan, as one native join.

        Every engine takes the plan's groups from one shared feed and reports its failed examples;
        the native join checks each step's examples agree, settles the failures of every engine once
        and resolves them all with the same decision (`_forebay.Join`), so slot i of every output is
        one example and each failed example counts once. A batch holds the first engine's keys, then
        each other engine's (a key it shares with an earlier one, other than the example's identity,
        as `<engine's name>_<key>`). `todo`: the stages the join's delivery thread runs."""
        from forebay._decode import decode_lane

        if not isinstance(self.plan.batching, RandomSize) and any(
            m.buckets
            for m in ([self._image] if self._image is not None else []) + list(self._more_images)
        ):
            raise ValueError(
                "several engines in one pipeline cannot use image buckets (each engine would batch "
                "its own shapes)"
            )
        E = _routing.Engine
        route = self._route()
        th = self._lane_threads(sum(b.engine is E.IMAGE for b in route.branches))
        video_th = self._lane_threads(1 + len(self._more_videos))
        feed = _forebay.JoinFeed(len(route.branches))
        members: list[Any] = []
        batch_ofs: list[Callable[[Any], Batch]] = []
        names: list[str] = []
        for (name, sub), b in zip(self._lane_subs(), route.branches):
            of: Callable[[Any], tuple[Any, ...]]
            if b.engine is E.IMAGE:
                lane, of = _checked(replace(sub, _threads=th))._image_lane(lanes, feed=feed)
            elif b.engine is E.VIDEO:
                lane, of = _checked(replace(sub, _threads=video_th))._video_lane(lanes, feed=feed)
            elif b.engine is E.AUDIO:
                lane, of = _checked(sub)._audio_lane(lanes, feed=feed)
            elif b.engine is E.TENSOR:
                lane, of = _checked(sub)._tensor_lane(lanes, feed=feed)
            elif b.engine is E.BOXES and sub._patches is not None:
                lane, of = _checked(sub)._patch_lane(lanes, feed=feed)
            elif b.engine is E.BOXES:
                from forebay._windows import window_lane

                lane, of = window_lane(_checked(sub), lanes, feed=feed)
            else:
                lane, of = decode_lane(_checked(sub), lanes, feed=feed)
            batch_ofs.append(functools.partial(_batch_part, of))
            members.append(lane)
            names.append(name)
        join = _forebay.Join(
            members, names, on_failure=self._engine_policy(), sets=self._drawn_sets()
        )
        if todo is not None:
            self._state["stats"]["join"] = join
            self._deliver(join, todo)
        shared = {
            Meta.ROW.value,
            Meta.POSITION.value,
            Meta.EPOCH.value,
            Meta.DRAW.value,
            "_valid",
            _ZEROED,
        }
        cameras = [b.engine is E.VIDEO for b in route.branches]
        per_unit = any(cameras) and self._unit_attributes() is not None
        lists = _list_gather(self, by_unit=per_unit)
        lib = self._lib
        try:
            while True:
                step, parts, failures, _, zeroed, made, draws = join.next()
                t0 = _trace.start()
                merged: Batch = {}
                for name, part, batch_of, camera in zip(names, parts, batch_ofs, cameras):
                    for k, v in batch_of(part).items():
                        # Each camera's clip and its frames, crops and audio.
                        if camera and k in _CAMERA_OWN:
                            merged[name if k == VideoKey.VIDEO.value else camera_key(name, k)] = v
                        elif k not in merged:
                            merged[k] = v
                        elif not camera and k not in shared and k != Meta.FAILURES.value:
                            merged[_copy_key(name, k)] = v
                merged.update({k: lib.wrap(t) for k, t in made})
                if draws is not None:
                    merged[Meta.DRAW.value] = np.frombuffer(draws, np.int64)
                merged[Meta.FAILURES.value] = failures
                # The join decides, not a member.
                merged.pop(_ZEROED, None)
                if zeroed:
                    merged[_ZEROED] = zeroed
                if lists is not None:
                    at = merged[VideoKey.UNIT.value] if per_unit else merged[Meta.ROW.value]
                    got = _gathered(lists, np.asarray(at, np.int64), merged.get("_valid"))
                    merged.update({k: lib.device(v) for k, v in got.items()})
                _trace.end("python.join.merge", t0)
                self._propose(step + 1)
                yield step, merged
        finally:
            join.close()

    def _iter_audio(self, lanes: list[_Lane]) -> _Gen:
        """The audio engine's batches."""
        lane, batch_of = self._audio_lane(lanes)
        while True:
            step, batch = _trace.next_batch(lane, batch_of)
            self._propose(step + 1)
            yield step, batch

    def _audio_lane(
        self, lanes: list[_Lane], feed: _forebay.JoinFeed | None = None
    ) -> tuple[Any, Callable[[Any], tuple[int, Batch]]]:
        """The audio engine and its batches: `of(engine.next())` is `(step, batch)`.

        `feed`: the engine is one source of a join, which takes its rows from the shared feed and
        reports its failed clips to the join."""
        lib = self._lib
        au = self._audio
        assert au is not None
        args, kw = self._audio_args()
        lane = _forebay.AudioLane(
            *args,
            **kw,
            fields=_lane_fields(self),
            on_failure=self._engine_policy(),
            failure_log=self._log_as(au.blob),
            report_failures=feed is not None,
            feed=feed,
        )
        lanes.append(lane)

        def of(got: Any) -> tuple[int, Batch]:
            (
                step,
                audio,
                (len_b, start_b),
                row_b,
                pos_b,
                bucket,
                failures,
                epoch_b,
                valid,
                field_ts,
                (replaced, zeroed),
            ) = got
            a = lib.wrap(audio)
            starts = np.frombuffer(start_b, np.int64)
            if au.channels == 1:
                # [B, 1, S] -> [B, S]; forebay's tensors (to_dlpack / to_numpy) reshape, not index.
                own = isinstance(a, (_forebay.GpuTensor, _forebay.HostTensor))
                a = a.reinterpret(a.dtype, [a.shape[0], a.shape[-1]]) if own else a[:, 0]
            batch = {
                AudioKey.AUDIO.value: a,
                AudioKey.LENGTH.value: lib.host(np.frombuffer(len_b, np.int64)),
                AudioKey.START.value: lib.host(starts / au.rate),
                AudioKey.START_SAMPLE.value: lib.host(starts),
                Meta.ROW.value: np.frombuffer(row_b, np.int64),
                Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64),
                AudioKey.BUCKET.value: bucket,
                Meta.FAILURES.value: failures,
                AudioKey.REPLACED.value: replaced,
                "_valid": valid,
                **{n: lib.column(t) for n, t in field_ts},
            }
            if zeroed:
                batch[_ZEROED] = zeroed
            return step, batch

        return lane, of

    def _iter_tensors(self, lanes: list[_Lane], todo: _Ahead | None = None) -> _Gen:
        """The tensor engine's batches, after the stages of `todo` on its delivery thread."""
        lane, batch_of = self._tensor_lane(lanes)
        if todo is not None:
            self._deliver(lane, todo)
        while True:
            step, batch = _trace.next_batch(lane, batch_of)
            self._propose(step + 1)
            yield step, batch

    def _tensor_lane(
        self,
        lanes: list[_Lane],
        feed: _forebay.JoinFeed | None = None,
        media: _forebay.MediaFeed | None = None,
    ) -> tuple[Any, Callable[[Any], _Step]]:
        """The tensor engine (appended to `engines`) and the function making batches of `next()`.

        `feed`: the engine takes its groups from a native join's shared feed and reports its
        failures to that join. `media`: the engine takes a media plan's steps, each of its key's
        batch size and tensor shapes."""
        import numpy as np

        lib = self._lib
        args, kw = self._tensor_args()
        lane_fields = _lane_fields(self)
        if media is not None and self._shapes:
            kw["shapes"] = [[list(sh) for sh in key] for key in self._shapes]
        lane = _forebay.TensorLane(
            *args,
            **kw,
            fields=lane_fields,
            on_failure=self._engine_policy(),
            failure_log=self._log_as(self._tensors[0][0]),
            report_failures=feed is not None,
            feed=feed,
            media=media,
            sets=self._drawn_sets(),
        )
        lanes.append(lane)

        def batch_of(got: Any) -> _Step:
            (
                step,
                tensors,
                row_b,
                pos_b,
                failures,
                epoch_b,
                valid,
                field_ts,
                len_bs,
                (_, zeroed),
                draws,
            ) = got
            rows = np.frombuffer(row_b, np.int64)
            batch = {name: lib.wrap(t) for name, t in tensors}
            batch.update(
                {
                    Meta.ROW.value: rows,
                    Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                    Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64),
                    Meta.FAILURES.value: failures,
                    "_valid": valid,
                }
            )
            if lane_fields:
                batch.update({n: lib.column(t) for n, t in field_ts})
            if draws is not None:
                batch[Meta.DRAW.value] = np.frombuffer(draws, np.int64)
            for (name, _dt, _shape, ragged, _dec), len_b in zip(self._tensors, len_bs):
                if ragged:
                    batch[length_of(name)] = lib.host(np.frombuffer(len_b, np.int64))
            if zeroed:
                batch[_ZEROED] = zeroed
            return step, batch

        return lane, batch_of

    def _positional(self) -> bool:
        """Whether the plan is positional: position `p` is in step `p // global_batch_size`."""
        pl = self._planner()
        return isinstance(pl, _forebay.TokenPlanner) or pl.row_positions(0, []) is not None

    def _check_token_plan(self) -> None:
        """Raise on plan settings a token pipeline does not take.

        Raises:
            ValueError: The plan has a window, a rule, `where`, an order, an epoch size, `Runs`, or
                draws other than `Draws.PER_USE`."""
        p = self.plan
        off = [
            n
            for n, on in (
                ("shuffle=StorageWindow", p._window is not None),
                ("batching", p._rule is not None),
                ("where", p.where is not None),
                ("order", p.order is not None),
                ("epoch_size", p.epoch_size is not None),
                ("draws", p.draws is not Draws.PER_USE),
                ("shuffle=Runs", isinstance(p.shuffle, Runs)),
            )
            if on
        ]
        if off:
            raise ValueError(
                "forebay: TokenWindows plans windows of token streams: "
                f"Plan({', '.join(off)}) does not apply (order them with shuffle=Shuffle.GLOBAL, "
                "Blocks or Shuffle.NONE)"
            )
        if p.weights is not None and not (
            (isinstance(p.weights, Mixture) and p.weights.proportion is not None)
            or isinstance(p.weights, Schedule)
        ):
            raise ValueError(
                "forebay: Tokens blends sources with Plan(weights=forebay.Mixture(attr, "
                "proportion={...})), or a forebay.Schedule of them"
            )

    def _token_sources(self) -> tuple[NDArray, list[float]]:
        """Each row's source code (0 .. k) and each source's weight, from `Plan(weights=Mixture())`.

        A row `Plan(rows=)` leaves out has the code `_UNSELECTED`: the engine builds the streams
        without it.

        Raises:
            ValueError: A source of the mixture has no selected rows."""
        cached = self._state.get("_token_sources")
        if cached is not None:
            return cast("tuple[NDArray, list[float]]", cached)
        from forebay.spec import _code_of, _groups

        p = self.plan
        n = len(cast(Dataset, p.dataset))
        selected = None if p.rows is None else _working.selection(p.rows, n)
        if selected is not None and not selected.any():
            raise ValueError("forebay: Tokens: Plan(rows=) selects no rows")
        phases: list[tuple[int, list[float]]] = []
        if p.weights is None:
            out: tuple[NDArray, list[float]] = (np.zeros(n, np.uint32), [1.0])
        else:
            mixes = (
                list(p.weights.phases.items())
                if isinstance(p.weights, Schedule)
                else [(0, cast(Mixture, p.weights))]
            )
            mix = mixes[0][1]
            assert mix.proportion is not None
            attrs = self._attributes()
            g, _, _ = _groups(attrs, mix.attr)
            if g is None:
                raise ValueError("Mixture over tags is ambiguous: mix over a category")
            uniq, codes = np.unique(np.asarray(g), return_inverse=True)
            codes = codes.astype(np.uint32)
            if selected is not None:
                empty = [str(uniq[i]) for i in range(len(uniq)) if not selected[codes == i].any()]
                if empty:
                    raise ValueError(
                        f"forebay: Tokens: Plan(rows=) selects no rows of {mix.attr} {empty}: "
                        "select rows of every source, or index without them"
                    )
            # Natural shares: each source's windows (even weights read only the manifest).
            listed = (
                codes
                if selected is None
                else np.where(selected, codes, _UNSELECTED).astype(np.uint32)
            )
            args, kw = self._token_args((listed, [1.0] * len(uniq)))
            kw.pop("device", None)
            # The windows per source do not depend on the order.
            kw.pop("shuffle_documents", None)
            windows = np.asarray(_forebay.TokenPlanner(*args, **kw).sources()["windows"], float)

            def shares(m: Mixture) -> list[float]:
                assert m.proportion is not None
                named = {
                    int(np.searchsorted(uniq, _code_of(attrs, m.attr, k))): float(v)
                    for k, v in m.proportion.items()
                }
                if any(not v >= 0 for v in named.values()):
                    raise ValueError("Mixture(proportion=): shares must be non-negative")
                total_named = sum(named.values())
                scale = 1.0 / total_named if total_named > 1 else 1.0
                rest = [i for i in range(len(uniq)) if i not in named]
                left = max(0.0, 1.0 - total_named * scale)
                if not rest and left > 0:
                    scale = 1.0 / total_named
                w = [named.get(i, 0.0) * scale for i in range(len(uniq))]
                natural = float(windows[rest].sum()) if rest else 0.0
                for i in rest:
                    w[i] = left * float(windows[i]) / natural if natural else 0.0
                keep = [x > 0 for x in w]
                if not all(keep):
                    raise ValueError(
                        "Mixture(proportion=): every source needs a positive share (zero for "
                        f"{[str(uniq[i]) for i, k in enumerate(keep) if not k]}); index without "
                        "them instead"
                    )
                return w

            out = (codes, shares(mix))
            phases = [(step, shares(m)) for step, m in mixes[1:]]
        if selected is not None:
            out = (np.where(selected, out[0], _UNSELECTED).astype(np.uint32), out[1])
        self._state["_token_sources"] = out
        self._state["_token_phases"] = phases
        return out

    def _token_args(
        self, sources: tuple[NDArray, list[float]] | None = None
    ) -> tuple[tuple[str, int, int, NDArray, list[float]], _LaneKw]:
        """TokenLane / TokenPlanner arguments of this pipeline."""
        from forebay.kinds import _kinds_of

        tk, p = self._tokens, self.plan
        assert tk is not None
        codes, weights = self._token_sources() if sources is None else sources
        kinds = _kinds_of(p.dataset)
        kind = kinds.get(tk.column)
        if kind is None or kind.dtype not in (DType.UINT16, DType.UINT32, DType.INT32):
            raise ValueError(
                f"forebay: Tokens: column {tk.column!r} is not token ids (index the corpus with "
                "forebay.index.tokens)"
            )
        sh = p.shuffle
        # A pool of every chunk.
        whole_epoch = (1 << 64) - 1
        if isinstance(sh, Blocks):
            chunk, pool, ordered = int(sh.block), int(sh.mix or 64), False
        elif tk.packing is not None:
            # GLOBAL and NONE pack the whole epoch, a document per read.
            chunk, pool, ordered = 1, whole_epoch, sh is Shuffle.NONE
        elif sh is Shuffle.NONE:
            chunk, pool, ordered = 0, 1, True
        else:
            chunk, pool, ordered = 1, 1, False
        kw: _LaneKw = dict(
            token_bytes=2 if kind.dtype is DType.UINT16 else 4,
            chunk=chunk,
            pool=pool,
            seed=p.seed,
            ordered=ordered,
            start_step=self._start_step,
            dp_size=p.world_size,
            dp_rank=p.rank,
            device=self._device,
            max_batches_out=self._max_batches_out,
            lookahead=self._lookahead,
            io_limit=max(self._io_limit, 32),
            endpoint=p.dataset.endpoint,
            region=p.dataset.region,
            manifest=self._manifest,
            column=tk.column,
            last=p._last.value,
        )
        if sources is None and p.weights is not None:
            from forebay.spec import mixture_parts

            # (the blend's later phases and spread, which a source count of its own leaves out)
            mixture = mixture_parts(p.weights)
            assert mixture is not None
            kw["phases"] = self._state.get("_token_phases", [])
            kw["spread"] = mixture.spread.value
        if self._tuning is not None:
            kw["tuning"] = self._tuning.as_kw()
        docs, fim = tk.documents, tk.fim
        eos = next(
            (e for e in (docs.eos if docs else None, fim.eos if fim else None) if e is not None),
            None,
        )
        if eos is not None:
            kw["eos"] = int(eos)
        if docs is not None:
            kw.update(
                cu_seqlens=docs.cu_seqlens,
                segment_ids=docs.segment_ids,
                position_ids=docs.position_ids,
            )
        if tk.loss_mask:
            kw["loss_mask"] = True
        if tk.dtype is DType.INT32:
            kw["int64"] = False
        if tk.document_order is DocumentOrder.SHUFFLED:
            kw["shuffle_documents"] = True
        if tk.packing is not None:
            if not any(c in kinds for c in ("doc_lengths", "doc_ends")):
                raise ValueError(
                    "forebay: DocumentPacking needs a document index: index Megatron .bin/.idx or "
                    "datatrove .ds files, or tokenize with forebay.ingest.tokenize"
                )
            kw["packing"] = int(tk.packing.pad_id)
        if fim is not None:
            kw["fim"] = (
                float(fim.rate),
                float(fim.spm_rate),
                int(fim.prefix_id),
                int(fim.middle_id),
                int(fim.suffix_id),
            )
        return (p.dataset._root, p.local_batch_size, tk.seq_len, codes, weights), kw

    def _iter_tokens(self, lanes: list[_Lane], todo: _Ahead | None = None) -> _Gen:
        lib = self._lib
        tk = self._tokens
        assert tk is not None
        args, kw = self._token_args()
        lane = _forebay.TokenLane(
            *args,
            **kw,
            plan=self._shared_token_plan(),
            on_failure=self._engine_policy(),
            failure_log=self._log_as(tk.column),
        )
        lanes.append(lane)
        if todo is not None:
            lane.deliver(todo.depth)
        if "_planner" not in self._state:
            self._state["_planner"] = self._planner()
        planner = self._state["_planner"]
        local = self.plan.local_batch_size
        supervised = self._state.get("_supervised")
        n_sources = len(args[4])
        while True:
            (
                step,
                tokens,
                pos_b,
                src_b,
                win_b,
                ep_b,
                row_b,
                (cu, max_seqlen, segments, position_ids, loss_mask, supervised_b),
                failures,
                zeroed,
            ) = lane.next()
            t0 = _trace.start()
            positions = np.frombuffer(pos_b, np.int64)
            # A Last.PARTIAL epoch's last step: its real samples are a prefix, the rest padding.
            n = int(planner.valid(step))
            per_sample: dict[str, Any] = {
                TokenKey.TOKENS.value: lib.wrap(tokens),
                Meta.POSITION.value: positions,
                Meta.EPOCH.value: np.asarray(planner.epochs_of(positions.tolist()), np.int64),
                Meta.ROW.value: np.frombuffer(row_b, np.int64),
                TokenKey.SOURCE.value: np.frombuffer(src_b, np.int64),
                TokenKey.WINDOW.value: np.frombuffer(win_b, np.int64),
                TokenKey.SOURCE_EPOCH.value: np.frombuffer(ep_b, np.int64),
            }
            for k, t in (
                (TokenKey.LOSS_MASK, loss_mask),
                (TokenKey.SEGMENT_IDS, segments),
                (TokenKey.POSITION_IDS, position_ids),
            ):
                if t is not None:
                    per_sample[k.value] = lib.wrap(t)
            if supervised is not None:
                src = per_sample[TokenKey.SOURCE.value][:n]
                counted = np.frombuffer(supervised_b, np.int64)[:n]
                supervised.append(
                    (
                        np.bincount(src, weights=counted, minlength=n_sources),
                        np.bincount(src, minlength=n_sources) * tk.seq_len,
                    )
                )
            batch = _narrow(per_sample, n, local) if n < local else per_sample
            if cu is not None:
                batch[TokenKey.CU_SEQLENS.value] = lib.wrap(cu)
                batch[TokenKey.MAX_SEQLEN.value] = int(max_seqlen)
            batch[Meta.FAILURES.value] = failures
            batch["_valid"] = n
            if zeroed:
                batch[_ZEROED] = zeroed
            _trace.end("python.batch", t0)
            self._propose(step + 1)
            yield step, batch

    def _iter_video(self, lanes: list[_Lane]) -> _Gen:
        """The video engine's batches."""
        lane, batch_of = self._video_lane(lanes)
        while True:
            step, batch = _trace.next_batch(lane, batch_of)
            self._propose(step + 1)
            yield step, batch

    def _video_lane(
        self,
        lanes: list[_Lane],
        feed: _forebay.JoinFeed | None = None,
        media: _forebay.MediaFeed | None = None,
    ) -> tuple[Any, Callable[[Any], _Step]]:
        """The video engine and its batches: `of(engine.next())` is `(step, batch)`.

        `feed`: the engine is one camera of a join, which takes its clips from the shared feed and
        reports its failed clips to the join."""
        lib = self._lib
        vd = self._video
        assert vd is not None
        if self._device is not None and vd.decode is VideoDecode.AUTO:
            from forebay.capabilities import nvdec_load_error

            why = nvdec_load_error()
            if why is not None:
                warnings.warn(
                    f"forebay: video is decoded on the CPU only: {why}. In a container, NVDEC "
                    "needs the driver capability `video` "
                    "(NVIDIA_DRIVER_CAPABILITIES=compute,utility,video). "
                    "forebay.Video(decode=forebay.VideoDecode.CPU) chooses the CPU without "
                    "this warning",
                    stacklevel=2,
                )
        args, kw = self._video_args()
        per_unit = self._unit_attributes() is not None
        lane_fields = _lane_fields(self, by_unit=per_unit)
        lane = _forebay.VideoLane(
            *args,
            **kw,
            fields=lane_fields,
            fields_by_unit=per_unit,
            on_failure=self._engine_policy(),
            failure_log=self._log_as(vd.column),
            report_failures=feed is not None,
            feed=feed,
            media=media,
        )
        lanes.append(lane)

        def of(got: Any) -> _Step:
            step, frames, audio, row_b, pos_b, start_b, meta, field_ts = got
            (
                failures,
                (replaced, zeroed),
                bucket,
                short,
                frame_b,
                crop_b,
                unit_b,
                feats,
                epoch_b,
                valid,
            ) = meta
            rows = np.frombuffer(row_b, np.int64)
            units = np.frombuffer(unit_b, np.int64)
            batch = {
                VideoKey.VIDEO.value: lib.wrap(frames),
                **({VideoKey.AUDIO.value: lib.wrap(audio)} if audio is not None else {}),
                Meta.ROW.value: rows,
                Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64),
                VideoKey.START.value: np.frombuffer(start_b, np.float64),
                Meta.FAILURES.value: failures,
                VideoKey.REPLACED.value: replaced,
                VideoKey.BUCKET.value: bucket,
                VideoKey.SHORT.value: short,
                VideoKey.FRAME.value: lib.host(
                    np.frombuffer(frame_b, np.int64).reshape(len(rows), -1)
                ),
                VideoKey.CROP.value: lib.host(np.frombuffer(crop_b, np.float32).reshape(-1, 4)),
                VideoKey.UNIT.value: units,
                "_valid": valid,
            }
            for (name, rate, _s, _d, shape), (t, n) in zip(vd.feats, feats):
                ft = lib.wrap(t)
                # A whole item of shape (n,): [B, n], not [B, n, 1].
                if rate is None and len(shape) == 1:
                    ft = ft.reshape(len(rows), shape[0])
                batch[name] = ft
                batch[length_of(name)] = lib.host(np.frombuffer(n, np.int64))
            if lane_fields:
                batch.update({n: lib.column(t) for n, t in field_ts})
            if zeroed:
                batch[_ZEROED] = zeroed
            return step, batch

        return lane, of

    def _tensor_codecs(self, columns: Iterable[str]) -> dict[str, Codec]:
        """How each column is stored: `Codec.FBZC` for a compressed tensor, else `Codec.RAW`."""
        from forebay.kinds import _kinds_of

        ks = _kinds_of(self.plan.dataset)
        return {
            c: Codec.FBZC if c in ks and ks[c].codec is Codec.FBZC else Codec.RAW for c in columns
        }

    def _tensor_args(
        self,
    ) -> tuple[tuple[str, int, list[tuple[str, str, list[int], bool, str, bool]]], _LaneKw]:
        """TensorLane / TensorPlanner arguments of this pipeline."""
        p = self.plan
        kw: _LaneKw = dict(
            seed=p.seed,
            start_step=self._start_step,
            dp_size=p.world_size,
            dp_rank=p.rank,
            shuffle=p.shuffle.value,
            device=self._device,
            max_batches_out=self._max_batches_out,
            io_limit=max(self._io_limit, 32),
            endpoint=p.dataset.endpoint,
            region=p.dataset.region,
        )
        kw.update(self._spec_kw())
        codecs = self._tensor_codecs(t[0] for t in self._tensors)
        gpu = {
            n: self._gpu_decompress(dec, "Tensor(decompress=)")
            for n, _, _, _, dec in self._tensors
            if codecs[n] is Codec.FBZC
        }
        kw.update(
            threads=self._worker_threads(), nvcomp_lib=_nvcomp_path() if any(gpu.values()) else None
        )
        return (
            p.dataset._root,
            self._slots(),
            [
                (n, d.value, s, r, codecs[n].value, gpu.get(n, False))
                for n, d, s, r, _ in self._tensors
            ],
        ), kw

    def _gpu_decompress(self, decompress: On, what: str) -> bool:
        """Whether a compressed column decompresses on the GPU, from its `decompress` option."""
        if decompress is On.CPU:
            return False
        if self._device is None:
            if decompress is On.GPU:
                raise RuntimeError(
                    f"forebay: {what} GPU needs a CUDA device, and this pipeline runs on the CPU "
                    "(to_numpy(), to_torch('cpu'), or no to_*() call): use On.CPU "
                    "/ AUTO or pick a GPU with to_torch('cuda')"
                )
            return False
        if _nvcomp_path() is None:
            if decompress is On.GPU:
                raise ImportError(
                    f"{what[:-1]}forebay.On.GPU) needs nvCOMP: pip install "
                    "nvidia-libnvcomp-cu13 (CUDA 13) or nvidia-libnvcomp-cu12"
                )
            return False
        return True

    def _audio_args(self) -> tuple[tuple[str, int], _LaneKw]:
        """AudioLane / AudioPlanner arguments of this pipeline."""
        p, au = self.plan, self._audio
        assert au is not None
        kw: _LaneKw = dict(
            rate=au.rate,
            channels=au.channels,
            max_seconds=au.max_seconds,
            window=au.window,
            bucket_edges=None if au.buckets is None else list(au.buckets),
            blob=au.blob,
            seed=p.seed,
            start_step=self._start_step,
            dp_size=p.world_size,
            dp_rank=p.rank,
            shuffle=p.shuffle.value,
            threads=self._worker_threads(),
            lookahead=self._lookahead,
            device=self._device,
            max_batches_out=self._max_batches_out,
            io_limit=self._io_limit,
            endpoint=p.dataset.endpoint,
            region=p.dataset.region,
        )
        if au.budget is not None:
            b = au.budget
            kw["budget"] = (
                float(b.seconds),
                [float(x) for x in (b.bucket_seconds or ())],
                None if b.quadratic is None else float(b.quadratic),
                p._last is Last.PARTIAL,
                bool(b.padded),
            )
        kw.update(self._spec_kw())
        if self._tuning is not None:
            kw.update(self._tuning._engine_kw("audio"))
        return (p.dataset._root, p.local_batch_size), kw

    def _video_args(self) -> tuple[tuple[str, int, int], _LaneKw]:
        """VideoLane / VideoPlanner arguments of this pipeline."""
        vd, p = self._video, self.plan
        assert vd is not None
        # No to_*() call: the stored size, checked here.
        vd = self._resolved_video(vd)
        decode, sessions, cpu_threads = self._video_decode(vd)
        kw: _LaneKw = dict(
            stride=vd.stride,
            fps=vd.fps,
            size=vd.size,
            seed=p.seed,
            offsets=None if vd.offsets is None else list(vd.offsets),
            spread=vd.spread,
            whole=vd.whole,
            start_step=self._start_step,
            dp_size=p.world_size,
            dp_rank=p.rank,
            shuffle=p.shuffle.value,
            sessions=sessions,
            device=self._device,
            max_batches_out=self._max_batches_out,
            io_limit=self._io_limit,
            endpoint=p.dataset.endpoint,
            # Video lookahead counts clips; hybrid CPU workers need >= 16 batches in flight.
            lookahead=max(
                32,
                (max(self._lookahead, 16) if decode is VideoDecode.HYBRID else self._lookahead)
                * p.local_batch_size,
            ),
            region=p.dataset.region,
            manifest=vd.manifest,
            audio_rate=vd.audio_rate,
            audio_channels=vd.audio_channels,
            audio_seconds=vd.audio_seconds,
            feats=self._feats_arg(vd),
            source=p.dataset.kind.value,
            align=vd.align.value,
            short=vd.short.value,
            segments=self._units._args() if isinstance(self._units, _Segments) else None,
            table=self._unit_table(),
            weights=None
            if p.weights is None or isinstance(p.weights, Term)
            else [float(w) for w in p.weights],
            buckets=None if vd.buckets is None else list(vd.buckets),
            sample_buckets=None if vd.sample_buckets is None else list(vd.sample_buckets),
            cpu_decoders=cpu_threads,
            crops=(
                self._unit_boxes()
                if vd.crop is _VideoCrop.UNITS
                else None
                if vd.crop is None
                else [tuple(map(float, b)) for b in vd.crop]
            ),
            crops_per_unit=vd.crop is _VideoCrop.UNITS,
            crop_jitter=vd.crop_jitter,
            fit=vd.fit.value,
            pad=vd.pad,
            blob=vd.column,
            clock=vd.clock,
            unit_clamp=(
                list(map(tuple, self._units.clamp))
                if isinstance(self._units, _UnitTable) and self._units.clamp is not None
                else None
            ),
        )
        spec = self._spec_kw()
        if "weights" in spec:
            spec["weights"] = [float(x) for x in spec["weights"]]
        kw.update(spec)
        if self._tuning is not None:
            kw.update(self._tuning._engine_kw("video"))
        return (p.dataset._root, p.local_batch_size, vd.frames), kw

    def _feats_arg(self, vd: _Video) -> list[tuple[str, float | None, int, str, list[int]]]:
        """The video engine's tensor columns (column, rate or None, rows/clip, dtype, row shape)."""
        out: list[tuple[str, float | None, int, str, list[int]]] = []
        codecs = self._tensor_codecs(f[0] for f in vd.feats)
        for name, rate, seconds, dtype, shape in vd.feats:
            if codecs[name] is not Codec.RAW:
                raise ValueError(
                    f"Tensor after .video(): column {name!r} is stored compressed "
                    f"({codecs[name].value}); tensors attached to video clips must be stored raw "
                    "(forebay.writer.Tensor(codec=forebay.Codec.RAW))"
                )
            # The whole item: its first dimension is its rows.
            if rate is None:
                out.append((name, None, shape[0], dtype.value, list(shape[1:]) or [1]))
                continue
            secs = seconds if seconds is not None else vd.frames / float(vd.fps or 1.0)
            out.append((name, rate, max(1, round(secs * rate)), dtype.value, list(shape) or [1]))
        return out

    def _video_decode(self, vd: _Video) -> tuple[VideoDecode, int, int]:
        """Return (decoder, NVDEC sessions, CPU decode threads) of a video engine.

        `vd.decode` with AUTO resolved for the pipeline's device (HYBRID on a CUDA device, CPU on
        the CPU and where NVDEC's library does not load); the sessions and CPU decoders from
        `Tuning.video` (`sessions`, default one per NVDEC engine and at least 3; `cpu_decoders`),
        the decoders defaulting to 0 with NVDEC, with CPU decoding to the pipeline's worker threads
        (K400 320p -> 16 x 224^2, 12 threads, 6 / 12 decoders: 325 / 495 clips/s delivered to the
        CPU, 540 / 775 to the GPU), and in hybrid decode to half the cores (the NVDEC sessions'
        parsing and feeding needs some of them)."""
        decode = vd.decode
        if decode is VideoDecode.AUTO:
            from forebay.capabilities import nvdec_load_error

            on_cpu = self._device is None or nvdec_load_error() is not None
            decode = VideoDecode.CPU if on_cpu else VideoDecode.HYBRID
        tv = self._tuning.video if self._tuning is not None else None
        sessions = (
            tv.sessions if tv is not None and tv.sessions is not None else self._default_sessions()
        )
        if decode is VideoDecode.NVDEC:
            threads = 0
        elif tv is not None and tv.cpu_decoders is not None:
            threads = tv.cpu_decoders
        else:
            threads = (
                self._worker_threads()
                if decode is VideoDecode.CPU
                else max(1, self._process_cores() // 2)
            )
        return decode, 0 if decode is VideoDecode.CPU else sessions, threads

    def _default_sessions(self) -> int:
        """Return the NVDEC sessions per video engine: one per engine of the device, and at least 3.

        One engine is busy at 3; an A100's five engines measured 181 / 249 / 277 clips/s at 3 / 5 /
        8 sessions."""
        if self._device is None:
            return 3
        from forebay.capabilities import device_nvdec_engines

        return max(3, device_nvdec_engines(self._device))

    def _unit_table(self) -> tuple[list[int], list[float], list[float]] | None:
        """(video rows, starts, ends) of an explicit or annotation unit table, else None."""
        u = self._units
        if isinstance(u, _UnitTable):
            return list(u.video), list(u.start), list(u.end)
        ua = self._unit_attributes()
        if ua is None:
            return None
        return ua.row.tolist(), ua.start.tolist(), ua.end.tolist()

    def _unit_boxes(self) -> list[tuple[float, float, float, float]]:
        u = self._units
        if not isinstance(u, _UnitTable) or u.box is None:
            raise ValueError("crop=forebay.VideoCrop.UNITS needs a _UnitTable with box=")
        return list(u.box)

    def _image_pool_kw(self) -> _LaneKw:
        """The image engine's GPU decoded pool size (window plans only).

        `Tuning.image.gpu_pool_mb`, and each row's (width, height) from the dataset's attributes
        when it has them: the pool then evicts by next use, and plan_view models its hits (none
        without them)."""
        im = self._image
        # (the pool holds 8-bit RGB: a mask is decoded every time)
        if self.plan._window is None or (im is not None and im.mask and im.pixels != Pixels()):
            return {}
        mb = (self._tuning.image.gpu_pool_mb or 0) if self._tuning is not None else 0
        if not mb:
            return {}
        kw = {"gpu_pool_mb": int(mb)}
        if self._image is not None and not self._image.clips:
            if "_pool_sizes" not in self._state:
                try:
                    a = self._attributes()
                    names = _forebay.size_columns(self._image.column, list(a.keys()))
                    self._state["_pool_sizes"] = (
                        None
                        if names is None
                        else [(int(x), int(y)) for x, y in zip(a[names[0]], a[names[1]])]
                    )
                except ValueError:
                    self._state["_pool_sizes"] = None
            if self._state["_pool_sizes"] is not None:
                kw["pool_sizes"] = self._state["_pool_sizes"]
        return kw

    def _points(self, at: Point) -> NDArray:
        """Each row's point, as x, y, x, y, ...

        Raises:
            ValueError: A column is not one number per row."""
        attrs = self._attributes()
        for c in (at.x, at.y):
            if c not in attrs or attrs.kinds.get(c) is not _options.AttrKind.NUMERIC:
                raise ValueError(f"forebay.{at}: {c!r} is not a numeric column of the dataset")
        xy = np.stack([np.asarray(attrs[c], np.float32) for c in (at.x, at.y)], 1)
        if not np.isfinite(xy).all():
            raise ValueError(f"forebay.{at}: a row has no point (NaN)")
        return np.ascontiguousarray(xy.reshape(-1))

    def _item_crops(
        self,
        lane: _forebay.ImageLane,
        size: tuple[int, int],
        rows: I64,
        draws: I64,
        lib: Library,
        drawn: NDArray,
        flipped: bytes,
        output: int = 0,
    ) -> tuple[Array, Array | None]:
        """The (crop, flip) of an image batch's items as their decodes drew them.

        crop [B, 4] source x, y, w, h; flip [B], for map stages moving annotations with the image
        (forebay.geometric.crop_points, Pipeline.transform's targets). The engine reports them,
        for the engine's output `output`, replayed from each image's size as its decode read it
        (`drawn`, `flipped`); for images it did not read, an annotation set that defines `width`
        and `height` replays the draws from those; otherwise NaN crops and no flips."""
        import numpy as np

        if flipped and not np.isnan(drawn).any():
            return lib.host(drawn.copy()), lib.host(np.frombuffer(flipped, np.uint8).astype(bool))
        im = self._image if output == 0 else None
        wh = None if im is not None and im.at is not None else self._annotated_sizes()
        if wh is not None:
            cb, fl = lane.item_crops(size, wh[0][rows], wh[1][rows], draws, output)
            return (
                lib.host(np.frombuffer(cb, np.float32).reshape(-1, 4).copy()),
                lib.host(np.frombuffer(fl, np.uint8).astype(bool)),
            )
        if flipped:
            return lib.host(drawn.copy()), lib.host(np.frombuffer(flipped, np.uint8).astype(bool))
        return lib.host(np.full((len(rows), 4), np.nan, np.float32)), None

    def _annotated_sizes(self) -> tuple[NDArray, NDArray] | None:
        """Each row's image width and height in an annotation set, if one defines them."""
        if "_wh" not in self._state:
            from forebay.annotations import set_sizes

            assert self._image is not None
            self._state["_wh"] = (
                None
                if self.plan.dataset.kind is SourceKind.PACK
                else set_sizes(self.plan.dataset, self._image.column)
            )
        wh: tuple[NDArray, NDArray] | None = self._state["_wh"]
        return wh

    def _stage_pool(self) -> CpuPool:
        """The worker pool of this CPU pipeline's built-in stages.

        It has `Tuning.stages.threads` threads, else one per core.

        One per pipeline (made on first use), so the knob holds and pipelines in one process do not
        share workers."""
        n = (
            self._process_cores()
            if self._tuning is None or self._tuning.stages.threads is None
            else int(self._tuning.stages.threads)
        )
        pool = self._state.get("_stage_pool")
        if pool is None or pool.threads != max(1, n):
            pool = self._state["_stage_pool"] = _forebay.CpuPool(n)
        return pool

    def _process_cores(self) -> int:
        """This process's share of the machine's cores.

        `forebay.host.cores()`, divided among the data-parallel processes that share the machine.

        A data-parallel plan (`rank` size > 1) on a GPU counts one process per visible GPU, up to
        the world size (torchrun: every rank sees every GPU of its node). Cores stated with
        `forebay.host.limits(cores=)` are already the process's share and are not divided."""
        from forebay.host import cores, stated_cores

        n, size = cores(), self.plan.world_size
        if size > 1 and stated_cores() is None and (self._device is not None or self._devices):
            gpus = getattr(_forebay, "cuda_device_count", lambda: 0)()
            if gpus > 1:
                n = max(1, n // min(size, gpus))
        return n

    def _worker_threads(self) -> int:
        """The decode / worker threads of one engine.

        The set threads (to_torch(threads=), a Tuning), else this process's share of the cores
        (`_process_cores`). (A100 box, 16 cores, rn18 input: threads 6 / 12 / 16 = 11.1k / 22.2k /
        25.2k img/s from a primed dataset, 10.7k / 18.6k / 17.6k as-is.)"""
        return self._process_cores() if self._threads is None else self._threads

    def _lane_threads(self, lanes: int) -> int:
        """Decode threads per image or video engine when `lanes` of them run at once.

        The pipeline's threads, at most
        the cores shared among the engines, at least 2 (7 AV2 cameras x 6 threads = 42 on 12 cores
        ran no faster than 2 each)."""
        if lanes <= 1:
            return self._worker_threads()

        return max(2, min(self._worker_threads(), self._process_cores() // lanes))

    def _slots(self) -> int:
        """The most rows this rank reads for one step."""
        from forebay import _sets

        p = self.plan
        return _sets.planner(self).most_rows if _sets.drawn(p) else p.local_batch_size

    def _drawn_sets(self) -> _forebay.SetPlanner | None:
        """The steps the plan's `RandomRows` or `RandomSize` draws, for the engines."""
        from forebay import _sets

        return _sets.planner(self) if _sets.drawn(self.plan) else None

    def _image_args(self, gpu: bool = True) -> tuple[tuple[str, int], _LaneKw]:
        """ImageLane / ImagePlanner arguments of this pipeline."""
        im, p = self._image, self.plan
        assert im is not None
        # No to_*() call: the stored size, checked here.
        im = self._resolved(im, plans=not gpu)
        kw: _LaneKw = dict(
            size=im.size,
            seed=p.seed,
            start_step=self._start_step,
            dp_size=p.world_size,
            dp_rank=p.rank,
            shuffle=p.shuffle.value,
            scale=im.scale,
            ratio=im.ratio,
            flip=im.flip,
            dct_scaling=im.dct_scaling,
            threads=self._worker_threads(),
            lookahead=self._lookahead,
            device=self._device,
            max_batches_out=self._max_batches_out,
            io_limit=self._io_limit,
            endpoint=p.dataset.endpoint,
            region=p.dataset.region,
            kind=p.dataset.kind.value,
            resize=self._resize(im).value,
            clip_frames=im.clips.frames if im.clips else 0,
            clip_units=im.clips._units_wire(gpu) if im.clips else None,
            clip_jitter=im.clips.jitter if im.clips else (0.0, 0.0),
            clip_extra=im.clips.extra._wire() if im.clips and im.clips.extra else None,
            staging_mb=(self._tuning.image.staging_mb or 0) if self._tuning is not None else 0,
            clip_extra_rows=list(im.clips.units.extra_row)
            if im.clips and im.clips.units.extra_row
            else None,
            format=im.format.value,
            blob=im.column,
            draw_salt=im.salt,
            more=[
                (
                    m.key,
                    m.size,
                    m.scale,
                    m.ratio,
                    m.flip,
                    m.crop_args(),
                    m.interpolation.value,
                    m.salt,
                )
                for m in map(self._resolved, self._more_images)
            ],
            **(_decompress_args(im, self._device is not None and not im.name) if gpu else {}),
            pixels=self._pixels_wire(im),
            **(
                {
                    "jpeg_decode": im.jpeg.value,
                    "jpeg_share": im.jpeg_share,
                    "nvjpeg_lib": _nvjpeg_path(),
                }
                if gpu and im.jpeg is not On.CPU
                else {}
            ),
            **(
                {"jpeg2000": im.jpeg2000.value, "nvjpeg2k_lib": _nvidia_lib("nvjpeg2k")}
                if gpu and im.jpeg2000 is not On.CPU
                else {}
            ),
            **(
                {"tiff": im.tiff.value, "nvtiff_lib": _nvidia_lib("nvtiff")}
                if gpu and im.tiff is not On.CPU
                else {}
            ),
        )
        spec = self._spec_kw()
        if spec.get("weights") is not None and im.clips:
            raise ValueError("where= / weights over rows do not apply to clip units yet")
        kw.update(spec)
        return (p.dataset._root, self._slots()), kw

    def _resize(self, im: _Image) -> On:
        """Where this pipeline's image engine resizes: `im.resize`, AUTO resolved for its device."""
        if im.resize is not On.AUTO:
            return im.resize
        return On.CPU if self._device is None else On.GPU

    def _check_cpu_image(self, im: _Image) -> None:
        """A CPU image engine: the GPU-only options raise (named), never fall back."""
        x = im.clips.extra if im.clips else None
        fbzc = im.format is ImageFormat.FBZC or (x is not None and x.codec is Codec.FBZC)
        mb = (
            (self._tuning.image.gpu_pool_mb or 0)
            if self._tuning is not None and self.plan._window is not None
            else 0
        )
        gpu_only = [
            (im.resize is On.GPU, "resize_on=forebay.On.GPU"),
            (im.jpeg is not On.CPU, f"jpeg={im.jpeg!r}"),
            (fbzc and im.decompress is On.GPU, "decompress=forebay.On.GPU"),
            (mb > 0, f"a GPU decoded pool (gpu_pool_mb={mb})"),
        ]
        for on, what in gpu_only:
            if on:
                raise RuntimeError(
                    f"forebay: Image({what}) needs a CUDA device, and this pipeline runs on the "
                    "CPU (to_numpy(), to_torch('cpu'), or no to_*() call): drop the option or pick "
                    "a "
                    "GPU with to_torch('cuda')"
                )

    def _image_buckets(self) -> I64:
        """Bucket index of every row (variable-size image batches).

        From bucket_of, else the bucket
        whose aspect ratio is nearest the image's (log scale), from width / height attributes."""
        import numpy as np

        im = self._image
        assert im is not None and im.buckets is not None
        if "_buckets" in self._state:
            buckets: I64 = self._state["_buckets"]
            return buckets
        if im.bucket_of is not None and not isinstance(im.bucket_of, str):
            b = np.asarray(im.bucket_of, np.int64)
        elif isinstance(im.bucket_of, str):
            b = np.asarray(self._attributes()[im.bucket_of], np.int64)
        else:
            attrs = self._attributes()
            names = _forebay.size_columns(im.column, list(attrs.keys()))
            if names is None:
                raise ValueError(
                    f"image buckets: the dataset records no sizes of column {im.column!r} (width / "
                    "height attributes); pass bucket_of="
                )
            ar = np.log(
                np.maximum(np.asarray(attrs[names[0]], float), 1)
                / np.maximum(np.asarray(attrs[names[1]], float), 1)
            )
            target = np.log(np.asarray([w / h for h, w in im.buckets]))
            b = np.abs(ar[:, None] - target[None, :]).argmin(1)
        if (b < 0).any() or (b >= len(im.buckets)).any():
            raise ValueError("image buckets: bucket_of has indices outside buckets")
        self._state["_buckets"] = b
        return b

    def _mixture(self, uses: NDArray, rule: str | None) -> tuple[Any, ...] | None:
        """The engines' groups of the plan's mixture.

        None when the plan has no mixture, or places its samples its own way (a window plan,
        buckets, a budget, an order). Otherwise: each unit's group (-1 for none), each unit's
        expected uses per epoch (`uses`), the later phases as (first step, each group's share),
        the spread, and the samples per block."""
        from forebay.spec import _groups, compile_weights, mixture_parts

        p = self.plan
        parts = mixture_parts(p.weights)
        if (
            parts is None
            or p._window is not None
            or rule is not None
            or p.batching is not None
            or p.order is not None
            or self._media is not None
            or (self._video is not None and self._video.buckets is not None)
        ):
            return None
        units = self._unit_attributes()
        attrs = units or self._attributes()
        codes = np.asarray(_groups(attrs, parts.attr)[0], np.int64)
        keep = None
        if p.rows is not None:
            sel = _working.selection(p.rows, self._attributes().rows)
            keep = sel[units.row] if units is not None else sel
        vid = (
            np.asarray(self._units.video, np.int64) if isinstance(self._units, _UnitTable) else None
        )
        if vid is not None:
            codes = codes[vid]
        if len(codes) != len(uses):
            raise AssertionError(f"{len(codes)} groups for {len(uses)} units")
        n = int(codes.max()) + 1 if len(codes) else 0
        live = codes >= 0
        first = np.bincount(codes[live], weights=uses[live], minlength=n)
        phases = []
        for step, term in parts.phases[1:]:
            w = compile_weights(attrs, p.where, term, keep=keep)
            if vid is not None:
                w = w[vid]
            shares = np.bincount(codes[live], weights=w[live], minlength=n)
            names = attributes(p.dataset).names.get(parts.attr) or list(range(n))
            for g in range(n):
                if (first[g] > 0) != (shares[g] > 0):
                    raise ValueError(
                        f"Schedule: {parts.attr} {names[g]!r} has a share at step 0 or at step "
                        f"{step}, and none at the other; give it a small share in both, or leave "
                        "it out of the plan with where="
                    )
            phases.append((step, shares.tolist()))
        return (codes, uses, phases, parts.spread.value, _MIX_BLOCK)

    def _spec_kw(self) -> _LaneKw:
        """Engine arguments for the plan's sampling spec (weights, window plan, rule)."""
        from forebay import _sets

        p = self.plan
        if _sets.drawn(p):
            # (the engines take their steps from the plan's `SetPlanner`)
            return {
                **({} if self._tuning is None else {"tuning": self._tuning.as_kw()}),
                **({} if p.draws is Draws.PER_USE else {"draws": p.draws.value}),
            }
        weights, rule, policy, groups = self._spec()
        uses = self._box_uses
        if not isinstance(uses, int) or uses > 1:
            # Every lane of a pipeline of patches uses each row `per_row` times per epoch.
            if not isinstance(p.dataset, Dataset):
                raise ValueError("Plan(units=forebay.Patches(...)) reads a forebay.Dataset")
            weights = (
                np.ones(len(p.dataset)) if weights is None else np.asarray(weights, np.float64)
            ) * uses
        kw: _LaneKw = {}
        if self._tuning is not None:
            kw["tuning"] = self._tuning.as_kw()
        if weights is not None:
            kw["weights"] = weights
            mixture = self._mixture(np.asarray(weights, np.float64), rule)
            if mixture is not None:
                kw["mixture"] = mixture
        # A budget's PARTIAL end is its own.
        if p._last is not Last.WRAP and not isinstance(p.batching, Budget):
            self._check_last(weights)
            kw["last"] = p._last.value
        if p.draws is not Draws.PER_USE:
            kw["draws"] = p.draws.value
        if p.order is not None:
            kw["order"] = self._order_source()
        if p._window is not None or rule is not None:
            # Rule / bucket plans without a window: StorageWindow()'s pool (the arena keeps four).
            w = p._window or StorageWindow()
            # Cap the pool at the data plus a block (a 1 GiB pool over 150 MB held 4.5 GiB).
            total = self._data_bytes()
            pool_mb = (
                w.pool_mb
                if total is None
                else max(1, min(w.pool_mb, -(-total // (1 << 20)) + w.block_mb))
            )
            kw.update(
                window_reuse=w.reuse,
                window_pool_mb=pool_mb,
                window_block_mb=w.block_mb,
                rule=rule or "none",
                rule_policy=policy,
                groups=groups,
            )
            sized = self._sized_columns()
            if sized is not None:
                kw["window_columns"] = list(sized)
            shared = self._known_window_plan() if self._joinable_rows() else None
            if shared is not None:
                kw["window_plan"] = shared
        return kw

    def _order_units(self) -> tuple[int, Attributes | UnitAttributes]:
        """(units the order indexes, their attributes) of a plan with `order=`."""
        from forebay.spec import UnitAttributes

        p = self.plan
        vd, au, im = self._video, self._audio, self._image
        if (
            (im is not None and (im.buckets or im.clips))
            or (vd is not None and (vd.buckets or vd.sample_buckets))
            or (au is not None and (au.buckets or au.budget is not None))
        ):
            raise ValueError(
                "Plan(order=) does not apply to bucketed batches or image clips (they reorder "
                "units)"
            )
        attrs = self._attributes()
        if isinstance(self._units, _UnitTable):
            v = np.asarray(self._units.video, np.int64)
            ua = UnitAttributes(
                values={k: np.asarray(attrs[k])[v] for k in attrs.keys()},
                kinds=dict(attrs.kinds),
                names=dict(attrs.names),
                row=v,
                start=np.asarray(self._units.start, float),
                end=np.asarray(self._units.end, float),
                stored={k: c[v] for k, c in attrs.stored.items()},
            )
            return len(v), ua
        units = self._unit_attributes()
        if units is not None:
            return units.rows, units
        return attrs.rows, attrs

    def _order_source(self) -> _forebay.EpochOrders:
        """The engines' view of `Plan.order` (one per pipeline): validated orders, epoch 0 made now.

        The wrapper never raises inside an engine: a failing or invalid epoch is recorded and raised
        on the consumer's thread at the next batch (`_epoch_post`), and the engine gets a valid
        stand-in meanwhile."""
        if "_order" in self._state:
            src: _forebay.EpochOrders = self._state["_order"]
            return src
        p = self.plan
        o = p.order
        assert o is not None
        n, attrs = self._order_units()
        kmap = {k: i for i, k in enumerate(row_keys(p.dataset))} if o.keys else None
        errors: list[BaseException] = self._state.setdefault("_order_errors", [])

        def one(e: int) -> bytes:
            try:
                src = o.source
                v: Sequence[Any] | NDArray
                if isinstance(src, (Sequence, np.ndarray)):
                    v = src
                else:
                    v = src(e, np.random.default_rng([p.seed, e]), attrs)
                if kmap is not None:
                    missing = [k for k in v if k not in kmap]
                    if missing:
                        raise KeyError(
                            f"Order.from_keys: epoch {e}: {len(missing)} keys name no row "
                            f"(first: {missing[0]!r}); forebay.row_keys(dataset) lists them"
                        )
                    v = [kmap[k] for k in v]
                a = np.asarray(v)
                if a.ndim != 1 or not len(a) or not (np.issubdtype(a.dtype, np.integer)):
                    raise ValueError(
                        f"forebay.Order: epoch {e} must be a non-empty 1-D sequence of integers "
                        f"(got {a.dtype} {a.shape})"
                    )
                if a.min() < 0 or a.max() >= n:
                    raise ValueError(
                        f"forebay.Order: epoch {e} has unit "
                        f"{int(a.min() if a.min() < 0 else a.max())}; the plan has {n} (0 .. "
                        f"{n - 1})"
                    )
                return a.astype("<u8").tobytes()
            except BaseException as ex:  # noqa: BLE001
                # Re-raised on the consumer's thread: reaching the lane would poison its locks.
                if not errors:
                    errors.append(ex)
                return np.arange(n, dtype="<u8").tobytes()

        src = _forebay.EpochOrders(one)
        src.prefetch(0)
        if errors:
            raise errors[0]
        self._state["_order"] = src
        return src

    def _check_last(self, weights: NDArray | None) -> None:
        """Raise when the plan's `last` cannot apply.

        Bucketed batches (a bucket's items wait for the bucket to fill, across epochs), or
        `Last.DROP` with an epoch smaller than one batch."""
        p = self.plan
        vd, au, im = self._video, self._audio, self._image
        bucketed = (
            (im is not None and im.buckets)
            or (vd is not None and (vd.buckets or vd.sample_buckets))
            or (au is not None and (au.buckets or au.budget is not None))
        )
        if bucketed:
            raise ValueError(
                f"Plan(last={p._last}) does not apply to bucketed batches (a bucket's items wait "
                "for the bucket to fill, across epochs)"
            )
        if p._last is Last.DROP and p._window is None:
            uses = float(np.sum(weights)) if weights is not None else None
            if uses is not None and uses < p.global_batch_size:
                raise ValueError(
                    f"Plan(last=forebay.Last.DROP): an epoch of {uses:.0f} uses holds no whole "
                    f"batch of {p.global_batch_size}"
                )

    def _data_bytes(self) -> int | None:
        """The dataset's stored bytes (its manifest's blob lengths; None when not local / unknown).

        Cached per source."""
        import os

        k = self.plan.dataset._root
        if "://" in k and not k.startswith("file://"):
            return None
        if k not in _DATA_BYTES:
            man = os.path.join(k.removeprefix("file://"), "_forebay")
            total = None
            if os.path.isdir(man):
                try:
                    from forebay._manifest import blob_bytes

                    # The lengths alone, not the manifest's whole table.
                    total = blob_bytes(man, None)
                except Exception:  # noqa: BLE001
                    # A manifest without blob lengths: no clamp.
                    total = None
            _DATA_BYTES[k] = total
        return _DATA_BYTES[k]

    def _planner(self) -> _Planner:
        """The engine planner of this pipeline (no IO beyond the manifest / indexes).

        A pipeline of several engines plans with its first engine's planner, as every engine plans
        the same rows. A window plan the planner builds becomes the one the pipeline shares
        (`_shared_window_plan`)."""
        from forebay import _sets

        if _sets.drawn(self.plan):
            return _sets.planner(self)
        planner = (
            self._lane_subs()[0][1]._planner() if self._several_lanes() else self._one_planner()
        )
        if (
            self.plan._window is not None or self.plan._rule is not None
        ) and "_window_plan" not in self._state:
            self._state["_window_plan"] = getattr(planner, "window_plan", None)
        return planner

    def _one_planner(self) -> _Planner:
        """The planner of this pipeline's one engine (its route's)."""
        E = _routing.Engine
        engine = self._route().engine
        if engine in (E.ROWS, E.DECODE) or (engine is E.BOXES and self._patches is None):
            from forebay.python_stage import row_source

            # A grid's windows are the rows: the row source plans them as the engine does.
            return row_source(self, read_blobs=False)
        if engine is E.BOXES:
            patch_args, patch_kw = self._patch_args()
            return _forebay.PatchPlanner(*patch_args, **patch_kw)
        if engine is E.TENSOR:
            tensor_args, tensor_kw = self._tensor_args()
            return _forebay.TensorPlanner(*tensor_args, **tensor_kw)
        if engine is E.TOKENS:
            token_args, token_kw = self._token_args()
            token_kw.pop("device", None)
            known = self._token_plan or self._state.get("_token_plan")
            return _forebay.TokenPlanner(*token_args, **token_kw, plan=known)
        if engine is E.VIDEO:
            video_args, video_kw = self._video_args()
            return _forebay.VideoPlanner(*video_args, **video_kw)
        if engine is E.AUDIO:
            audio_args, audio_kw = self._audio_args()
            return _forebay.AudioPlanner(*audio_args, **audio_kw)
        image_args, image_kw = self._image_args(gpu=False)
        image_kw.update(self._image_pool_kw())
        return _forebay.ImagePlanner(*image_args, **image_kw)

    def _epoch_bounds(self, epoch: int = 0) -> tuple[int, int]:
        """Return the first step of an epoch, and the first step after it.

        With `Last.WRAP`, the default of a shuffled plan, an epoch's last step can also hold the
        first samples of the next epoch. That step counts towards the epoch of its first sample.

        Args:
            epoch: The epoch, counted from 0.

        Returns:
            `(first, end)`, where `end` is not part of the epoch."""
        if self._media is not None:
            return self._media.epoch_bounds(epoch)
        if "_planner" not in self._state:
            self._state["_planner"] = self._planner()
        pl = self._state["_planner"]
        return pl.epoch_first_step(epoch), pl.epoch_first_step(epoch + 1)

    def _epoch_uses(self, planner: _Planner) -> int:
        """Uses in epoch 0.

        The rows for a plain plan; steps x global batch once weights / window
        plans set the epoch's size (absolute repeats such as RepeatFactor make it larger)."""
        p = self.plan
        if (
            p._window is None
            and p.weights is None
            and p.where is None
            and p.epoch_size is None
            and p.order is None
        ):
            return int(planner.len)
        try:
            return int(
                (planner.epoch_first_step(1) - planner.epoch_first_step(0)) * p.global_batch_size
            )
        except Exception:  # noqa: BLE001
            # Planners without epoch steps.
            return int(planner.len)

    def _steps(self, epoch: int = 0) -> int:
        """The steps of training epoch `epoch`, exact (`Plan.steps`)."""
        a, b = self._epoch_bounds(epoch)
        return b - a

    def _samples(self, epoch: int = 0) -> int:
        """The samples of training epoch `epoch` over every rank, exact (`Plan.samples`).

        Its real samples: a `Last.PARTIAL` end's padding, a `Last.DROP` end's dropped samples and a
        budget plan's filler batches left out. Read from the plan alone."""
        if self._media is not None:
            return self._media.samples(epoch)
        if "_planner" not in self._state:
            self._state["_planner"] = self._planner()
        return int(self._state["_planner"].epoch_samples(epoch))

    def epoch(self, epoch: int) -> _Gen:
        """Iterate over the batches of one epoch.

        ```python
        for epoch in range(90):
            for step, batch in pipe.epoch(epoch):
                train(batch)
        ```

        Step numbers continue across epochs: if epoch 0 has ten steps, epoch 1 starts at step 10.
        After [`load_state_dict`][forebay.Pipeline.load_state_dict], the epoch that holds the saved
        step continues from it, so a restarted loop repeats no samples.

        Args:
            epoch: The epoch, counted from 0.

        Returns:
            A generator of `(step, batch)` pairs.

        Raises:
            ValueError: `epoch` is negative, or it holds no whole batch and the plan drops partial
                ones (`forebay.Last.DROP`)."""
        from_zero(epoch, "epoch(epoch)")
        a, b = self._epoch_bounds(epoch)
        if a == b and self.plan._last is Last.DROP:
            raise ValueError(
                f"epoch({epoch}) holds no whole batch of {self.plan.global_batch_size} samples: "
                "lower Plan(global_batch_size=), or keep the short last batch with "
                "Plan(last=forebay.Last.PARTIAL)"
            )
        return self._epoch_steps(epoch, a, b)

    def _epoch_steps(self, epoch: int, a: int, b: int) -> _Gen:
        """The batches of `epoch`, whose steps are `a` to `b`.

        The loaded state is read when the loop starts."""
        sub = replace(self)
        for k in ("_planner", "_window_plan", "_token_plan", "_order", "_order_errors"):
            if k in self._state:
                sub._state[k] = self._state[k]
        sub._state["_epoch"] = epoch
        # load_state_dict's step: the epoch that holds it continues from it.
        resume = self._resume_step
        if resume is not None and resume >= b:
            warnings.warn(
                f"forebay: epoch({epoch}) ends at step {b}, and the loaded state is at step "
                f"{resume}: this repeats samples the saved run has trained on. Start the loop at "
                "the epoch that holds the saved step",
                stacklevel=2,
            )
        if resume is not None and a <= resume < b:
            start = resume
            object.__setattr__(self, "_resume_step", None)
            # The saved step.
            it = sub.steps()
        else:
            start = a
            it = sub.steps(start_step=a)
        try:
            for _ in range(b - start):
                item = next(it)
                # Report progress; the state names data and plan, so a re-indexed dataset won't
                # resume.
                self._state["step"] = sub._state.get("step", item[0] + 1)
                self._state["_failures"] = sub._state["_failures"]
                if "_data" in sub._state:
                    self._state["_data"] = sub._state["_data"]
                    fps = sub._state.get("_plan_fingerprints", {})
                    if id(self.plan) in fps:
                        self._state.setdefault("_plan_fingerprints", {})[id(self.plan)] = fps[
                            id(self.plan)
                        ]
                yield item
        finally:
            it.close()
            # stats() and explain() report this epoch's run.
            for k in ("stats", "_failures", "_refused"):
                if k in sub._state:
                    self._state[k] = sub._state[k]

    def token_budget(self, tokens: int, epochs: int | None = None) -> TokenBudget:
        """Work out what a language-model run will see in a given number of training tokens.

        ```python
        budget = pipe.token_budget(10_000_000_000)
        print(budget)
        ```

        For each source of a [`Mixture`][forebay.Mixture], the report gives its samples, its share,
        and how many times the run passes over it. This shows whether a small source repeats too
        often, or a large one is never finished. With `loss_mask=True`, it also counts the tokens
        that contribute to the loss.

        Args:
            tokens: The budget in input tokens over all ranks, `seq_len` per sample. The report
                covers the fewest steps that reach it.
            epochs: The number of epochs the run will iterate. If they end before the budget, the
                report's `shortfall` says by how much. `None` means the run does not stop at an
                epoch.

        Returns:
            The report.

        Raises:
            ValueError: The pipeline does not read tokens, or an argument is not positive."""
        from forebay.token_budget import token_budget

        return token_budget(self, tokens, epochs)

    def _token_source_names(self) -> list[str]:
        """The name of each source of a token pipeline, by the engine's code (`batch["source"]`)."""
        from forebay.spec import _groups

        p = self.plan
        if p.weights is None:
            return ["all"]
        mix = p.weights.first if isinstance(p.weights, Schedule) else cast(Mixture, p.weights)
        g, _, names = _groups(self._attributes(), mix.attr)
        uniq = np.unique(np.asarray(g))
        return [str(names[int(u)]) if names else str(u) for u in uniq]

    def resources(self) -> Resources:
        """List the memory and disk space this pipeline will use, before it runs.

        ```python
        print(pipe.to_torch("cuda").resources())
        ```

        Each entry names what is allocated, where (host, pinned host, GPU or disk), how much, and
        the setting that changes it. The report compares the totals with what the machine has free,
        and suggests what to reduce. For a remote dataset it also estimates the effect of a local
        cache. Call it after `to_torch` or another output method, since the device changes the
        sizes.

        Returns:
            The report, as a [`Resources`][forebay.resources.Resources]."""
        from forebay.resources import resources

        return resources(self)

    def view(
        self,
        steps: int = 200,
        start: int | None = None,
        shuffle: ShuffleSpec | None = None,
        columns: Sequence[str] = (),
        resolve: bool = False,
        media_sample: int = 32,
    ) -> PlanView:
        """Plan some steps and return what this pipeline reads in each, without reading or a GPU.

        [`Plan.view`][forebay.Plan.view] gives every sample's address from the plan alone. This view
        is the same plan as this pipeline reads it: the reads and bytes of its sources, merged as
        its engines merge them, and the hits of the decoded pools its `Tuning` sizes.

        ```python
        pipe.view(steps=500).summary()  # GETs per sample, MB per GET, pool hits
        ```

        Args:
            steps: The number of steps to plan.
            start: The first step. `None` starts where the pipeline would.
            shuffle: Plan with another shuffle, for comparison.
            columns: Columns of the dataset to add to the samples table.
            resolve: For clips of video, also find each clip's start time, decoded frames, requests
                and bytes.
            media_sample: With `resolve`, the number of clips whose frames are counted exactly.

        Returns:
            The view.

        Raises:
            ValueError: A name in `columns` does not exist."""
        return self._view(steps, start, shuffle, resolve, media_sample, columns)

    def _view(
        self,
        steps: int = 200,
        start: int | None = None,
        shuffle: ShuffleSpec | None = None,
        resolve: bool = False,
        media_sample: int = 32,
        columns: Sequence[str] = (),
    ) -> PlanView:
        """What this pipeline reads in `steps` steps from `start`, without reading (`Plan.view`)."""
        if self._media is not None:
            return self._media_view(steps, 0 if start is None else start, columns)
        from forebay import _sets

        view = self._plan_view(steps, start, shuffle, resolve, media_sample)
        if _sets.drawn(self.plan):
            # (already without an epoch end's padding)
            pass
        elif (
            self.plan._last is Last.PARTIAL and "slot" in view.samples and len(view.samples["slot"])
        ):
            # (a partial epoch end's padding slots are not delivered: drop them from the view)
            if "_planner" not in self._state:
                self._state["_planner"] = self._planner()
            pl, step = self._state["_planner"], view.samples["step"]
            valid = {int(t): pl.valid(int(t)) for t in np.unique(step)}
            keep = view.samples["slot"] < np.asarray([valid[int(t)] for t in step])
            if not keep.all():
                n = len(keep)
                view.samples = {k: v[keep] if len(v) == n else v for k, v in view.samples.items()}
                if "samples" in view.steps:
                    view.steps["samples"] = np.asarray([valid[int(t)] for t in view.steps["step"]])
        if columns:
            units = self._unit_attributes()
            attrs: Attributes | UnitAttributes = units or self._attributes()
            rows = view.samples["unit"] if units is not None else view.samples["row"]
            names: dict[str, Sequence[int | str]] = {}
            for c in columns:
                if c not in attrs:
                    raise ValueError(
                        f"columns: unknown attribute {c!r} (have {sorted(attrs.keys())})"
                    )
                if attrs.kinds[c] is _options.AttrKind.TAGS:
                    view.samples[c] = np.asarray(
                        [",".join(map(str, attrs[c][r].tolist())) for r in rows]
                    )
                else:
                    view.samples[c] = attrs[c][rows]
                if c in attrs.names:
                    names[c] = attrs.names[c]
            view.names = {**view.names, **names}
        # Asked for by summary(): the labels the plan uses.
        view.intended = self._label_distribution
        return view

    def _media_view(self, steps: int, start: int, columns: Sequence[str]) -> PlanView:
        """The plan view of a media plan: this rank's slots of `steps` steps from `start`."""
        from forebay.plan_view import PlanView

        mp = self._media
        assert mp is not None
        v = mp.view(steps, start)
        mine = v["rank"] == self.plan.rank
        samples = {k: a[mine] for k, a in v.items()}
        st = np.unique(samples["step"]) if len(samples["step"]) else np.zeros(0, np.int64)
        per = {
            "step": st,
            "samples": np.asarray([int((samples["step"] == t).sum()) for t in st], np.int64),
        }
        view = PlanView(
            samples,
            per,
            dataset_dir=self.plan.dataset._root,
            batch=self.plan.local_batch_size,
            shuffle=self.plan.shuffle,
            epoch_samples=mp.samples(0),
            kind=_options.ViewKind.MEDIA,
        )
        if columns:
            a = self._attributes()
            for c in columns:
                if c not in a:
                    raise ValueError(f"columns: unknown attribute {c!r} (have {sorted(a.keys())})")
                view.samples[c] = a[c][samples["row"]]
        return view

    def _packed_view(self, steps: int = 200, start: int | None = None) -> dict[str, NDArray]:
        """Each sample of this rank's steps `[start, start + steps)` as the token plan packs it.

        Private until the Plan owns its units. Per sample: `step`, `slot`, `position`, `epoch` (the
        training epoch), `source`, `source_epoch` (the epoch of the source's documents it packs: a
        training epoch can reach into the next one), `bin` (its number in that source epoch) and
        `real` (not a `Last.PARTIAL` epoch end's padding); its documents as values plus offsets
        (`documents`, `document_offsets`), with each document's tokens in its source's stream
        (`document_first`, `document_end`). It reads the pipeline's one token plan: nothing is
        packed again.

        Raises:
            ValueError: The pipeline does not pack documents."""
        if self._tokens is None or self._tokens.packing is None:
            raise ValueError(
                "_packed_view: a pipeline of packed documents (TokenWindows(packing=))"
            )
        self._shared_token_plan()
        if "_planner" not in self._state:
            self._state["_planner"] = self._planner()
        planner = cast(_forebay.TokenPlanner, self._state["_planner"])
        cols = planner.bins(steps, self._start_step if start is None else start)
        return {k: np.asarray(v, bool if k == "real" else np.int64) for k, v in cols.items()}

    def _plan_view(
        self,
        steps: int = 200,
        start: int | None = None,
        shuffle: ShuffleSpec | None = None,
        resolve: bool = False,
        media_sample: int = 32,
    ) -> PlanView:
        """What this pipeline will read, step by step, without a GPU.

        A PlanView of per-sample and
        per-step columns, summary(), estimate() and SQL (see forebay.plan_view). `shuffle`
        overrides the plan's, to compare plans.
        - image: rows, labels, bytes, GET requests as the engine merges them (no IO).
        - tensor: rows, labels (a `label` column, else -1), bytes, GETs (no IO).
        - audio: clips, durations, buckets, padding per batch, GETs (no IO).
        - video: clips (video, unit, bucket, clip draw, video duration and size; no IO). With
          resolve=True also each clip's start, span, frames decoded, GETs and bytes, from the
          videos' media indexes (small reads; the engine reads the same ones). Frames decoded are
          exact for `media_sample` clips whose media is read (the engine skips non-reference
          pictures it does not show, which only the bytes tell) and scaled from them for the
          rest."""
        from forebay.plan_view import PlanView

        if shuffle is not None:
            shuf = shuffle_of(shuffle, "plan_view(shuffle=)")
            if self.plan._window is not None or isinstance(shuf, StorageWindow):
                other = replace(self, plan=replace(self.plan, shuffle=shuf))
                return other._plan_view(steps, start, None, resolve, media_sample)
        # The preview shares the lanes' window plan.
        self._shared_window_plan()
        wire = None if shuffle is None else shuffle_of(shuffle, "plan_view(shuffle=)").value
        shuf = self.plan.shuffle if shuffle is None else shuffle_of(shuffle, "plan_view(shuffle=)")
        common = _ViewCommon(
            dataset_dir=self.plan.dataset._root,
            batch=self.plan.local_batch_size,
            ceiling=self._state.get("ceiling"),
        )
        from forebay import _sets

        if _sets.drawn(self.plan):
            planned = (
                self if shuffle is None else replace(self, plan=replace(self.plan, shuffle=shuf))
            )
            return _sets.view(planned, steps, start)
        E = _routing.Engine
        route = self._route()
        if route.joined:
            return self._plan_view_lanes(steps, start, shuffle)
        if route.stepped:
            raise ValueError(
                "plan_view: a media plan's steps are its own view (forebay._media.MediaPlan.view)"
            )
        engine = route.engine
        if engine in (E.ROWS, E.DECODE) or (engine is E.BOXES and self._patches is None):
            from forebay.python_stage import plan_view_python

            planned = (
                self if shuffle is None else replace(self, plan=replace(self.plan, shuffle=shuf))
            )
            return plan_view_python(planned, steps, start)
        if engine is E.BOXES:
            patch_args, patch_kw = self._patch_args()
            patch_planner = _forebay.PatchPlanner(*patch_args, **patch_kw)
            patch_samples, steps_t = patch_planner.tables(steps, start=start or 0)
            columns: dict[str, Sequence[Any] | NDArray] = dict(patch_samples)
            # (the planner's name for each, and the view's)
            for native, k in (("centre", "center"), ("start", "start")):
                a = np.asarray(columns.pop(native), np.int64).reshape(-1, 3)
                for i, ax in enumerate("dhw"):
                    columns[f"{k}_{ax}"] = a[:, i]
            return PlanView(
                columns,
                steps_t,
                kind=_options.ViewKind.PATCHES,
                shuffle=shuf,
                epoch_samples=patch_planner.epoch_patches,
                **common,
            )
        if engine is E.TENSOR:
            tensor_args, tensor_kw = self._tensor_args()
            tensor_planner = _forebay.TensorPlanner(*tensor_args, **tensor_kw)
            samples, steps_t = tensor_planner.tables(steps, start=start, shuffle=wire)
            return PlanView(
                samples,
                steps_t,
                kind=_options.ViewKind.TENSOR,
                shuffle=shuf,
                epoch_samples=self._epoch_uses(tensor_planner),
                **common,
            )
        if engine is E.TOKENS:
            if shuffle is not None:
                raise ValueError(
                    "plan_view(shuffle=) on a token pipeline: set the plan's shuffle instead"
                )
            token_args, token_kw = self._token_args()
            token_kw.pop("device", None)
            token_planner = _forebay.TokenPlanner(
                *token_args, **token_kw, plan=self._shared_token_plan()
            )
            samples, steps_t = token_planner.tables(steps, start=start)
            return PlanView(
                samples,
                steps_t,
                kind=_options.ViewKind.TOKENS,
                shuffle=shuf,
                epoch_samples=int(token_planner.len),
                **common,
            )
        if engine is E.VIDEO:
            video_args, video_kw = self._video_args()
            video_planner = _forebay.VideoPlanner(*video_args, **video_kw)
            samples, steps_t = video_planner.tables(
                steps, start=start, resolve=resolve, shuffle=wire, media_sample=media_sample
            )
            return PlanView(
                samples,
                steps_t,
                kind=_options.ViewKind.VIDEO,
                shuffle=shuf,
                epoch_samples=self._epoch_uses(video_planner),
                resolved=resolve,
                **common,
            )
        if engine is E.AUDIO:
            audio_args, audio_kw = self._audio_args()
            audio_planner = _forebay.AudioPlanner(*audio_args, **audio_kw)
            samples, steps_t = audio_planner.tables(steps, start=start, shuffle=wire)
            return PlanView(
                samples,
                steps_t,
                kind=_options.ViewKind.AUDIO,
                shuffle=shuf,
                epoch_samples=self._epoch_uses(audio_planner),
                **common,
            )
        if self._image is None:
            raise ValueError("Plan.view: the pipeline reads no source")
        image_args, image_kw = self._image_args(gpu=False)
        image_kw.update(self._image_pool_kw())
        image_planner = _forebay.ImagePlanner(*image_args, **image_kw)
        samples, steps_t = image_planner.tables(steps, start=start, shuffle=wire)
        return PlanView(
            samples,
            steps_t,
            kind=_options.ViewKind.IMAGE,
            shuffle=shuf,
            epoch_samples=self._epoch_uses(image_planner),
            **common,
        )

    def ceiling(
        self,
        step: Callable[[Batch], object] | None = None,
        steps: int = 50,
        warmup: int = 5,
        batches: int = 1,
    ) -> Ceiling:
        """Measure how fast training would run if data loading took no time.

        It reads a few batches, then runs your training step on them repeatedly. No change to the
        loader can make training faster than this.

        ```python
        ceiling = pipe.ceiling(lambda batch: train_step(batch["image"], batch["label"]))
        print(ceiling["samples_per_s"])
        ```

        Later calls to [`explain`][forebay.Pipeline.explain] and [`Plan.view`][forebay.Plan.view]
        compare the loader with this limit. The pipeline's position does not change.

        Args:
            step: Your training step, called with each batch. `None` measures the delivery of the
                batches alone.
            steps: The number of timed steps.
            warmup: The number of untimed steps before them.
            batches: The number of different batches to read and reuse.

        Returns:
            A dict with `step_ms`, `samples_per_s`, `batch`, `with_step` and `maps`."""
        import time

        from forebay.plan_view import Ceiling

        lib = self._lib

        saved = dict(step=self._state.get("step"))
        maps = self._maps
        object.__setattr__(self, "_maps", ())
        try:
            gen = self._run()
            # Own copies: the lane's pooled buffers go when the reader stops.
            raw = [
                {k: lib.copy(v) if lib.is_array(v) else v for k, v in next(gen)[1].items()}
                for _ in range(batches)
            ]
            gen.close()
        finally:
            object.__setattr__(self, "_maps", maps)
            for k, v in saved.items():
                if v is None:
                    self._state.pop(k, None)
                else:
                    self._state[k] = v
        n = len(raw[0].get("row", raw[0].get("position", [])))

        from contextlib import nullcontext

        from forebay.host import using_stage_pool

        pool = self._stage_pool() if self._device is None else None

        def one(i: int) -> None:
            b = dict(raw[i % batches])
            with using_stage_pool(pool) if pool is not None else nullcontext():
                for f in maps:
                    b = f(b)
            if step is not None:
                step(b)

        for i in range(warmup):
            one(i)
        lib.synchronize()
        t = time.perf_counter()
        for i in range(steps):
            one(i)
        lib.synchronize()
        dt = (time.perf_counter() - t) / steps
        res = Ceiling(
            step_ms=1e3 * dt,
            samples_per_s=n / dt,
            batch=n,
            with_step=step is not None,
            maps=len(maps),
        )
        self._state["ceiling"] = res
        return res

    def _iter_media(self, lanes: list[_Lane]) -> _Gen:
        """A media plan's steps, from the image and video engines in turn or from the tensor engine.

        Each step comes from the image engine (its image steps) or the video engine (its clip
        steps), or every one from the tensor engine (each step's tensors of its key's shapes). The
        engines run ahead on their own steps; each step's batch is taken from the engine of its
        medium, with the plan's medium, frames, per-sample epochs, real slots and weights."""
        from forebay._media import MediaKey, Medium

        mp = self._media
        assert mp is not None
        native, rank, s = mp._native, self.plan.rank, self._start_step
        used = {f for f, _, _ in native.used_keys()}
        lane_of: dict[int, tuple[Any, Callable[[Any], _Step]]] = {}
        if self._tensors:
            made = self._tensor_lane(lanes, media=_forebay.MediaFeed(native, None, rank, s))
            lane_of = {m.value: made for m in Medium}
        else:
            assert self._image is not None or self._video is not None
            if 1 in used:
                lane_of[Medium.IMAGE.value] = self._image_lane(
                    lanes, media=_forebay.MediaFeed(native, Medium.IMAGE.value, rank, s)
                )
            if used - {1}:
                lane_of[Medium.CLIP.value] = self._video_lane(
                    lanes, media=_forebay.MediaFeed(native, Medium.CLIP.value, rank, s)
                )
        key = VideoKey.VIDEO.value
        while True:
            medium, frames, real, weight = native.rank_step(s, rank)
            lane, of = lane_of[medium]
            _, batch = _trace.next_batch(lane, of)
            t0 = _trace.start()
            if medium == Medium.IMAGE.value and self._image is not None:
                img = batch.pop(self._image.column)
                batch[key] = self._lib.bytes_as(img, "uint8", (1, *img.shape[1:]))
            batch[Meta.EPOCH.value] = np.asarray(
                native.epochs(batch[Meta.POSITION.value]), np.int64
            )
            batch[MediaKey.MEDIUM.value] = medium
            batch[MediaKey.FRAMES.value] = frames
            batch[MediaKey.REAL.value] = np.asarray(real, bool)
            batch[MediaKey.WEIGHT.value] = batch[MediaKey.REAL.value] * weight
            _trace.end("python.media.step", t0)
            self._propose(s + 1)
            yield s, batch
            s += 1

    def _native_columns(self) -> dict[str, _Column] | None:
        """The columns a delivery thread's stages can read, by batch key.

        None when the engines have no such thread: it takes images and tensors, on a GPU. Without
        the fields."""
        images = [*([] if self._image is None else [self._image]), *self._more_images]
        if (
            self._device is None
            or self._media is not None
            or any(m.clips is not None or m.buckets for m in images)
        ):
            return None
        route = self._route()
        E = _routing.Engine
        if not images and (route.joined or route.engine is not E.TENSOR):
            return None

        def images_of(m: _Image, part: int, name: str | None) -> _Column:
            dtype = "uint8" if m.pixels is None or m.pixels.rgb8 else m.pixels.dtype.value
            # (a window plan sizes each batch of ResizeShortestEdge by its largest image)
            varies = m.crop is _Crop.SHORT_EDGE and self.plan._window is not None
            return _Column((part, name), dtype, None if varies else m.size, image=True)

        def of_column(column: str, part: int) -> dict[str, _Column]:
            first, *more = (m for m in images if m.column == column)
            return {
                self._key_of(first.key): images_of(first, part, None),
                **{self._key_of(m.key): images_of(m, part, m.key) for m in more},
            }

        if not images:
            if _list_fields(self) or any(ragged for *_, ragged, _ in self._tensors):
                return None
            return {
                self._key_of(name): _Column((0, name), dtype.value, tuple(shape))
                for name, dtype, shape, _, _ in self._tensors
            }
        if not route.joined:
            return of_column(images[0].column, 0) if route.engine is E.IMAGE else None
        # (the join gathers list fields in Python, by the rows it delivered)
        if _list_fields(self):
            return None
        out: dict[str, _Column] = {}
        for i, b in enumerate(route.branches):
            columns = b.sources[0].columns
            if b.engine is E.IMAGE:
                out.update(of_column(columns[0], i))
            elif b.engine is E.TENSOR:
                for name, dtype, shape, ragged, _ in self._tensors:
                    if name in columns:
                        if ragged:
                            return None
                        out[self._key_of(name)] = _Column((i, name), dtype.value, tuple(shape))
            else:
                return None
        return out

    def _native_lists(self) -> dict[str, _Column]:
        """The padded list columns a delivery thread's stages can read, by batch key.

        Their rows and lengths, which one image engine delivers. The other list columns, with a
        batch's rows end to end, are cut to its real items in Python."""
        if self._route().joined:
            return {}
        pads = {s.column: s.pad for s in self._lists}
        out: dict[str, _Column] = {}
        for c, (values, _) in _list_fields(self).items():
            pad = pads.get(c)
            if pad is None or self._key_of(c) != c:
                continue
            out[c] = _Column((0, c), values.dtype.name, (pad, *values.shape[1:]))
            out[length_of(c)] = _Column((0, length_of(c)), "int64", ())
        return out

    def _native_prefix(self) -> int:
        """How many of the first map stages the engines' delivery thread runs.

        The others, and all after them, run on the batches Python receives."""
        from forebay._arrays import dtype_name
        from forebay.augment import Augment
        from forebay.geometric import FollowCrops
        from forebay.heatmap import HeatmapStage
        from forebay.kernel import KernelStage
        from forebay.masks import BlockMaskStage
        from forebay.mixup import MixupStage
        from forebay.mosaic import MosaicStage
        from forebay.pixels import PixelNormalize

        columns = self._native_columns()
        if columns is None:
            return 0
        images = {k: c.dtype for k, c in columns.items() if c.image}
        tensors = {k: c.dtype for k, c in columns.items() if not c.image}
        padded = self._native_lists()
        ragged = {self._key_of(c) for c in _list_fields(self)} - padded.keys()
        # (points and boxes move as float32)
        lists = ragged | {c for c, v in padded.items() if v.dtype != "float32"}
        # The columns a stage can read there.
        known = {*columns, *padded, *(self._key_of(c) for c in self._fields)} - ragged
        augmented: set[str] = set()
        # (annotated sizes replay an unread image's crop at the size of its batch, which Python then
        # needs as the decoder made it)
        unsized = any(c.image and c.shape is None for c in columns.values())
        for n, f in enumerate(self._maps):
            if (
                isinstance(f, Augment)
                and augmented.isdisjoint(f.columns)
                and f._runs_on(images, lists)
                and not (f._geo and unsized and self._annotated_sizes() is not None)
            ):
                augmented.update(f.columns)
                images.update(dict.fromkeys(f.columns, dtype_name(f.dtype)))
            elif (
                isinstance(f, FollowCrops)
                and {f.image, *f.masks} <= images.keys()
                and lists.isdisjoint(f.targets)
                # (annotated sizes replay the crops of unread images, in Python)
                and self._annotated_sizes() is None
            ):
                pass
            elif (
                isinstance(f, MosaicStage)
                and f.image not in augmented
                and not ragged
                and self._mosaics(f, columns, padded)
            ):
                pass
            elif isinstance(f, HeatmapStage) and self._heatmap_size(f, columns, known, n):
                known.add(f.hm.key)
            elif (
                isinstance(f, BlockMaskStage)
                and all(c in images for c, _ in f.columns)
                and known.isdisjoint(f.writes())
            ):
                known.update(f.writes())
            elif isinstance(f, MixupStage) and self._mixes(f.mx, images, known):
                known.add(f.mx.key)
            elif isinstance(f, PixelNormalize) and all(
                {**tensors, **images}.get(c) == f.dtype.value for c in f.columns
            ):
                for c in f.columns:
                    (images if c in images else tensors)[c] = "float32"
            elif (
                isinstance(f, KernelStage)
                and not ragged
                and known.issuperset(f._col_index)
                and known.isdisjoint(f._out_index)
                and all(_renamed(self._names, c) == c for c in f._out_index)
            ):
                known.update(f.writes())
            else:
                return n
        return len(self._maps)

    def _heatmap_size(
        self, f: HeatmapStage, columns: Mapping[str, _Column], known: set[str], n: int
    ) -> tuple[int, int, int] | None:
        """The points, image height and image width of map stage `n`, the heatmaps `f`.

        None when the delivery thread cannot draw them: `HeatmapStage` does, or says what is
        wrong."""
        from forebay.augment import Augment
        from forebay.geometric import params

        points, image = columns.get(f.column), columns.get(f.hm.image)
        if (
            points is None
            or points.dtype != "float32"
            or points.shape is None
            or len(points.shape) < 2
            or points.shape[-1] != 2
            or image is None
            or not image.image
            or image.shape is None
            or f.hm.key in known
            or _renamed(self._names, f.hm.key) != f.hm.key
        ):
            return None
        h, w = image.shape
        for g in self._maps[:n]:
            if isinstance(g, Augment) and g._geo and f.hm.image in g.columns:
                # (any draw: the output size is the batch's)
                made = params(g._geo, [0], h, w)
                h, w = made["ch"], made["cw"]
        return None if h % f.hm.stride or w % f.hm.stride else (points.shape[-2], h, w)

    def _mosaics(
        self, f: MosaicStage, columns: Mapping[str, _Column], padded: Mapping[str, _Column]
    ) -> bool:
        """Whether the delivery thread can run `f` on images as their engine made them.

        What the thread cannot run, `MosaicStage` does, or says what is wrong."""
        image, boxes = columns.get(f.image), padded.get(f.boxes)
        s = int(f.m.imgsz)
        return (
            self._image is not None
            # (its batches say where each image is on the canvas)
            and self._image.crop is _Crop.SHORT_EDGE
            and image is not None
            and image.dtype == "uint8"
            and image.shape == (s, s)
            and boxes is not None
            and boxes.dtype == "float32"
            and boxes.shape is not None
            and boxes.shape[1:] == (4,)
            and {f.cls, *f.companions} <= padded.keys()
            and all(_renamed(self._names, c) == c for c in f.writes())
        )

    def _mixes(self, mx: Mixup, images: Mapping[str, str], known: set[str]) -> bool:
        """Whether the delivery thread can run `mx` on `images` beside the columns `known`.

        `images` holds the image columns' dtypes. What the thread cannot run, `MixupStage` does, or
        says what is wrong."""
        if (
            images.get(mx.column) not in ("float32", "bfloat16", "float16")
            or mx.label not in known
            or mx.key in known
            or _renamed(self._names, mx.key) != mx.key
            # (batches of an odd size cannot be paired)
            or self.plan._last is Last.PARTIAL
            or self.plan.local_batch_size % 2
        ):
            return False
        columns = {self._key_of(c): v for c, v in _resolve_fields(self).items()}
        v = columns.get(mx.label)
        return v is not None and v.ndim == 1 and v.dtype.name in ("int64", "int32")

    def _native_ahead(self) -> int:
        """The finished batches the delivery thread keeps ahead (0: there is none)."""
        if self._native_prefix():
            return 2 if self._prefetch is None else max(1, int(self._prefetch))
        if self._maps or not (self._native_columns() is not None or self._uploads_tokens()):
            return 0
        return 2 if self._prefetch is None else int(self._prefetch)

    def _uploads_tokens(self) -> bool:
        """Whether the pipeline is a token engine's on a GPU, whose thread uploads batches ahead."""
        branches = () if self._device is None else self._route().branches
        return len(branches) == 1 and branches[0].engine is _routing.Engine.TOKENS

    def _native_stages(self) -> list[_forebay.DeliveryStage]:
        """The stages of `_native_prefix`, compiled for the pipeline's GPU."""
        from forebay._arrays import dtype_name
        from forebay.augment import Augment
        from forebay.geometric import FollowCrops
        from forebay.heatmap import HeatmapStage
        from forebay.kernel import KernelStage
        from forebay.masks import BlockMaskStage
        from forebay.mixup import MixupStage
        from forebay.mosaic import MosaicStage
        from forebay.pixels import PixelNormalize

        n, found = self._native_prefix(), self._native_columns()
        if not n or found is None:
            return []
        assert self._device is not None
        columns = {k: c.at for k, c in found.items()}
        dtypes = {k: c.dtype for k, c in found.items()}
        # (the first engine delivers the fields)
        for c, v in _resolve_fields(self).items() if self._fields else ():
            columns[self._key_of(c)], dtypes[self._key_of(c)] = (0, c), v.dtype.name
        for c, at in self._native_lists().items():
            columns[c], dtypes[c] = at.at, at.dtype
        out: list[_forebay.DeliveryStage] = []
        for i, f in enumerate(self._maps[:n]):
            if isinstance(f, HeatmapStage):
                size = self._heatmap_size(f, found, set(), i)
                assert size is not None
                out.append(f._native(dtypes, columns, size, self._device))
                columns[f.hm.key] = (None, f.hm.key)
            elif isinstance(f, BlockMaskStage):
                out.append(f._native(columns))
                columns.update({c: (None, c) for c in f.writes()})
            elif isinstance(f, FollowCrops):
                after = self._maps[i + 1] if i + 1 < n else None
                boxes = after.boxes if isinstance(after, MosaicStage) else None
                out.append(f._native(columns, self._device, boxes))
            elif isinstance(f, MosaicStage):
                out.append(f._native(columns, self._device))
            elif isinstance(f, Augment):
                out.append(f._native(columns, self._device))
                dtypes.update(dict.fromkeys(f.columns, dtype_name(f.dtype)))
            elif isinstance(f, PixelNormalize):
                out.extend(f._native(columns, self._device))
                dtypes.update(dict.fromkeys(f.columns, "float32"))
            else:
                assert isinstance(f, (KernelStage, MixupStage))
                out.append(f._native(dtypes, columns, self._device))
                columns.update({c: (None, c) for c in f.writes()})
        return out

    def _native_run(
        self, lanes: list[_Lane], run: Callable[[Pipeline, list[_Lane], _Ahead | None], _Gen]
    ) -> tuple[Pipeline, Callable[[Pipeline], _Gen]]:
        """The batches of `run`, and the pipeline of the stages left to run on them."""
        import copy

        n, ahead = self._native_prefix(), self._native_ahead()
        if not ahead:
            return self, lambda p: run(p, lanes, None)
        todo = _Ahead(self._native_stages(), ahead)
        # (a copy that shares this pipeline's state)
        left = copy.copy(self)
        object.__setattr__(left, "_maps", self._maps[n:])
        if not left._maps:
            # Nothing is left for the helper threads: the delivery thread works ahead.
            object.__setattr__(left, "_prefetch", 0)
        object.__setattr__(left, "_max_batches_out", self._max_batches_out + ahead + 2)
        self._state["_native_writes"] = {
            c for f in self._maps[:n] for c in getattr(f, "writes", tuple)()
        }
        return left, lambda p: run(p, lanes, todo)

    def _deliver(
        self, engine: _forebay.ImageLane | _forebay.TensorLane | _forebay.Join, todo: _Ahead
    ) -> None:
        """Start `engine`'s delivery thread."""
        engine.deliver(
            todo.stages,
            draws=self.plan.draws.value,
            seed=int(self.plan.seed) & 0xFFFFFFFFFFFFFFFF,
            trim=2 * len(_list_fields(self)) == len(self._native_lists()),
            depth=todo.depth,
            most=self.plan.units._range[1] if isinstance(self.plan.units, RandomRows) else 1,
        )

    def _iter_image(self, lanes: list[_Lane], todo: _Ahead | None = None) -> _Gen:
        """The image engine's batches, after the stages of `todo` on its delivery thread."""
        lane, batch_of = self._image_lane(lanes)
        if todo is not None:
            self._deliver(lane, todo)
        while True:
            step, batch = _trace.next_batch(lane, batch_of)
            self._propose(step + 1)
            yield step, batch

    def _image_lane(
        self,
        lanes: list[_Lane],
        feed: _forebay.JoinFeed | None = None,
        media: _forebay.MediaFeed | None = None,
    ) -> tuple[Any, Callable[[Any], _Step]]:
        """The image engine (appended to `engines`) and the function making batches of `next()`.

        The function returns the step and its batch. `feed`: the
        engine takes its groups from a native join's shared feed and reports its failures to that
        join (an unreadable item keeps its slot)."""
        lib = self._lib
        if self._image is None:
            raise ValueError("the pipeline reads no forebay.Image")
        im = self._resolved(self._image)
        if self._device is None:
            self._check_cpu_image(im)
        args, kw = self._image_args()
        kw.update(self._image_pool_kw())
        if im.crop is _Crop.SHORT_EDGE:
            # Set from short_edge=.
            assert im.crop_resize is not None
            a = self._attributes()
            names = _forebay.size_columns(im.column, list(a.keys()))
            if names is None:
                raise ValueError(
                    f"Image: forebay.ResizeShortestEdge needs each image's size, and the dataset "
                    f"records no sizes of column {im.column!r} (width, height)"
                )
            se_w, se_h = np.asarray(a[names[0]]), np.asarray(a[names[1]])
            kw.update(
                crop_mode="short_edge",
                short_edge=(list(im.crop_resize[:-2]), im.crop_resize[-2], im.crop_resize[-1]),
                item_sizes=[(int(x), int(y)) for x, y in zip(se_w, se_h)],
            )
        elif im.crop is not _Crop.RANDOM_RESIZED:
            mode, resize, letterbox = im.crop_args()
            kw.update(crop_mode=mode, crop_resize=resize, letterbox=letterbox)
        if im.at is not None:
            kw["points"] = self._points(im.at)
        if im.interpolation is not Interpolation.BILINEAR:
            kw["interpolation"] = im.interpolation.value
        if im.buckets:
            kw["buckets"] = list(im.buckets)
            if not isinstance(self.plan.batching, RandomSize):
                kw["sample_buckets"] = self._image_buckets().tolist()
        lane_fields = _lane_fields(self)
        lane = _forebay.ImageLane(
            *args,
            **kw,
            fields=lane_fields,
            on_failure=self._engine_policy(),
            failure_log=self._log_as(im.key),
            report_failures=feed is not None,
            feed=feed,
            media=media,
            sets=self._drawn_sets(),
        )
        lanes.append(lane)
        x = im.clips.extra if im.clips is not None else None

        def batch_of(got: Any) -> _Step:
            (
                step,
                images,
                pos_b,
                (
                    row_b,
                    failures,
                    crop_b,
                    flip_b,
                    extra,
                    unit_b,
                    epoch_b,
                    valid,
                ),
                field_ts,
                size_b,
                (_, zeroed),
                draw_b,
                kept,
                outputs,
            ) = got
            img = lib.wrap(images)
            rows: NDArray = np.frombuffer(row_b, np.int64)
            positions: I64 = np.frombuffer(pos_b, np.int64)
            units = np.frombuffer(unit_b, np.int64)
            flips: Array | None = None
            drawn = np.frombuffer(crop_b, np.float32).reshape(-1, 4)
            # (the draw keys, one per position: a clip's frames share their clip's)
            epochs = np.frombuffer(epoch_b, np.int64)
            draws: I64 = (
                _draws_of(
                    self.plan.draws, self.plan.seed, units if im.clips else rows, epochs, positions
                )
                if draw_b is None
                else np.frombuffer(draw_b, np.int64)
            )
            # Boxes of rows (`CropBox`): one image per sample.
            if im.clips and im.one_frame:
                crops = lib.host(drawn.copy())
            elif im.clips:
                t = im.clips.frames
                img = lib.bytes_as(img, "uint8", (t, *img.shape[1:]))
                rows = rows.reshape(-1, t)
                # A copy, writable for the array library.
                crops = lib.host(drawn.copy()).reshape(-1, t, 4)
                units = units.reshape(-1, t)[:, 0]
                # One position, epoch and draw key per clip, like its label (the lane: per frame).
                positions, epochs, draws = (
                    np.ascontiguousarray(a.reshape(-1, t)[:, 0]) for a in (positions, epochs, draws)
                )
            else:
                # The size the decoder made: a stage may have cropped the batch since.
                decoded = im.size
                if decoded is None or im.buckets or im.crop is _Crop.SHORT_EDGE:
                    decoded = (int(img.shape[-2]), int(img.shape[-1]))
                crops, flips = self._item_crops(lane, decoded, rows, draws, lib, drawn, flip_b)
            xt: Array | None = None
            if extra is not None:
                # The clips' extra column was asked for.
                assert x is not None
                xt = lib.bytes_as(lib.wrap(extra), x.dtype.value, x.shape)
            batch: Batch = {
                **({x.blob: xt} if x is not None and extra is not None else {}),
                ImageKey.CROP.value: crops,
                im.key: img,
                Meta.POSITION.value: positions,
                Meta.ROW.value: rows,
                **({ImageKey.UNIT.value: units} if im.clips else {}),
                **({ImageKey.FLIP.value: flips} if flips is not None else {}),
                Meta.FAILURES.value: failures,
                # One per position, as `position`.
                Meta.EPOCH.value: epochs,
                Meta.DRAW.value: draws,
                "_valid": valid,
            }
            for i, (m, (made, crop_m, flip_m)) in enumerate(zip(self._more_images, outputs)):
                out = lib.wrap(made)
                hw = (int(out.shape[-2]), int(out.shape[-1]))
                box = np.frombuffer(crop_m, np.float32).reshape(-1, 4)
                where, flip = self._item_crops(lane, hw, rows, draws, lib, box, flip_m, i + 1)
                batch[m.key] = out
                batch[meta_of(m.key, ImageKey.CROP)] = where
                if flip is not None:
                    batch[meta_of(m.key, ImageKey.FLIP)] = flip
            if field_ts:
                # Clips: [B, T], one value per frame. The delivery thread's kernels add theirs.
                batch.update({n: lib.column(t) for n, t in field_ts})
            if im.buckets and media is None and not isinstance(self.plan.batching, RandomSize):
                batch[ImageKey.BUCKET.value] = int(self._image_buckets()[int(rows[0])])
            # The lane's draws: each item's resized (h, w).
            if im.crop is _Crop.SHORT_EDGE:
                batch[ImageKey.IMAGE_SIZE.value] = lib.host(
                    np.frombuffer(size_b, np.int64).reshape(-1, 2)
                )
            for key, source_b, counts in kept:
                sources = np.frombuffer(source_b, np.int64).reshape(-1, 2)
                batch[key] = np.split(sources, np.cumsum(counts)[:-1])
            if zeroed:
                batch[_ZEROED] = zeroed
            return step, batch

        return lane, batch_of


#: A camera's own batch keys in a join of several cameras: its clip (`batch[column]`), and its
#: frames, crops, audio and short clips (`camera_key(column, key)`). Others are the clip's, once.
_CAMERA_OWN = frozenset(
    {
        VideoKey.VIDEO.value,
        VideoKey.FRAME.value,
        VideoKey.CROP.value,
        VideoKey.AUDIO.value,
        VideoKey.SHORT.value,
    }
)


#: Where a column of a delivery thread's batch is (`_forebay.DeliveryStage`).
_At: TypeAlias = "tuple[int | None, str | None]"


class _Column(NamedTuple):
    """A column a delivery thread's stages can read."""

    at: _At
    dtype: str
    #: One sample's shape; an image's height and width. None when it is not known up front.
    shape: tuple[int, ...] | None
    #: Whether an image engine decodes it.
    image: bool = False


class _Ahead(NamedTuple):
    """The stages a delivery thread runs, and the finished batches it keeps ahead."""

    stages: list[_forebay.DeliveryStage]
    depth: int


def _batch_part(of: Callable[[Any], tuple[Any, ...]], got: Any) -> Batch:
    """The batch of a joined engine's part: `of(got)` is `(step, batch, ...)`."""
    batch: Batch = of(got)[1]
    return batch


class Epochs:
    """Wrap a pipeline as a data loader that yields one epoch per pass, for trainers.

    Lightning, the Transformers `Trainer` and similar libraries expect an object like a torch
    `DataLoader`.

    ```python
    loader = forebay.Epochs(train_pipe.to_torch(device))
    val_loader = forebay.Epochs(val_pipe.to_torch(device), advance=False)
    trainer.fit(model, loader, val_loader)
    ```

    - Iterating yields the batches of the current epoch, then moves on to the next.
    - `len(loader)` is the number of steps in the current epoch.
    - `set_epoch(e)` selects an epoch.
    - `state_dict()` and `load_state_dict()` save and restore the position, also in the middle of an
      epoch.

    [Training frameworks](../guides/trainers.md) has a tested example for each trainer.

    Args:
        pipe: The pipeline, with its output chosen.
        epoch: The first epoch.
        advance: Whether each pass moves to the next epoch. Use `False` for evaluation.
        length: What `len()` returns after resuming in the middle of an epoch. `EpochLength.WHOLE`
            counts the whole epoch, as Lightning expects. `LEFT` counts the steps that remain, as
            the Transformers `Trainer` expects."""

    def __init__(
        self,
        pipe: Pipeline,
        epoch: int = 0,
        advance: bool = True,
        length: EpochLength = EpochLength.WHOLE,
    ) -> None:
        check_option(pipe, (Pipeline,), "Epochs(pipe)")
        check_option(length, (EpochLength,), "Epochs(length=)")
        self.pipe, self.epoch, self.advance, self.length = pipe, epoch, advance, length
        self._resume: int | None = None
        self._warned = False

    def set_epoch(self, epoch: int) -> None:
        """Choose the epoch the next pass yields.

        Args:
            epoch: The epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        first, end = self.pipe._epoch_bounds(self.epoch)
        if self.length is EpochLength.WHOLE:
            return end - first
        at = self._resume if self._resume is not None and first <= self._resume < end else first
        return end - at

    def __iter__(self) -> Iterator[Batch]:
        if not self.advance:
            self._warn_if_wrapped()
        for _, batch in self.pipe.epoch(self.epoch):
            yield batch
        self._resume = None
        if self.advance:
            self.epoch += 1

    def _warn_if_wrapped(self) -> None:
        """Warn once if an evaluation's last batch holds samples of the next epoch by default."""
        plan = self.pipe.plan
        wraps = plan.last is None and plan._last is Last.WRAP
        if self._warned or not wraps or isinstance(plan.batching, Buckets):
            return
        self._warned = True
        n, size = self.pipe._samples(self.epoch), plan.global_batch_size
        if n % size:
            import warnings

            warnings.warn(
                f"forebay.Epochs(advance=False): the epoch has {n:,} samples, and its last "
                f"batch of {size} is filled from the next epoch, so some samples count twice. "
                "Evaluate in order with Plan(shuffle=forebay.Shuffle.NONE), or keep the short "
                "batch with Plan(last=forebay.Last.PARTIAL)",
                stacklevel=3,
            )

    def state_dict(self) -> dict[str, Any]:
        """Return the epoch and the pipeline's position, for a checkpoint."""
        return {"epoch": self.epoch, "pipe": self.pipe.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Continue from a checkpoint's `state_dict()`: its epoch, at its step.

        Args:
            state: What `state_dict()` returned."""
        if "pipe" not in state or "epoch" not in state:
            raise ValueError(
                "Epochs.load_state_dict: not a state from Epochs.state_dict: it has no 'epoch' and "
                f"'pipe' (its keys: {sorted(state)})"
            )
        self.pipe.load_state_dict(state["pipe"])
        self.epoch, self._resume = int(state["epoch"]), int(state["pipe"]["step"])
        # (saved after an epoch's last batch: the next epoch starts at the saved step)
        while self.advance and self._resume >= self.pipe._epoch_bounds(self.epoch)[1]:
            self.epoch += 1

    def __repr__(self) -> str:
        p = self.pipe
        return (
            f"forebay.Epochs(epoch={self.epoch}, steps={len(self)}, last={p.plan._last!r}, "
            f"max_failures={p._max_failures}, advance={self.advance})"
        )


# The public constructor for inspect.signature and help(); other fields are builder state.
setattr(
    Pipeline,
    "__signature__",
    _inspect.Signature(
        [
            _inspect.Parameter("plan", _inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation="Plan"),
            _inspect.Parameter("sources", _inspect.Parameter.VAR_POSITIONAL, annotation="Source"),
        ]
    ),
)

#: Stored bytes per source uri (None: not local / unknown).
_DATA_BYTES: dict[str, int | None] = {}


def _dataset_of(source: Pipeline | Dataset | Pack, where: str) -> Dataset | Pack:
    """The dataset of a pipeline, or `source` itself."""
    from forebay.annotations import check_dataset

    return source.plan.dataset if isinstance(source, Pipeline) else check_dataset(source, where)


def row_keys(source: Pipeline | Dataset | Pack) -> list[str]:
    """Return each row's key: its `source` (the path or URL it was indexed from), else its `id`.

    The keys annotations join on, and what [`Order.from_keys`][forebay.Order.from_keys] maps to
    rows.

    Args:
        source: A pipeline, dataset or pack.

    Returns:
        One key per row, in row order.

    Raises:
        ValueError: The manifest has neither a `source` nor an `id` column."""
    from forebay._manifest import read_manifest

    src = _dataset_of(source, "forebay.row_keys")
    rows, _, _ = read_manifest(src._root, getattr(src, "endpoint", None))
    for c in ("source", "id"):
        if c in rows:
            return [str(k) for k in rows[c]]
    raise ValueError(f"{src._root}: the manifest has no source or id column (have {list(rows)})")


def source_rows(source: Pipeline | Dataset | Pack) -> I64:
    """Map the rows of a primed dataset to the rows of the original.

    Use it when a table of your own, such as boxes or landmarks, is in the order of the original
    dataset:

    ```python
    source = forebay.source_rows(pipe)

    def attach_boxes(batch):
        batch["boxes"] = boxes[source[batch["row"]]]
        return batch
    ```

    For a dataset that was not primed, each row maps to itself.

    Args:
        source: A pipeline, dataset or pack.

    Returns:
        An int64 array with the original row of each row."""
    import numpy as np

    from forebay.annotations import attributes

    src = _dataset_of(source, "forebay.source_rows")
    a = attributes(src)
    if "source_row" in a:
        return np.asarray(a["source_row"]).astype(np.int64)
    return np.arange(a.rows, dtype=np.int64)


def debug(verify: bool | None = None, no_skip: bool | None = None) -> None:
    """Turn on debugging aids for all pipelines of this process.

    Arguments that you leave out keep their current setting. For more detail about what forebay
    does, see [`forebay.log.set_level`][forebay.log.set_level].

    Args:
        verify: Check every video clip against a second, independent decode. This is slow.
        no_skip: Decode video pictures that could be skipped because no other picture needs them."""
    _forebay.set_debug(verify, no_skip)


@contextlib.contextmanager
def trace(
    trace_path: str | os.PathLike[str] | None = None, max_events: int = 2_000_000
) -> Generator[None]:
    """Record a timeline of the pipelines that run inside the `with` block.

    ```python
    with forebay.trace("run.json"):
        for step, batch in pipe.epoch(0):
            train(batch)
    ```

    Open the file at [ui.perfetto.dev](https://ui.perfetto.dev). It shows the work of the decode
    threads and the uploads, the planning of each step, the join of several sources and Python's
    work on each batch. On your own thread, `python.wait` is time spent waiting for data, and
    `python.step` is your training step. Nsight Systems shows the engine's events without this call.
    To see them beside your model's operators, use
    [`add_to_torch_trace`][forebay.add_to_torch_trace].

    Args:
        trace_path: The file to write, in Chrome's trace format. `None` writes no file: the events
            are for `add_to_torch_trace`.
        max_events: The most events to hold. With a file, later ones are dropped with a warning;
            without one, the oldest make room."""
    _forebay.trace_start(max_events, trace_path is None)
    _trace.RECORDING[0] = True
    try:
        yield
    finally:
        _trace.RECORDING[0] = False
        _, dropped = _forebay.trace_dump(None if trace_path is None else str(trace_path))
        if dropped:
            import warnings

            warnings.warn(
                f"forebay.trace: {dropped} spans over max_events={max_events} were dropped",
                stacklevel=3,
            )


def add_to_torch_trace(torch_trace_path: str | os.PathLike[str]) -> int:
    """Add forebay's timeline to a trace file that `torch.profiler` exported.

    ```python
    def save(prof):
        prof.export_chrome_trace("run.json")
        forebay.add_to_torch_trace("run.json")


    with forebay.trace(), torch.profiler.profile(on_trace_ready=save) as prof:
        for step, batch in pipe.epoch(0):
            train(batch)
            prof.step()
    ```

    The file then has a process named `forebay`, with one row for each engine thread, on the clock
    of the operators and the GPU kernels. Only the events inside the profiled steps are added. Call
    it inside a [`forebay.trace`][forebay.trace] block, right after the export.

    Args:
        torch_trace_path: The file that `export_chrome_trace` wrote (`.json` or `.json.gz`).

    Returns:
        The number of events added.

    Raises:
        RuntimeError: No `forebay.trace` block is active.
        ValueError: The file is not a trace of `torch.profiler`."""
    return _trace.add_to_torch_trace(torch_trace_path)


_NVTX: list[bool] = []


@contextlib.contextmanager
def _nvtx_active(name: str) -> Generator[None]:
    _forebay.nvtx_push(name)
    try:
        yield
    finally:
        _forebay.nvtx_pop()


def _range(name: str) -> contextlib.AbstractContextManager[object]:
    """A range of the profiler that collects them, else a no-op.

    That is NVTX (domain "forebay", beside the engine's) under Nsight Systems, or `torch.profiler`
    while it records, when the program uses torch."""
    if not _NVTX:
        _NVTX.append(bool(getattr(_forebay, "nvtx_enabled", lambda: False)()))
    if _NVTX[0]:
        return _nvtx_active(name)
    profiler = _trace.torch_profiler()
    if profiler is None:
        return contextlib.nullcontext()
    ranged: contextlib.AbstractContextManager[object] = profiler.record_function(f"forebay.{name}")
    return ranged

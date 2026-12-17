"""forebay: fast, framework-agnostic multimodal data loading for GPU training.

    import forebay
    plan = forebay.Plan(forebay.Dataset("s3://bucket/imagenet.lance"), global_batch_size=256, seed=0)
    pipe = (forebay.Pipeline(plan).image()
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
            .to_torch("cuda:0"))
    for step, batch in pipe:            # batch["image"]: uint8 [256, 3, 224, 224] on the GPU
        ...
    state = pipe.state_dict()            # {"step": ...}: exact resume with load_state_dict

Batches are made by native threads and handed over whole; the consumer's CUDA stream waits on each
batch's ready event (no host synchronisation). Without a GPU, `.to_numpy()` (also the default when no
`to_*()` is called) or `.to_torch("cpu")` run the lanes on the CPU: host batches, no CUDA touched.
"""

from __future__ import annotations

from enum import StrEnum

import inspect as _inspect
import atexit
import contextlib
import datetime
import functools
import collections
import os
import warnings
import weakref
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
import dataclasses
from dataclasses import dataclass, field, replace
from typing import (TYPE_CHECKING, Any, NotRequired, Protocol, Self, TypeAlias, TypedDict, Unpack, cast,
                    runtime_checkable)

import numpy as np
from numpy.typing import ArrayLike

from forebay import _forebay
from forebay import options as _options
from forebay.keys import AudioKey, ImageKey, Meta, PatchKey, TokenKey, VideoKey, camera_key, length_of, offsets_of
from forebay.options import (frozen, Align, BlobFilter, Blobs, Blocks, Documents, DocumentOrder, DocumentPacking, FIM, CacheStore, Codec, Coords, Crop, Decompress, Dist, Draws, DType, DTypeArg, EpochLength,
                             EraseMode, Fit, ImageFormat, Interpolation, Jpeg, Jpeg2000, Last, Tiff, MixupMode, Multi, OnError, FailedStep, Reads,
                             ResizeOn, Role, RulePolicy, Runs, Short, Shuffle, SourceKind, VideoCrop, VideoDecode,
                             VideoOutput, ShuffleSpec, check_option, dtype_of, shuffle_of)
from forebay.capabilities import Capabilities, Gpu, capabilities, gpu_available
from forebay.clips import ClipExtra, Clips, ClipUnits
from forebay._decode import Decoder
from forebay.windows import Window
from forebay._paths import location
from forebay._typing import Array, Batch, I64, JSON, NDArray

if TYPE_CHECKING:
    import torch
    from torch.distributed.device_mesh import DeviceMesh

    from forebay._decode import Decoded
    from forebay._forebay import CpuPool
    from forebay._outputs import Output
    from forebay.annotations import Attributes
    from forebay.resources import Resources
    from forebay.token_budget import TokenBudget
    from forebay.arrays import Library
    from forebay.check import CheckReport
    from forebay.explain import Report
    from forebay.plan_view import Ceiling, EstimateKw, PlanView
    from forebay.python_stage import Sample, Worker, _Python
    from forebay.spec import UnitAttributes
    from forebay.tools.plan_metrics import Across
    from forebay.tradeoffs import Candidate, Tradeoffs, TradeoffRow
    from forebay.windows import Windowed

#: A device as to_torch takes it: a CUDA index, "cuda" / "cuda:N" / "cpu" or a torch.device.
_DeviceArg: TypeAlias = "int | str | torch.device"
#: The keyword arguments of a lane / planner constructor (see forebay._forebay): built up from the plan, the
#: sampling spec and the tuning, each key checked by the constructor (Any: values of ~60 different types).
_LaneKw: TypeAlias = dict[str, Any]
#: What the pipelined helper threads hand over: (item, the pipeline state to restore or "error", ready event).
_Handoff: TypeAlias = "tuple[object, dict[str, Any] | str | None, torch.cuda.Event | None]"
#: A lane planner (_planner): what the plan view and epoch bounds read.
_Planner: TypeAlias = (_forebay.RowSource | _forebay.PatchPlanner | _forebay.TensorPlanner | _forebay.VideoPlanner
                       | _forebay.AudioPlanner | _forebay.ImagePlanner | _forebay.TokenPlanner)
#: What iterating a pipeline yields: (step, batch). The batch is a Batch, a list of Batches with several devices
#: (to_torch(device=[...])), or what `.python(collate=)` returns (Any: user code).
_Step: TypeAlias = tuple[int, Any]
#: A running pipeline's batches (a generator: closed to release the lanes).
_Gen: TypeAlias = Generator[_Step, None, None]


def VideoDecoder(codec: Codec = Codec.H264, output: VideoOutput = VideoOutput.RGB,
                 size: tuple[int, int] | None = None, device: int = 0) -> _forebay.VideoDecoder:
    """Decode an H.264 or HEVC elementary stream on the GPU with NVDEC.

    Pass the stream's bytes to `feed(bytes)`, and call `finish()` at the end; both return the frames decoded so far.
    Each frame can be consumed once, without a copy, with an array library's `from_dlpack`. Creating the decoder
    compiles the GPU kernels for this GPU first, as building a pipeline does.

    Args:
        codec: `forebay.Codec.H264` or `forebay.Codec.HEVC`.
        output: The frame layout: `forebay.VideoOutput.RGB` gives `(H, W, 3)`, `RGB_PLANAR` gives `(3, H, W)`, and
            `NV12` gives the decoder's native format.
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
from forebay import _working  # noqa: E402 (plan working sets)
from forebay import index  # noqa: E402 (forebay.index: indexing data where it is)
from forebay import lance  # noqa: E402 (forebay.lance: Lance datasets indexed in place; pylance on use)
from forebay import writer  # noqa: E402 (forebay.writer: datasets written from values)
from forebay import gop, kinds, priming, sizing, text  # noqa: E402 (submodules of the public API)
from forebay._resume import ResumeState  # noqa: E402
from forebay.priming import prime
from forebay.tuning import Tuning, tune
from forebay.geometric import HFlip, RandomAffine, RandomScaleCrop, VFlip
from forebay.sizing import CenterCrop, Fused, RandomResizedCrop, Resize, ResizeShortestEdge
from forebay import schema as _schema
from forebay.augment import (BoxBlur, ColorJitter, GaussianBlur, Normalize, Occlude, RandomErasing, RandomGamma,
                             RandomGrayscale, RandomNoise)
from forebay.randaugment import RandAugment
from forebay.heatmap import Heatmaps

if hasattr(_forebay, "quiesce"):
    import atexit as _atexit

    # (executors release their last inputs while Python can still run deleters: see quiesce)
    _atexit.register(_forebay.quiesce)
from forebay.kernel import In, Kernel, Out
from forebay.mixup import Mixup
from forebay.mosaic import Mosaic
#: A geometric op (.geometric / .augment), and the ops .augment takes in total (in this order: geometric,
#: RandAugment, ColorJitter, RandomGrayscale, RandomGamma, GaussianBlur / BoxBlur, RandomNoise, Normalize,
#: RandomErasing, Occlude).
_GeometricOp: TypeAlias = RandomScaleCrop | HFlip | VFlip | RandomAffine
_AugmentOp: TypeAlias = (RandomScaleCrop | HFlip | VFlip | RandomAffine | RandAugment | ColorJitter | RandomGrayscale
                         | RandomGamma | GaussianBlur | BoxBlur | RandomNoise | Normalize | RandomErasing | Occlude)
#: What .transform takes: the sizing transforms (forebay.sizing), then the ops above.
_TransformOp: TypeAlias = Resize | CenterCrop | RandomResizedCrop | ResizeShortestEdge | _AugmentOp
from forebay import text as _text
from forebay.spec import (Balance, Distinct, Homogeneous, Intervals, Mixture, PerBatch, RepeatFactor, Rule, Term, Weight,
                          TimeWindows)


def _dist_version() -> str:
    """The installed distribution's version (PEP 440, as pip shows it); the extension's own when not installed."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("forebay")
    except PackageNotFoundError:
        return str(_forebay.__version__)


__version__ = _dist_version()

__all__ = ["__version__", "index", "keys", "Batch", "Epochs", "ResumeState", "trace", "debug", "Tuning", "tune", "prime", "Resize",
           "CenterCrop", "RandomResizedCrop", "ResizeShortestEdge", "RandomScaleCrop", "HFlip", "VFlip",
           "RandomAffine", "ColorJitter", "RandomGrayscale", "RandomGamma", "GaussianBlur", "BoxBlur", "RandomNoise",
           "Normalize", "RandomErasing", "Occlude", "RandAugment", "Mixup", "Mosaic", "Budget", "Pixels", "Dataset", "Pack",
           "Plan", "Order", "StorageWindow", "capabilities", "gpu_available", "Capabilities", "Gpu", "Pipeline",
           "source_rows", "row_keys", "attributes", "Balance", "Mixture", "RepeatFactor", "Weight", "Distinct",
           "Homogeneous", "PerBatch", "Segments", "UnitTable", "Intervals", "TimeWindows", "Clips", "ClipUnits",
           "ClipExtra", "data_parallel", "Rule", "Shuffle", "Last", "Runs", "Blocks", "Documents", "DocumentOrder", "DocumentPacking", "FIM", "RulePolicy", "Multi",
           "SourceKind", "Crop", "ResizeOn", "ImageFormat", "Decompress", "Jpeg", "Jpeg2000", "Tiff", "CacheStore", "Draws", "EpochLength", "Interpolation", "Align", "Short",
           "VideoDecode", "Fit", "VideoCrop", "VideoOutput", "OnError", "FailedStep", "Blobs", "DType", "Dist", "EraseMode",
           "MixupMode", "Coords", "Codec", "Role", "BlobFilter", "Reads", "Kernel", "In", "Out", "Heatmaps",
           "PipelineStats", "VideoDecoder", "Decoder", "Window"]

#: The submodules a user reaches through `forebay.`: what `dir(forebay)` lists besides `__all__`.
_SUBMODULES = ("annotations", "augment", "geometric", "gop", "heatmap", "index", "kernel", "kinds", "lance", "mixup",
               "mosaic", "options", "priming", "randaugment", "resources", "schema", "sizing", "text", "token_budget", "tuning",
               "writer")


def __dir__() -> list[str]:
    """List the public API: `__all__` and the submodules, without the names this module imports for itself."""
    return sorted(__all__ + list(_SUBMODULES))


def data_parallel(mesh: DeviceMesh, data: Sequence[str]) -> tuple[int, int]:
    """Return the data-parallel `(size, rank)` of this process in a torch DeviceMesh.

    Both are taken along the named data dimensions: ranks that differ only along other dimensions (tensor,
    pipeline, context) get the same data.

    Args:
        mesh: The `torch.distributed.device_mesh.DeviceMesh`.
        data: Names of the mesh dimensions that shard data.

    Returns:
        `(world_size, rank)`, to pass as `Plan(world_size=, rank=)`."""
    size, idx = 1, 0
    coord = mesh.get_coordinate()
    assert coord is not None  # (this rank is in the mesh)
    for i, name in enumerate(mesh.mesh_dim_names or ()):
        if name in data:
            n = mesh.size(i)
            idx, size = idx * n + coord[i], size * n
    return size, idx


#: The dtypes a lane delivers a field in; others widen to the next of these that holds every value (`_WIDER`).
_FIELD_DTYPES = frozenset({"bool", "uint8", "int16", "uint16", "int32", "int64", "float16", "float32", "float64"})
_WIDER = {"int8": "int16", "uint32": "int64", "uint64": "int64"}


def _resolve_fields(pipe: Pipeline) -> dict[str, NDArray]:
    """{name: per-row (per-unit: Intervals / TimeWindows) values} of the pipeline's fields, in the delivered dtypes.

    A dataset's own number and bool column keeps the dtype it was written with; a category is its int64 codes; an
    annotation's number is float64. int8, uint32 and uint64, which not every array library carries, widen to int16
    and int64. An integer or bool column with nulls is its values, 0 at each null, plus a bool field
    `forebay.keys.is_null_of(name)`, True at each null.

    Raises:
        ValueError: A field is unknown, a tags attribute, or a uint64 column with values past int64."""
    from forebay.keys import is_null_of

    attrs = pipe.unit_attributes() or pipe.attributes()
    out: dict[str, NDArray] = {}
    lists = _list_fields(pipe)
    for n in pipe._fields:
        if n in lists:
            continue
        if n not in attrs:
            raise ValueError(f"fields: unknown attribute {n!r} (have {sorted(attrs.keys())})")
        kind = attrs.kinds[n]
        if kind is _options.AttrKind.TAGS:
            raise ValueError(f"fields: {n!r} is a tags attribute (several values per row); not deliverable yet")
        col = (attrs.stored[n] if n in attrs.stored else
               attrs[n].astype(np.int64) if kind is _options.AttrKind.CATEGORY else attrs[n])
        null = np.ma.getmaskarray(col) if isinstance(col, np.ma.MaskedArray) and col.dtype.kind in "biu" else None
        v = np.asarray(np.ma.getdata(col))
        dt = _WIDER.get(v.dtype.name, v.dtype.name)
        if dt not in _FIELD_DTYPES:
            raise ValueError(f"fields: {n!r} has dtype {v.dtype}, which a batch cannot carry")
        if v.dtype.name == "uint64" and len(v) and int(v.max()) > np.iinfo(np.int64).max:
            raise ValueError(f"fields: {n!r} is uint64 with values past int64, which a batch cannot carry")
        out[n] = np.ascontiguousarray(v if null is None else np.where(null, 0, v).astype(v.dtype), dt)
        if null is not None:
            out[is_null_of(n)] = np.ascontiguousarray(null, bool)
    return out


def _list_fields(pipe: Pipeline) -> dict[str, tuple[NDArray, I64]]:
    """{name: (values, offsets)} of the pipeline's fields that are list columns of the dataset's manifest.

    Each is every row's list end to end (`values`, in the dtype the lists were written with, widened as
    `_resolve_fields` widens) and `offsets`, one more than the rows, from 0: row `r`'s list is
    `values[offsets[r]:offsets[r + 1]]`. A missing list is an empty one.

    Raises:
        ValueError: A list column's values have a dtype a batch cannot carry."""
    if not pipe._fields:
        return {}
    # (cached as (the names looked at, the lists): a lane's sub-pipeline shares the state and may deliver fewer)
    cache: tuple[frozenset[str], dict[str, tuple[NDArray, I64]]] | None = pipe._state.get("_list_fields")
    if cache is not None and cache[0] >= set(pipe._fields):
        return {n: v for n, v in cache[1].items() if n in pipe._fields}
    out: dict[str, tuple[NDArray, I64]] = {}
    src = pipe.plan.source
    try:  # (an attribute is never a list column: only the other names need the manifest's columns read)
        attrs = pipe.unit_attributes() or pipe.attributes()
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
            values = np.concatenate([p.astype(name, copy=False) for p in parts]) if parts else np.empty(0, name)
            offsets = np.zeros(len(parts) + 1, np.int64)
            np.cumsum([len(p) for p in parts], out=offsets[1:])
            out[n] = (np.ascontiguousarray(values, name), offsets)
    pipe._state["_list_fields"] = (frozenset(pipe._fields), out)
    return out


def _gather_lists(values: NDArray, offsets: I64, rows: I64) -> tuple[NDArray, I64, I64]:
    """The lists of `rows` end to end: `(values, offsets, lengths)`, offsets from 0, one more than the rows."""
    lens = offsets[rows + 1] - offsets[rows]
    out = np.zeros(len(rows) + 1, np.int64)
    np.cumsum(lens, out=out[1:])
    idx = np.repeat(offsets[rows] - out[:-1], lens) + np.arange(int(out[-1]), dtype=np.int64)
    return values[idx], out, lens


def _draws_of(draws: Draws, seed: int, units: Any, epochs: Any, positions: Any) -> I64:
    """Return each sample's draw key (`batch["draw"]`): see [`forebay.random.draw_keys`][forebay.random.draw_keys]."""
    from forebay.random import draw_keys

    return draw_keys(seed, positions, draws, units, epochs)


def _draw_keys(draws: Draws, seed: int, b: Batch) -> I64:
    """`_draws_of` for a batch: its units (else rows), epochs and positions."""
    return _draws_of(draws, seed, b["unit"] if "unit" in b else b["row"], b["epoch"], b["position"])


class PipelineStats(TypedDict, total=False):
    """What the iteration delivered so far, as returned by `Pipeline.stats()` (empty before the first batch).

    Attributes:
        steps: Steps delivered.
        samples: Samples delivered.
        samples_per_s: Delivery rate.
        wait_ms_mean: Mean time the consumer waited for a batch over the run, in ms.
        wait_ms_p99: 99th percentile of that wait over the last 10,000 batches, in ms.
        io: Per lane, the IO scheduler summary."""

    steps: int
    samples: int
    samples_per_s: float
    wait_ms_mean: float
    wait_ms_p99: float
    io: list[str]


class _ViewCommon(TypedDict):
    """The PlanView arguments every lane's plan view shares."""

    source: str
    batch: int
    ceiling: Ceiling | None


class _Lane(Protocol):
    """What every lane (and planner-backed row source) offers: its IO summary, `stop` and `close`.

    `stop` signals the lane without waiting for it (lanes without a stop handle do nothing); `close` frees it at
    once (threads, buffers and device memory) and raises an error that arrived after its last batch; every later
    call raises. Counters and facts exist on the lanes that keep them (read through _LaneSnapshot)."""

    def io_stats(self) -> str: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class _CountingLane(_Lane, Protocol):
    """A lane that keeps counters (every lane but the tensor lane and row sources)."""

    def counters(self) -> dict[str, int]: ...


@runtime_checkable
class _FactsLane(_CountingLane, Protocol):
    """A lane that also reports facts about its data (the video lane)."""

    def facts(self) -> _forebay._VideoFacts: ...


#: `Pipeline._state` keys of the progress a source proposes with the batch it hands on (`Pipeline._propose`), made
#: the reported progress when the batch is delivered (`Pipeline._commit`).
_NEXT_STEP, _NEXT_POSITION = "_next_step", "_next_position"


class _Stats(TypedDict):
    """Iteration progress (pipe._state["stats"]): what stats() and explain() read."""

    steps: int
    samples: int
    waits: collections.deque[float]  # (the last 10,000: recent percentiles)
    #: Seconds the consumer waited for batches, all of them.
    wait_s: float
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
    #: Per map stage: (host ns, calls).
    map_ns: NotRequired[dict[str, tuple[int, int]]]
    #: Seconds before the first batch (explain's steady-state view).
    startup: NotRequired[float]
    #: A token lane's loss mask: per source, the supervised targets and the target slots delivered.
    supervised: NotRequired[NDArray]
    target_slots: NotRequired[NDArray]


class _LaneSnapshot:
    """A finished lane's counters, facts and IO summary (what stats() / explain() read)."""

    _c: dict[str, int]
    _f: _forebay._VideoFacts  # (a video lane's: other lanes keep none)
    _io: str

    def __init__(self, lane: _Lane) -> None:
        if isinstance(lane, _LaneSnapshot):
            self._c, self._f, self._io = lane._c, lane._f, lane._io
            return
        def get(name: str, default: Any) -> Any:  # (a counters / facts / io_stats result; none once closed)
            try:
                return getattr(lane, name)() if hasattr(lane, name) else default
            except RuntimeError:
                return default

        self._c, self._f, self._io = get("counters", {}), get("facts", {}), get("io_stats", "")

    def counters(self) -> dict[str, int]:
        return dict(self._c)

    def facts(self) -> _forebay._VideoFacts:
        return self._f.copy()

    def io_stats(self) -> str:
        return str(self._io)

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass


def _lane_fields(pipe: Pipeline, by_unit: bool = False) -> list[_forebay._FieldArg] | None:
    """Return the pipeline's fields as a lane's `fields=` argument (None when there are none).

    Each column's values as bytes and its dtype's name, which the lane gathers and places with every batch; a list
    column adds its offsets and the keys of the batch's offsets and lengths. `by_unit`: the lane indexes fields by
    the plan's units, so a list column holds each unit's row's list."""
    if not pipe._fields:
        return None

    out: list[_forebay._FieldArg] = [(n, v.view(np.uint8), v.dtype.name, None)
                                      for n, v in _resolve_fields(pipe).items()]
    lists = _list_fields(pipe)
    ua = pipe.unit_attributes() if by_unit and lists else None
    for n, (values, offsets) in lists.items():
        if ua is not None:
            values, offsets, _ = _gather_lists(values, offsets, np.asarray(ua.row, np.int64))
        out.append((n, values.view(np.uint8), values.dtype.name,
                    (np.ascontiguousarray(offsets, np.int64).view(np.uint8), offsets_of(n), length_of(n))))
    return out or None


def _list_gather(pipe: Pipeline, by_unit: bool = False) -> _forebay.FieldGather | None:
    """The native gather of the pipeline's list fields; None when it has none.

    For a lane that assembles its batches in Python, or a join of lanes. `by_unit`: indexed by unit (see
    `_lane_fields`)."""
    args = [a for a in _lane_fields(pipe, by_unit=by_unit) or [] if a[3] is not None]
    return _forebay.FieldGather(args) if args else None


def _gathered(g: _forebay.FieldGather, rows: I64, valid: int | None = None) -> dict[str, NDArray]:
    """{key: host array} of the fields `g` gathers for `rows`.

    The rows from `valid` on (padding) hold empty lists."""
    got = g.gather(rows, len(rows) if valid is None else int(valid))
    return {k: np.frombuffer(b, np.dtype(dt)).reshape(shape) for k, b, dt, shape in got}


def _nvcomp_path() -> str | None:
    """The nvCOMP library of the nvidia-libnvcomp wheel, or None if it is not installed."""
    import glob
    import importlib.util
    import os
    import sys

    try:
        spec = importlib.util.find_spec("nvidia.libnvcomp")
    except ModuleNotFoundError:  # (no `nvidia` namespace package at all)
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    root = list(spec.submodule_search_locations)[0]
    if sys.platform == "win32":
        libs = sorted(glob.glob(os.path.join(root, "bin", "nvcomp64_*.dll")))
    else:
        libs = sorted(glob.glob(os.path.join(root, "lib64", "libnvcomp.so.*")) +
                      glob.glob(os.path.join(root, "lib", "libnvcomp.so.*")))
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
    elif isinstance(x, (list, tuple)) and x and (is_array(x[0]) or isinstance(x[0], (dict, list, tuple))):
        for v in x:
            yield from _batch_tensors(v, is_array)


def _device_index(device: _DeviceArg | None) -> int | None:
    """The CUDA ordinal of `device` ("cuda:1", "cuda", 1, a torch.device), or None for the CPU (None, "cpu", "cpu:0").

    Without
    importing torch (configuring a pipeline does not need it; iterating does)."""
    if device is None or isinstance(device, int):
        return device
    if isinstance(device, str):
        if device == "cpu" or device.startswith("cpu:") and device[4:].isdigit():  # (torch's "cpu:0" is the CPU)
            return None
        if device == "cuda":
            return 0
        if device.startswith("cuda:") and device[5:].isdigit():
            return int(device[5:])
        raise ValueError(f"device: 'cuda', 'cuda:N', 'cpu', 'cpu:N', an index or a torch.device, got {device!r}")
    if getattr(device, "type", "cuda") == "cpu":  # torch.device
        return None
    return getattr(device, "index", None) or 0


def _nvidia_lib(name: str) -> str | None:
    """Library `name` (nvjpeg2k, nvtiff) from NVIDIA's wheel, or None (the loader's path).

    The wheels (nvidia-nvjpeg2k-cu13, nvidia-nvtiff-cu13) hold it in nvidia/NAME/lib (Windows: bin)."""
    import glob
    import importlib.util
    import os
    import sys

    sub, pattern = ("bin", f"{name}_*.dll") if sys.platform == "win32" else ("lib", f"lib{name}.so.*")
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
    """Libnvjpeg from NVIDIA's wheel, or None (the loader's path: the CUDA toolkit).

    The wheel is nvidia-nvjpeg: nvidia/nvjpeg/lib for CUDA 12, nvidia/cu13/lib for CUDA 13 (Windows:
    nvidia/nvjpeg/bin, nvidia/cu13/bin/x86_64)."""
    import glob
    import importlib.util
    import os
    import sys

    found = (("bin", "nvjpeg64_*.dll"), (os.path.join("bin", "x86_64"), "nvjpeg64_*.dll")) \
        if sys.platform == "win32" else (("lib", "libnvjpeg.so.*"),)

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
    return None


def _volume_frame_kb(source: Dataset | Pack) -> int:
    """FBZC frame size of a volume dataset's chunks (ingest_volumes' volumes.arrow); 64 KiB when it is absent."""
    from forebay import _table

    try:
        from forebay.tools import _manifest as M

        ep = getattr(source, "endpoint", None)
        t = _table.read(M.manifest_path(source.uri.rstrip("/") + "/_forebay", ep) + "/volumes.arrow", ep)
    except FileNotFoundError:
        return 64
    return int(t["frame_kb"][0]) if "frame_kb" in t else 64


def _stored_channels(source: Dataset | Pack | None, column: str) -> int:
    """The channels the first image of `column` stores, from its header (`Pixels(channels=None)`).

    Raises:
        ValueError: There is no manifest to read the image from, or its header is not one forebay reads."""
    from forebay.priming import _obj_uri, _read
    from forebay.tools.union import _objects_at, _read_manifest

    if source is None:
        raise ValueError("Pixels(channels=None): the pipeline has no dataset to read the first image from")
    rows, objs, meta = _read_manifest(source.uri, getattr(source, "endpoint", None))
    if f"{column}.object" not in rows or rows.num_rows == 0:
        raise ValueError(f"Pixels(channels=None): no images in column {column!r} to read the channels from")
    objs = _objects_at(objs, meta["dataset_uri"], source.uri)
    obj, off, ln = (int(np.asarray(rows[f"{column}.{k}"])[0]) for k in ("object", "offset", "len"))
    data = _read(_obj_uri(source.uri, objs[obj]), off, ln, getattr(source, "endpoint", None))
    return int(_forebay.image_info(data)[2])


def _decompress_args(im: _Image, cuda: bool = True) -> _LaneKw:
    """gpu_decompress / nvcomp_lib for an image lane, from .image(decompress=...) (cuda=False: a CPU lane)."""
    x = im.clips.extra if im.clips else None
    uses = im.format is ImageFormat.FBZC or (x is not None and x.codec is Codec.FBZC)
    if not uses or im.decompress is Decompress.CPU or not cuda:
        return {"gpu_decompress": False, "nvcomp_lib": None}
    lib = _nvcomp_path()
    if lib is None:
        if im.decompress is Decompress.GPU:
            raise ImportError('decompress=forebay.Decompress.GPU needs nvCOMP: pip install nvidia-libnvcomp-cu13 (CUDA 13) '
                              "or nvidia-libnvcomp-cu12")
        return {"gpu_decompress": False, "nvcomp_lib": None}
    return {"gpu_decompress": True, "nvcomp_lib": lib}



def _check_local(uri: str, what: str) -> None:
    """Raise FileNotFoundError for a local `uri` that does not exist (remote ones are checked when read)."""
    import os

    if "://" not in uri and not os.path.exists(uri):
        raise FileNotFoundError(f"{what}({uri!r}): no such file or directory")


@dataclass(frozen=True)
class Dataset:
    """Identify a dataset by its local path or object-store URI.

    A Forebay manifest records the location of each sample and its attributes.
    Use `forebay.index` to create a manifest for existing files, shards or records.
    For an existing Lance dataset, use `forebay.lance.index`. Datasets created with
    `forebay.writer` or `forebay.prime` already include a manifest.

    Args:
        uri: Dataset directory or `s3://bucket/prefix`.
        endpoint: S3-compatible service URL. Omit it to use AWS.
        region: S3 region for the dataset.
        kind: `SourceKind.MANIFEST` reads an existing manifest. `SourceKind.FOLDER`
            reads a directory of videos and takes labels from the first subdirectory.
            Forebay indexes each video on first use (its packet table, read in-process) and caches the index
            in `~/.cache/forebay/index`. Indexing a video on S3 downloads the whole object.

    Raises:
        TypeError: `kind` is not a `SourceKind` member.
        ValueError: `kind` is a source kind that `Dataset` does not support, or `uri` is a URL forebay does not
            read (local paths, `s3://` and `http(s)://` are read).
        FileNotFoundError: The local dataset directory does not exist."""

    uri: str
    endpoint: str | None = None
    region: str = "us-east-1"
    kind: SourceKind = SourceKind.MANIFEST

    def __post_init__(self) -> None:
        SourceKind.of_any(self.kind, "Dataset(kind=)", (SourceKind.MANIFEST, SourceKind.FOLDER))
        object.__setattr__(self, "uri", location(self.uri))
        _check_local(self.uri, "Dataset")

    def __bool__(self) -> bool:
        """A dataset is always true, even with no rows (`len` reads the manifest)."""
        return True

    def _manifest(self, what: str) -> None:
        if self.kind is SourceKind.FOLDER:
            raise TypeError(f"Dataset({self.uri!r}, kind=SourceKind.FOLDER).{what}: a folder of videos has no "
                            "manifest until it is indexed; index it with forebay.index.files to count or read its rows")

    def __len__(self) -> int:
        """Return the number of rows in the dataset's current manifest.

        Raises:
            TypeError: The dataset is a folder of videos (`SourceKind.FOLDER`), which has no manifest."""
        from forebay.annotations import dataset_rows

        self._manifest("__len__")
        return dataset_rows(self)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Yield every row's manifest record, in row order (the manifest is read once).

        Raises:
            TypeError: The dataset is a folder of videos (`SourceKind.FOLDER`), which has no manifest."""
        from forebay.annotations import _manifest_scalars

        self._manifest("__iter__")
        t = _manifest_scalars(self)
        cols = list(t.items())
        for r in range(t.num_rows):
            yield {c: (v[r].item() if hasattr(v[r], "item") else v[r]) for c, v in cols}

    def __getitem__(self, row: int) -> dict[str, Any]:
        """Return one row's manifest record: its `source` path or URL, label and other attributes.

        This reads the current manifest on each call. It is for looking at a few rows; for every row use
        [`attributes`][forebay.attributes] or [`sql`][forebay.Dataset.sql]. A record holds no decoded media:
        to look at a row's decoded image, run a one-row pipeline, for example
        `forebay.Pipeline(forebay.Plan(ds, global_batch_size=1, rows=[row], last=forebay.Last.PARTIAL)).image().to_numpy()`.

        Args:
            row: The row number; negative numbers count from the end.

        Returns:
            The row's scalar columns, by name.

        Raises:
            IndexError: `row` is out of range.
            TypeError: The dataset is a folder of videos (`SourceKind.FOLDER`), which has no manifest."""
        from forebay.annotations import _manifest_scalars

        self._manifest("__getitem__")
        t = _manifest_scalars(self)
        n = t.num_rows
        if not -n <= row < n:
            raise IndexError(f"{self.uri}: row {row} out of range for {n} rows")
        r = row % n
        return {c: (v[r].item() if hasattr(v[r], "item") else v[r]) for c, v in t.items()}

    @property
    def classes(self) -> list[str]:
        """Return the class names in label order: `classes[label]` is the name of label `label`.

        A path template with a label (`forebay.index.files(path=forebay.index.IMAGE_FOLDER)`) records each row's `label` (a code) and `class` (its directory
        name), as torchvision's `ImageFolder.classes`.

        Raises:
            ValueError: The manifest has no `label` and `class` columns.
            TypeError: The dataset is a folder of videos (`SourceKind.FOLDER`), which has no manifest."""
        from forebay.annotations import _manifest_scalars

        self._manifest("classes")
        t = _manifest_scalars(self)
        if "label" not in t or "class" not in t:
            raise ValueError(f"{self.uri}: the manifest has no label and class columns (a path template with a label "
                             "records them: forebay.index.files(..., path=forebay.index.IMAGE_FOLDER))")
        names: dict[int, str] = {}
        for code, name in zip(np.asarray(t["label"], np.int64).tolist(), t["class"]):
            names.setdefault(code, str(name))
        return [names.get(i, "") for i in range(max(names) + 1)] if names else []

    def manifest_path(self) -> str:
        """Return where the dataset's current manifest is: its newest version's penstock.

        Each version is one file, `_forebay/vNNNNNNNN.penstock`; the newest version is the highest number. A
        penstock is a ZIP archive of Arrow IPC tables (`rows.arrow`, `objects.arrow`, ...), each stored without
        ZIP compression, so Python's `zipfile` lists and reads them and any Arrow reader opens the tables."""
        from forebay.tools import _manifest as M

        return M.manifest_path(self.uri.rstrip("/") + "/_forebay", self.endpoint)

    def prune(self, keep: int = 1, min_age: datetime.timedelta = datetime.timedelta(days=1),
              dry_run: bool = False) -> list[tuple[str, int]]:
        """Delete old versions of the dataset's manifest, and what only they used.

        Every index, prime, annotation commit or `set_kinds` call publishes a new manifest version, and the old ones
        stay until they are deleted. This keeps the newest `keep` versions, and any version whose successor was
        published less than `min_age` ago: a job that opened that version may still be reading it. It also deletes
        what only the deleted versions used: media files and label tables forebay wrote into the dataset (under
        `data/` and `labels/`; files indexed in place are never deleted), a finished prime's working files, number
        claims below the oldest kept version, and staged versions a writer left behind.

        Args:
            keep: How many of the newest versions to keep (at least 1).
            min_age: How long a version stays after its successor was published.
            dry_run: List what would be deleted, and delete nothing.

        Returns:
            `(uri, bytes)` of each object deleted (or, with `dry_run`, that would be)."""
        from forebay.tools import _manifest as M

        return M.prune(self.uri, keep, min_age.total_seconds(), dry_run, self.endpoint)

    def sql(self, query: str, *params: str | int | float | bool | None) -> list[dict[str, Any]]:
        """Run a SQL query over the dataset's `labels` table and return the rows as dicts.

        `labels` has a `_row` column (the row number, as plans and pipelines count rows) and one column per
        attribute: the dataset's own labels and its annotation sets, categories as their names, tags as lists of
        names. A primed dataset stores it as Parquet (`labels/`); others build it from the manifest. The engine is
        DataFusion (`forebay.sql`).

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
    """An image pack: a local directory or `s3://bucket/prefix` (`images.pack` + `images.idx`).

    Args:
        uri: Local path or `s3://bucket/prefix`.
        endpoint: S3 endpoint URL for S3-compatible stores; `None`: AWS.
        region: S3 region.
        kind: Always `forebay.SourceKind.PACK`.

    Raises:
        ValueError: `uri` is a URL forebay does not read (local paths, `s3://` and `http(s)://` are read).
        FileNotFoundError: `uri` is a local path that does not exist."""

    uri: str
    endpoint: str | None = None
    region: str = "us-east-1"
    kind: SourceKind = SourceKind.PACK

    def __post_init__(self) -> None:
        object.__setattr__(self, "uri", location(self.uri))
        _check_local(self.uri, "Pack")


@dataclass(frozen=True)
class Segments:
    """Units of `len` seconds every `stride` seconds of every video.

    Long videos contribute more clips per epoch. A trailing remainder of at least `min_tail` seconds gets a
    final segment ending at the video's end.

    Args:
        len: Unit length in seconds.
        stride: Seconds between unit starts; `None`: `len` (back to back).
        min_tail: Shortest trailing remainder that gets a final segment; `None`: `len / 2`."""

    len: float
    stride: float | None = None
    min_tail: float | None = None

    def _args(self) -> tuple[float, float, float]:
        return (self.len, self.stride or self.len, self.len / 2 if self.min_tail is None else self.min_tail)


@dataclass(frozen=True)
class UnitTable:
    """List the units of a video dataset explicitly: for each unit, its video's row and its start and end in seconds.

    A unit can be a scene, an event, a captioned span or an episode. The plan draws clips from units instead of
    whole videos.

    Args:
        video: Each unit's video row.
        start: Each unit's start, in seconds.
        end: Each unit's end, in seconds.
        box: An optional crop box for each unit, `(x0, y0, x1, y1)` in source pixels, such as a face track's box
            over the unit's span. `.video(crop=forebay.VideoCrop.UNITS)` uses it.
        clamp: An optional span `(lo, hi)` for each unit, in seconds from the video's start. With
            `.video(offsets=)`, frames outside the span repeat its first or last frame and are marked as padding
            with -1 in `batch["frame"]`. This fits a LeRobot episode inside a video that holds several episodes."""

    video: tuple[int, ...]
    start: tuple[float, ...]
    end: tuple[float, ...]
    box: tuple[tuple[float, float, float, float], ...] | None = None
    clamp: tuple[tuple[float, float], ...] | None = None

    @classmethod
    def chunks(cls, ds: Dataset, frames: int, where: str | None = None) -> UnitTable:
        """Build units of `frames` frames, back to back, that cover every frame of every video exactly once.

        This is for evaluating over whole videos. With `Plan(units=..., shuffle=forebay.Shuffle.NONE,
        last=forebay.Last.PARTIAL)` and `.video(frames=frames, whole=True)`, the batches hold every frame of every video
        once, video by video in order. A video's last chunk is shorter, and its missing frames are padding, marked with
        -1 in `batch["frame"]`. Otherwise `batch["frame"]` gives each frame's index in its video.

        The chunks are cut from each video's frame count and frame rate in the manifest, with each boundary half a
        frame before the chunk's first frame, so the timestamps may drift by up to half a frame.

        Args:
            ds: The dataset of videos, indexed with frame counts: it needs `frames` and `fps` columns.
            frames: The frames per chunk.
            where: The videos to cover, as a `Plan(where=)` expression over the dataset's attributes. `None` covers
                every video.

        Returns:
            The unit table, video by video, with each video's chunks in time order.

        Raises:
            ValueError: `frames` is not positive, the manifest has no `frames` or `fps` column, or `where` keeps no
                video."""
        from forebay.spec import where_mask
        from forebay.tools.union import _read_manifest

        if frames < 1:
            raise ValueError(f"UnitTable.chunks(frames={frames}): must be positive")
        rows, _, _ = _read_manifest(ds.uri, getattr(ds, "endpoint", None))
        if "frames" not in rows or "fps" not in rows:
            raise ValueError(f"{ds.uri}: the manifest has no frames / fps columns (index the videos with "
                             "forebay.index.files to record them)")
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

    @classmethod
    def multiview(cls, ds: Dataset | Pack, clips: int = 5, crops: int = 3, frames: int = 16, stride: int = 1,
                  short: int = 224, column: str = "media") -> UnitTable:
        """Build the units for test-time multi-view evaluation, as mmaction2's `SampleFrames(test_mode=True)` with `ThreeCrop` or `CenterCrop`.

        For each video, Forebay places `clips` clips at the centres of equal parts of the frames, leaving room for a clip
        of `frames` frames at `stride`. Each clip gets `crops` square boxes, each the size of the short side. With 3
        crops, the boxes are the first, last and centre positions along the long side, as `ThreeCrop` after
        `Resize(-1, short)`; with 1, the centre. A clip that runs past a video's end repeats its last frame, where
        mmaction loops to the start.

        The units run in video order, and a unit's view number is `clip * crops + crop`. So
        `Plan(shuffle=forebay.Shuffle.NONE, global_batch_size=k * clips * crops, units=...)` with
        `.video(frames, stride, crop=forebay.VideoCrop.UNITS)` puts all of a video's views in one batch, and
        `batch["row"]` groups them.

        Args:
            ds: The dataset or pack of videos.
            clips: The clips per video.
            crops: The boxes per clip: 3, as `ThreeCrop`, or 1, the centre.
            frames: The frames per clip.
            stride: The source-frame stride within a clip.
            short: The short side the boxes are measured at, as in `Resize(-1, short)`.
            column: The video column, as `Pipeline.video(column=)`: its frame sizes place the boxes.

        Returns:
            The unit table, with a box for each unit.

        Raises:
            ValueError: `crops` is not 1 or 3."""
        if crops not in (1, 3):
            raise ValueError("multiview: crops 1 (centre) or 3 (ThreeCrop)")
        a = Pipeline(Plan(ds, global_batch_size=1)).video(column=column).attributes().values
        wh = _forebay.size_columns(column, list(a))
        if wh is None:
            raise ValueError(f"UnitTable.multiview: the dataset records no frame sizes of video column {column!r}")
        vid: list[int] = []
        st: list[float] = []
        en: list[float] = []
        box: list[tuple[float, float, float, float]] = []
        ori = frames * stride
        for v, (n, fps, w, h) in enumerate(zip(a["frames"], a["fps"], a[wh[0]], a[wh[1]])):
            n, w, h = int(n), int(w), int(h)
            avg = (n - ori + 1) / clips
            offs = [int(i * avg + avg / 2) if n > ori - 1 else 0 for i in range(clips)]
            sc = short / min(w, h)
            rw, rh = int(w * sc + 0.5), int(h * sc + 0.5)
            step = ((rw if rh == short else rh) - short) // 2
            along = [0, 2 * step, step] if crops == 3 else [step]
            for o in offs:
                for d in along:
                    x, y = (d, 0) if rh == short else (0, d)
                    vid.append(v)
                    st.append(o / fps)
                    en.append((o + (frames - 1) * stride + 1) / fps)  # exactly the clip: no slack to draw a start in
                    box.append((x / sc, y / sc, (x + short) / sc, (y + short) / sc))
        return cls(tuple(vid), tuple(st), tuple(en), tuple(box))


@dataclass(frozen=True)
class Order:
    """Give each epoch's samples explicitly, in delivery order, instead of a shuffle and weights. Pass it as `Plan.order`.

    `source` is either a fixed sequence, used for every epoch, or a function `source(epoch, rng, attrs)` that
    returns each epoch's sequence. The entries are rows. On a plan with `units=`, they are unit ids instead:
    indexes into the `UnitTable`, or the units of `Intervals` or `TimeWindows`. An entry may repeat, and rows may be
    left out. The rest of the plan applies unchanged: steps of `batch` entries, the rank slices, `last`, resume
    and `plan_view`.

    The function must depend only on its arguments. Every data-parallel rank calls it independently, a resumed
    run calls it again, and the lanes call it before the epoch starts. `rng` is a NumPy generator seeded by
    `(Plan.seed, epoch)`. `attrs` holds the planned units' attributes: those of `Pipeline.attributes()`, or of
    `Pipeline.unit_attributes()` for units. For a `UnitTable`, each unit carries its video's attributes and the
    table's `row`, `start` and `end`.

    Args:
        source: The sequence, or the function that returns each epoch's sequence.
        keys: Read the entries as row keys instead of rows: each row's `source` path or `id`, as given by
            [`row_keys`][forebay.row_keys]. See `from_keys`.

    Examples:
        A curriculum, easy rows first, harder ones added each epoch:

            def curriculum(epoch, rng, attrs):
                d = attrs["difficulty"]
                return rng.permutation(np.flatnonzero(d <= np.quantile(d, min(1, 0.3 + 0.1 * epoch))))

            forebay.Plan(ds, global_batch_size=256, order=forebay.Order(curriculum))"""

    source: "Callable[[int, Any, Attributes | UnitAttributes], Sequence[Any] | NDArray] | Sequence[Any] | NDArray"
    keys: bool = False

    @classmethod
    def from_keys(cls, source: "Callable[[int, Any, Attributes | UnitAttributes], Sequence[Any]] | Sequence[Any]"
                  ) -> Order:
        """Build an order whose entries are row keys (paths or ids, as `row_keys` gives them), not rows.

        For an order made elsewhere: another tool's sampled file list, a recorded order. Each key must name
        a row of the dataset (`KeyError` otherwise, at the epoch that has it).

        Args:
            source: The keys, or a function `(epoch, rng, attrs)` returning each epoch's.

        Returns:
            The order."""
        return cls(source, keys=True)


def _count(v: object) -> int:
    """A batch's `failures` / `skipped` count: an int, or 0 for anything else (a user column of that name)."""
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return int(v)
    return 0


def _check_source(source: object) -> None:
    """Raise TypeError naming the fix for a `Plan` source that is not a `Dataset` or `Pack`."""
    if isinstance(source, (Dataset, Pack)):
        return
    if isinstance(source, (str, os.PathLike)):
        raise TypeError(f"Plan(source={str(source)!r}): pass forebay.Dataset({str(source)!r})")
    root = getattr(source, "root", None)
    if isinstance(root, (str, os.PathLike)):
        raise TypeError(f"Plan(source=): {type(source).__name__} is not a forebay dataset. Index its files once with "
                        f"forebay.index.files(out, \"{root}/**/*.jpg\", path=forebay.index.IMAGE_FOLDER) and pass "
                        "forebay.Dataset(out)")
    raise TypeError(f"Plan(source=): expected a forebay.Dataset or forebay.Pack, got {type(source).__name__}. "
                    "Index the data once with forebay.index (files, shards or records) and pass forebay.Dataset(out)")


#: Keyword arguments of torch's DataLoader that `Plan` spells differently, and what to pass instead.
_PLAN_TORCH_ARGS = {
    "batch_size": "pass global_batch_size=, the batch over all ranks (batch_size x world_size)",
    "batch": "pass global_batch_size=, the batch over all ranks",
    "drop_last": "pass last=forebay.Last.DROP for drop_last=True, last=forebay.Last.PARTIAL for drop_last=False",
    "sampler": "pass weights=, rows= or order= (forebay.Order)",
    "batch_sampler": "pass order= (forebay.Order) with global_batch_size=",
    "generator": "pass seed=",
    "num_workers": "threads are a runtime setting, forebay.Tuning(loader=forebay.tuning.Loader(threads=)), "
                   "measured by forebay.tune",
    "pin_memory": "batches arrive on the output device that .to_torch(device) names",
    "collate_fn": "batches are dicts; per-batch code goes in Pipeline.map",
    "num_replicas": "pass world_size=",
}


def _torch_keyword_hints[T: type](cls: T) -> T:
    """Wrap `cls.__init__` so torch DataLoader keywords raise a TypeError that names forebay's spelling."""
    init: Callable[..., None] = vars(cls)["__init__"]

    @functools.wraps(init)
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        for k in kwargs:
            if k in _PLAN_TORCH_ARGS:
                raise TypeError(f"{cls.__name__}() takes no {k}=: {_PLAN_TORCH_ARGS[k]}")
        init(self, *args, **kwargs)

    setattr(cls, "__init__", __init__)
    return cls


@_torch_keyword_hints
@dataclass(frozen=True)
class Plan:
    """Select the samples for each training step.

    A plan defines the global sample sequence. Each data-parallel rank reads its
    slice of the same global batch. Use the seed to reproduce a sequence, or supply
    an explicit [`Order`][forebay.Order] to specify it yourself.

    Args:
        source: Dataset or image pack to sample.
        global_batch_size: The batch over all ranks. For a full step, each of `world_size` ranks reads
            `global_batch_size // world_size` consecutive items (`local_batch_size`).
        seed: Seed for sample order and per-sample random draws.
        shuffle: `Shuffle.GLOBAL` draws a fresh permutation each epoch. `Shuffle.NONE`
            reads in storage order. `Runs(k)` and `Blocks(b, w)` group nearby rows.
            Contiguous ranges in the same storage object can share a read.
        world_size: The data-parallel ranks that share each step (`forebay.data_parallel` gives it for a
            DeviceMesh).
        rank: This process's data-parallel rank, from 0 to `world_size - 1`.
        units: Sampling unit for video. By default each video is one unit. Use `Segments`
            or `UnitTable` to divide videos into clips, or `Intervals` and `TimeWindows` to
            sample annotations. Annotated units inherit the video's attributes and add the
            interval's columns and duration in seconds.
        weights: Expected occurrences per epoch. For video, each unit inherits its video's
            weight. For windowed image sampling, weights apply to rows. Fractions are allowed.
            Combine `Balance`, `Mixture`, `RepeatFactor` or `Weight` terms by multiplying them.
        window: Read adjacent image rows into a pool and compose batches from the pool.
            [`StorageWindow`][forebay.StorageWindow] controls the pool size and how often a read can be reused.
        rule: Constraint on batches composed from a window. Use `Distinct`, `Homogeneous`
            or `PerBatch` to constrain labels or another attribute. The rule's policy
            determines what happens when a sample would break the constraint.
        where: Filter expression over dataset or annotation attributes, for example
            `"split == 'train' and quality > 0.3"`.
        rows: Row numbers, an Arrow table with a `_row` column, or a mapping containing
            that column. This selects membership. Repeated numbers select the row once.
            Forebay combines the selection with `where` and orders it according to the plan.
            For `Dataset.sql()` results, pass `[row["_row"] for row in results]`.
        epoch_size: Target number of sample occurrences per epoch. With weights, scales
            their total to this size. By default the selected rows and their weights
            determine the epoch size.
        last: How to handle a short final step. `Last.WRAP` fills the batch, `DROP` omits
            the short step, and `PARTIAL` delivers the remaining samples.
            See [`Last`][forebay.options.Last] for window plans and rank boundaries.
        draws: Which uses of a row look the same. `Draws.PER_USE` (the default) augments every use afresh: each
            repeat of a weighted row, and each epoch. `PER_EPOCH` gives a row's uses within an epoch the same crop,
            flip and augmentation parameters, so its repeats are exact; `PER_ROW` gives them in every epoch, a fixed
            augmentation per row. Ops that combine samples (mixup, CutMix, mosaic) still pair them with other
            samples of the batch. Batches carry each sample's draw key as `batch["draw"]`.
        order: Explicit sequence of units per epoch. Incompatible with a custom shuffle,
            weights, filters, row selection, epoch size, window, batch rule or `Segments`.

    Raises:
        TypeError: An option or sampling specification has the wrong type, `source` is not a `Dataset` or
            `Pack`, or a torch `DataLoader` keyword such as `batch_size` is passed (the message names forebay's).
        ValueError: The batch or epoch size is invalid, the rank is out of range,
            or an explicit order conflicts with another sampling option."""

    source: Dataset | Pack
    global_batch_size: int = 256
    seed: int = 0
    shuffle: "Shuffle | Runs | Blocks" = Shuffle.GLOBAL
    world_size: int = 1
    rank: int = 0
    units: "Segments | UnitTable | Intervals | TimeWindows | None" = None
    weights: "Sequence[float] | Term | None" = None
    window: "StorageWindow | None" = None
    rule: "Rule | None" = None
    where: str | None = None
    rows: Any = None
    epoch_size: float | None = None
    last: Last = Last.WRAP
    order: Order | None = None
    draws: Draws = Draws.PER_USE

    def __post_init__(self) -> None:
        from forebay.spec import Rule

        _check_source(self.source)
        shuffle_of(self.shuffle)
        check_option(self.rule, (Rule, type(None)), "Plan(rule=)")
        check_option(self.last, (Last,), "Plan(last=)")
        check_option(self.draws, (Draws,), "Plan(draws=)")
        if self.global_batch_size < 1:
            raise ValueError(f"Plan(global_batch_size={self.global_batch_size}): the batch must be positive")
        size, r = self.world_size, self.rank
        if size < 1 or not 0 <= r < size:
            raise ValueError(f"Plan(world_size={size}, rank={r}): rank must satisfy 0 <= rank < world_size")
        if self.epoch_size is not None and not self.epoch_size > 0:
            raise ValueError(f"Plan(epoch_size={self.epoch_size}): must be positive")
        check_option(self.order, (Order, type(None)), "Plan(order=)")
        if self.order is not None:
            clash = [n for n, v in (("weights", self.weights), ("where", self.where), ("rows", self.rows),
                                    ("epoch_size", self.epoch_size),
                                    ("window", self.window), ("rule", self.rule)) if v is not None]
            if self.shuffle is not Shuffle.GLOBAL:
                clash.append("shuffle")
            if isinstance(self.units, Segments):
                raise ValueError("Plan(order=) over Segments: give the units as a UnitTable (the order indexes it)")
            if clash:
                raise ValueError(f"Plan(order=) sets each epoch's sequence; {', '.join(clash)} do not apply with it "
                                 "(filter, weight or shuffle inside the order)")
            if self.order.keys and self.units is not None:
                raise ValueError("Order.from_keys names rows; a plan with units= takes unit ids")

    def __getstate__(self) -> dict[str, Any]:
        """Pickle a plan (format version 2): its fields, the dataset by location (no credentials).

        Raises:
            TypeError: The plan's `Order` is a Python function: forebay does not serialize Python functions."""
        if self.order is not None and callable(self.order.source):
            raise TypeError("forebay does not serialize Python functions: this Plan's Order is a function "
                            f"({getattr(self.order.source, '__qualname__', self.order.source)!r}); build the plan "
                            "again with the function instead of pickling it")
        return {"version": 2, "fields": {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Unpickle a plan written by `__getstate__`.

        Raises:
            ValueError: The pickle is from an unknown format version."""
        if state.get("version") != 2:
            raise ValueError(f"forebay.Plan: pickle format version {state.get('version')!r}; this forebay reads "
                             "version 2 (re-create the plan)")
        for name, value in state["fields"].items():
            object.__setattr__(self, name, value)

    @property
    def local_batch_size(self) -> int:
        """This rank's batch: `global_batch_size // world_size`.

        Raises:
            ValueError: `global_batch_size` is not divisible by `world_size`.
        """
        if self.global_batch_size % self.world_size:
            raise ValueError(f"global_batch_size {self.global_batch_size} is not divisible by world_size "
                             f"{self.world_size}")
        return self.global_batch_size // self.world_size


_NARROWABLE = tuple(getattr(_forebay, c) for c in ("GpuTensor", "HostTensor") if hasattr(_forebay, c))


def _derived(key: str, declared: set[str]) -> bool:
    """Whether a key is one lane's copy of a declared key, `<column>.<key>` (several cameras or image lanes)."""
    column, dot, rest = key.rpartition(".")
    return bool(dot) and rest in declared and (column in declared or column == "tensors")


def _forebay_stage(f: object) -> bool:
    """Whether a map stage is one of forebay's own (its keys are covered by forebay's tests, not checked per run)."""
    mod = getattr(f, "__module__", None) or type(f).__module__
    return mod == "forebay" or mod.startswith("forebay.")


def _check_stage_keys(f: object, before: Mapping[str, object], out: object, owned: Mapping[str, str]) -> None:
    """Raise when a user stage removed or replaced a key forebay wrote (its first batch).

    Raises:
        RuntimeError: The stage's batch lacks one of the keys, or holds another value under it."""
    if not isinstance(out, dict):
        return  # (a stage that returns another type ends the pipeline's dict batches: nothing to keep)
    name = getattr(f, "__qualname__", type(f).__qualname__)
    for k, v in before.items():
        if k not in out:
            raise RuntimeError(f"forebay: the map stage {name} removed batch[{k!r}], which forebay writes "
                               f"({owned[k]}): keep it in the batch it returns")
        if out[k] is not v:
            raise RuntimeError(f"forebay: the map stage {name} replaced batch[{k!r}], which forebay writes "
                               f"({owned[k]}): put its values under another key")


def _narrow(b: dict[str, Any], n: int, local: int, ragged: Mapping[str, str] | None = None) -> dict[str, Any]:
    """`b` with every per-item value (leading dimension `local`) cut to its first `n` items (views).

    `ragged`: {offsets key: values key} of list outputs whose padding items hold empty lists: the offsets are cut
    to the first `n` items' (`n + 1`, or `n * k + 1` for `k` lists per item, as a clip's frames) and the values
    kept whole."""
    out: dict[str, Any] = {}
    ragged = ragged or {}
    values = set(ragged.values())
    for k, v in b.items():
        if k in ragged:
            per = max(1, (v.shape[0] - 1) // local)  # (lists per item; offsets of fewer items are cut as items)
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


@dataclass(frozen=True)
class StorageWindow:
    """Window plan settings: blocks of about `block_mb` of storage-adjacent rows are read whole into a pool.

    A window is up to `pool_mb` of compressed blocks; batches are composed from the rows of the current window,
    and each read can serve a row up to `reuse` times, so oversampling costs reuse instead of reads.
    Deterministic: `plan_view()` shows every batch. The lane holds the previous, current and two prefetching
    windows: its host memory is [`memory_mb`][forebay.StorageWindow.memory_mb], about four pools.

    Args:
        reuse: Most times one read serves a row.
        pool_mb: Size of one window, MB of compressed bytes (the rows a batch is composed from).
        block_mb: Size of a block of adjacent rows read whole, MB.

    A GPU decoded pool for window plans is a speed knob: `forebay.Tuning(image=forebay.tuning.Image(gpu_pool_mb=))`."""

    reuse: int = 4
    pool_mb: int = 256
    block_mb: int = 16

    @property
    def memory_mb(self) -> int:
        """Host memory the lane's window reader holds, MB.

        `4 x (pool_mb + block_mb) + 2 x block_mb`, at least 256 (compressed bytes; decoding happens per
        batch)."""
        return max(256, 4 * (self.pool_mb + self.block_mb) + 2 * self.block_mb)


@dataclass(frozen=True)
class Pixels:
    """The samples `Pipeline.image` delivers for each pixel: how many channels, of which dtype.

    The default, three uint8 channels, is RGB. Any other layout decodes each image whole on the decode threads and
    crops and resizes it at that layout, so 16-bit and multi-band images (TIFF, PNG, JPEG 2000) keep their samples.

    Args:
        channels: Channels per pixel, or `None` for the number the images store, read from the first image's header
            when the pipeline is built (an image that stores a different number fails to decode). Grey is repeated
            into three colour channels, and an alpha channel is added (opaque) or dropped to reach the count. A
            colour image never becomes grey, and extra bands are never dropped: those fail to decode.
        dtype: `forebay.DType.UINT8`, `UINT16` or `FLOAT32`. 16-bit samples keep their values as `UINT16` and
            their high byte as `UINT8`; 8-bit samples become `UINT16` scaled by 257. `FLOAT32` keeps the stored
            values (0 to 255 for 8-bit images, 0 to 65535 for 16-bit ones, floats as stored), and float images
            convert to the integer dtypes rounded and clamped.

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

    def _wire(self, channels: int) -> tuple[int, str] | None:
        """The lane's wire form, with `channels` resolved: None for 8-bit RGB."""
        if channels == 3 and self.dtype is DType.UINT8:
            return None
        return channels, _PIXEL_DTYPES[self.dtype]


_PIXEL_DTYPES = {DType.UINT8: "u8", DType.UINT16: "u16", DType.FLOAT32: "f32"}


@dataclass(frozen=True)
class _Image:
    #: None: the stored size (no transform sized the column), resolved when the pipeline is built.
    size: tuple[int, int] | None = None
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    flip: bool = True
    dct_scaling: bool = True
    resize: ResizeOn = ResizeOn.AUTO
    clips: Clips | None = None
    format: ImageFormat = ImageFormat.AUTO
    decompress: Decompress = Decompress.AUTO
    crop: Crop = Crop.RANDOM_RESIZED
    crop_resize: tuple[int, ...] | None = None
    letterbox: bool = False
    buckets: tuple[tuple[int, int], ...] | None = None
    bucket_of: Sequence[int] | NDArray | str | None = None
    column: str = "image"
    jpeg: Jpeg = Jpeg.CPU
    interpolation: Interpolation = Interpolation.BILINEAR
    #: jpeg=forebay.Jpeg.HARDWARE: the share of items the JPEG engine decodes (by stream position; part of the spec).
    jpeg_share: float = 0.25
    #: A transform chain sized the column (forebay.sizing.fuse); a second one may not.
    sized: bool = False
    #: The transforms that sized it, for messages.
    sized_by: str = ""
    #: CenterCrop alone: the centre of the stored size (crop_resize filled in when the pipeline is built).
    stored_crop: bool = False
    pixels: Pixels = Pixels()
    jpeg2000: Jpeg2000 = Jpeg2000.CPU
    tiff: Tiff = Tiff.CPU


@dataclass(frozen=True)
class Budget:
    """Batch audio clips by a budget of seconds rather than a fixed count, as Lhotse's DynamicBucketingSampler and NeMo do.

    Each batch holds as many clips from one duration bucket as fit in `seconds`, so the batch size varies from step
    to step and from rank to rank, where each rank takes its own batch of a step. Like every plan, the batches are
    deterministic and resumable. A rank's batch holds at most `Plan.local_batch_size` clips (`global_batch_size //
    world_size`), so the batches depend on the world size: a checkpoint resumes on the world size it was saved on,
    and `load_state_dict` refuses it on another. Pass it as
    `Pipeline.audio(budget=)`.

    Args:
        seconds: The budget for each batch. With `padded=True`, the default and Lhotse's `TimeConstraint`, a batch
            costs its number of clips multiplied by its longest clip's seconds. With `padded=False`, it costs the
            sum of its clips' seconds.
        quadratic: With `quadratic` set to `q`, a clip of `d` seconds counts as `d + d^2 / q`, which favours fewer
            long clips, as attention costs grow quadratically.
        bucket_seconds: A budget for each bucket, used instead of `seconds`.
        flush_epochs: At the end of an epoch, deliver the leftover clips of each bucket as partial batches, as kohya's
            sd-scripts does, instead of keeping them until their bucket fills. With several ranks a step then never
            spans two epochs: a rank whose share of an epoch's last step runs past the epoch gets an empty batch,
            so every rank runs every step and each clip is delivered once.
        padded: Cost a batch as its clips times its longest clip (`True`), or as its summed seconds (`False`)."""

    seconds: float
    quadratic: float | None = None
    bucket_seconds: tuple[float, ...] | None = None
    flush_epochs: bool = False
    padded: bool = True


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
    align: Align = Align.RANDOM
    short: Short = Short.PAD
    buckets: tuple[tuple[int, int, int], ...] | None = None
    sample_buckets: tuple[int, ...] | None = None
    decode: VideoDecode = VideoDecode.AUTO
    crop: VideoCrop | Sequence[Sequence[float]] | None = None
    crop_jitter: tuple[float, float] = (0.0, 0.0)
    fit: Fit = Fit.SQUASH
    pad: tuple[int, int, int] | None = None
    #: A transform chain sized the column; a second one may not.
    sized: bool = False
    audio_rate: int | None = None
    audio_channels: int = 1
    audio_seconds: float | None = None
    # Tensor columns per clip: (column, rows per second or None: the row's tensor from its start, seconds per clip
    # or None: frames / fps, dtype, shape of the item: (rows, *row))
    feats: "tuple[tuple[str, float | None, float | None, DType, tuple[int, ...]], ...]" = ()
    offsets: tuple[float, ...] | None = None
    spread: float | None = None
    whole: bool = False
    column: str = "media"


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
    decompress: Decompress = Decompress.AUTO



#: The token lane's source code of a row in no stream (`Plan(rows=)` leaves it out).
_UNSELECTED = (1 << 32) - 1


#: Every iterator a Pipeline handed out that may still be running (weak: a closed or freed one drops out).
_LIVE_ITERATORS: weakref.WeakSet[Generator[Any, None, None]] = weakref.WeakSet()


@atexit.register
def _close_live_iterators() -> None:
    """Close the iterators still open at interpreter exit.

    Closing runs their cleanup (the lanes stop and their native threads are joined) while the interpreter is still
    whole; native threads left running into interpreter teardown abort the process."""
    for g in list(_LIVE_ITERATORS):
        with contextlib.suppress(Exception):
            g.close()


def _check_rule_feasible(rule: Rule, groups: NDArray, batch: int) -> None:
    """Fail (`STRICT`) or warn (`CARRY` / `RELAX`) when no batch can satisfy `rule` over these groups.

    Raises:
        ValueError: A `STRICT` rule needs more distinct values in a batch than the kept rows have."""
    import warnings

    n = len(np.unique(groups))
    need = batch if isinstance(rule, Distinct) else batch // rule.k if isinstance(rule, PerBatch) else 0
    if n >= need:
        return
    msg = (f"{type(rule).__name__}(attr={rule.attr!r}) needs {need} distinct values per batch of {batch}, but the "
           f"kept rows have {n}")
    if rule.policy is RulePolicy.STRICT:
        raise ValueError(msg + ": no batch can satisfy it")
    warnings.warn(msg + f": batches will break the rule ({rule.policy!r})", stacklevel=4)

@dataclass(frozen=True, repr=False)
class Pipeline:
    """Build and run a sequence of decoding and processing steps for a plan.

    Construct a pipeline with `forebay.Pipeline(plan)`. Add an input such as
    [`image`][forebay.Pipeline.image] or [`video`][forebay.Pipeline.video], then
    choose the transforms and output library. Each builder returns a new pipeline.
    Iteration yields `(step, batch)` pairs and continues across epoch boundaries.
    Use [`epoch`][forebay.Pipeline.epoch] to read a single epoch.

    Args:
        plan: Selects the samples for each global step and the portion assigned to this rank."""

    plan: Plan
    _image: _Image | None = None
    _video: _Video | None = None
    #: Further video columns (cameras) over the same plan: .video(column=...) again.
    _more_videos: tuple[_Video, ...] = ()
    _audio: _Audio | None = None
    #: .tensor() columns: (name, dtype, shape, ragged, decompress).
    _tensors: tuple[tuple[str, DType, list[int], bool, Decompress], ...] = ()
    _patches: _Patches | None = None
    _python: _Python | None = None
    _tokens: _Tokens | None = None
    #: .raw_bytes() columns: their own lane (as .python with BytesOf when alone; in lockstep with image / tensor lanes).
    _bytes: tuple[str, ...] = ()
    #: Further image lanes (.image(column=...) on other blob columns), combined per step.
    _more_images: tuple[_Image, ...] = ()
    _manifest: str | None = None
    #: The CUDA device batches are made on; None: the CPU (host batches, no CUDA: the default until a to_*()).
    _device: int | None = None
    #: The array library batches are handed to: "torch" (to_torch), "jax" (to_jax), "dlpack" (to_dlpack: forebay's
    #: own tensors) or "numpy" (to_numpy: host arrays; the default).
    _library: str = "numpy"
    #: Decode / worker threads per lane; None: this machine's cores (forebay.host.cores()) - see _worker_threads.
    _threads: int | None = None
    _lookahead: int = 4
    _max_batches_out: int = 4
    _io_limit: int = 16
    _tuning: Tuning | None = None
    #: Multi-lane pipelines on window plans: every lane cuts window blocks by these per-row bytes
    #: (the rows' total over all the lanes' columns), so all plan the same windows.
    _window_lens: tuple[int, ...] | None = None
    #: prime.block_plan's choice for a primed pipeline: (Window, its tradeoffs row), or None.
    _prime_plan: tuple[StorageWindow | None, TradeoffRow, dict[str, float]] | None = None
    #: Batches gathered and mapped ahead on helper threads (0: inline, on the consumer's thread).
    _prefetch: int | None = None
    #: Resume point (configuration: set by load_state_dict, kept by derived
    #: pipelines): the first step, and the position in this rank's item stream it starts at (None:
    #: step x batch; differs once unreadable items were skipped).
    _start_step: int = 0
    _start_position: int | None = None
    #: load_state_dict's step, until an iteration starts from it: the epoch(e) that holds it continues from it (kept
    #: by builder calls, as the start is).
    _resume_step: int | None = None
    #: The data-parallel world size the loaded state was saved under (None: no state loaded, or it names none).
    _resume_ranks: int | None = None
    _devices: tuple[int, ...] = ()
    #: The .map stages (batch -> batch): fn, Augment, Geometric, Text, ...
    _maps: tuple[Callable[[Batch], Batch], ...] = ()
    _fields: tuple[str, ...] = ()
    _map_overlap: bool = True
    _max_failures: int | None = None
    _max_failure_rate: float | None = None
    _failed_step: FailedStep = FailedStep.RAISE
    #: Run-time state: iteration progress (step, position, stats) and caches derived from this
    #: configuration (planner, buckets, units). Not an init field, so every pipeline a builder method
    #: derives (dataclasses.replace) starts with its own: it neither resumes at the parent's progress
    #: nor reuses caches of another configuration.
    #: (Any: stats, the planner, caches of attributes / buckets / units: keys of different types.)
    _state: dict[str, Any] = field(default_factory=dict, init=False, compare=False, repr=False)

    if TYPE_CHECKING:
        # (the public constructor: the other fields are the builder methods' state, set through dataclasses.replace)
        def __init__(self, plan: Plan) -> None: ...

    def __repr__(self) -> str:
        src = self.plan.source
        lanes = [f"{k}({m.column!r})" for k, ms in (("image", [self._image, *self._more_images]),
                                                    ("video", [self._video, *self._more_videos]))
                 for m in ms if m is not None]
        lanes += ["audio()"] * (self._audio is not None) + [f"tensor({t[0]!r})" for t in self._tensors]
        alone = not self._has_lane()  # (fields alone: the rows lane)
        eng = self._engine()
        lanes += ["patches()"] * (self._patches is not None)
        lanes += ([eng.label()] if eng is not None else ["python()"] * (self._python is not None and not alone))
        lanes += [f"fields({', '.join(map(repr, self._fields))})"] * (alone and bool(self._fields))
        if self._tokens is not None:
            lanes.append(f"tokens({self._tokens.seq_len})")
        stages = [type(f).__name__ for f in self._maps]
        out = {"numpy": "to_numpy()", "torch": "to_torch", "jax": "to_jax", "dlpack": "to_dlpack"}[self._library]
        if self._library != "numpy":
            out += f"({'cpu' if self._device is None else f'cuda:{self._device}'})"
        return (f"forebay.Pipeline({type(src).__name__}({getattr(src, 'uri', src)!r}), "
                f"global_batch_size={self.plan.global_batch_size}, lanes=[{', '.join(lanes)}], stages={stages}, output={out})")

    def image(self, column: str = "image", format: ImageFormat = ImageFormat.AUTO,
              decompress: Decompress = Decompress.AUTO, jpeg: Jpeg = Jpeg.CPU, jpeg_share: float = 0.25,
              resize_on: ResizeOn = ResizeOn.AUTO, dct_scaling: bool = True, clips: Clips | None = None,
              buckets: Sequence[Sequence[int]] | None = None,
              bucket_of: Sequence[int] | NDArray | str | None = None, pixels: Pixels | None = None,
              jpeg2000: Jpeg2000 = Jpeg2000.CPU, tiff: Tiff = Tiff.CPU) -> Pipeline:
        """Read an image column and add its decoded images to each batch.

        Each batch holds an array of shape `(B, C, H, W)` in `batch[column]`, where `B` is the number of images on
        this device: uint8 RGB (`C` = 3) by default, or the channels and dtype of `pixels`. Reading changes nothing: the images keep their stored size, so they must all be
        stored at one size, checked from the dataset's `width` and `height` when the pipeline is built. To size,
        crop or flip them, open a [`transform`][forebay.Pipeline.transform] chain with a sizing transform such as
        `forebay.Resize` or `forebay.RandomResizedCrop`; forebay runs it inside the decoder. Call `image` again
        with a different column to read aligned image pairs.

        Args:
            column: Name of the encoded image column and its output key.
            format: `ImageFormat.AUTO` detects the encoded image format. Select `FBZC` for images stored with
                Forebay's lossless blob encoding.
            decompress: Where to decompress FBZC blobs. `AUTO` uses nvCOMP when available on CUDA.
            jpeg: `Jpeg.CPU` decodes on CPU threads. `GPU` uses nvJPEG and `HARDWARE` sends a share of the batch
                to nvJPEG's batched decoder. Both nvJPEG modes resize on the GPU. Unsupported JPEGs fall back to CPU
                decoding.
            jpeg_share: Fraction in `[0, 1]` assigned to the batched decoder in `HARDWARE` mode. The assignment is
                deterministic and can affect pixel values through decoder rounding.
            resize_on: Where the decoder resamples: `ResizeOn.AUTO` on the output device, `CPU` before the upload,
                `GPU` on CUDA.
            dct_scaling: Allow the CPU JPEG decoder to downsample large crops while decoding.
            clips: Read consecutive image rows as a video clip. Each item contains `T` frames cropped to its unit's
                box, giving `(B, T, 3, H, W)`; a `forebay.Resize((height, width))` transform sets `H` and `W`. See
                [`Clips`][forebay.Clips] for window selection, extra columns and crop jitter.
            buckets: Output `(height, width)` pairs for variable-size batches: each batch has one of these shapes.
                By default Forebay picks the nearest aspect ratio using the dataset's width and height attributes.
                The sizing transform then takes no size, as in `forebay.Resize(None, fit=forebay.Fit.COVER)`; with
                none, each image is stretched to its bucket's shape.
            bucket_of: Bucket indices by row, or the name of an attribute containing them. Overrides aspect-ratio
                assignment.
            pixels: The channels and dtype of each pixel ([`Pixels`][forebay.Pixels]); by default 8-bit RGB. Other
                layouts need the CPU JPEG decoder, the `AUTO` format and no clips, and take only sizing and
                geometric transforms and `Normalize`.
            jpeg2000: `Jpeg2000.CPU` decodes JPEG 2000 images on the decode threads. `GPU` uses nvJPEG2000 (from
                `pip install nvidia-nvjpeg2k-cu13`), decoding only a random resized crop's region; it needs a CUDA
                device and GPU resampling, and images it cannot write in the lane's pixels go to the CPU.
            tiff: `Tiff.CPU` decodes TIFF images on the decode threads. `GPU` uses nvTIFF (from
                `pip install nvidia-nvtiff-cu13 nvidia-libnvcomp-cu13`) for LZW, deflate, PackBits and uncompressed
                images, decoding only a random resized crop's region, with the same requirements and fallback as
                `jpeg2000`.

        Returns:
            A pipeline that reads the selected image column.

        Raises:
            TypeError: A decoder option has the wrong type, `clips` is not a `Clips` instance, or `pixels` is not a
                `Pixels` instance.
            ValueError: `jpeg_share` is outside its range, an nvJPEG decoder is combined with CPU resampling, or
                `pixels` other than 8-bit RGB is combined with an nvJPEG decoder, FBZC or clips."""
        resize_on = ResizeOn.of(resize_on, "Pipeline.image(resize_on=)")
        format = ImageFormat.of(format, "Pipeline.image(format=)")
        decompress = Decompress.of(decompress, "Pipeline.image(decompress=)")
        jpeg = Jpeg.of(jpeg, "Pipeline.image(jpeg=)")
        jpeg2000 = Jpeg2000.of(jpeg2000, "Pipeline.image(jpeg2000=)")
        tiff = Tiff.of(tiff, "Pipeline.image(tiff=)")
        for gpu, what in ((jpeg2000 is Jpeg2000.GPU, "jpeg2000=forebay.Jpeg2000.GPU"), (tiff is Tiff.GPU, "tiff=forebay.Tiff.GPU")):
            if gpu and resize_on is ResizeOn.CPU:
                raise ValueError(f"{what} needs resize_on=forebay.ResizeOn.GPU")
        if not 0.0 <= jpeg_share <= 1.0:
            raise ValueError("jpeg_share: a fraction in [0, 1]")
        if jpeg is not Jpeg.CPU and resize_on is ResizeOn.CPU:
            raise ValueError(f"jpeg={jpeg!r} needs resize_on=forebay.ResizeOn.GPU")
        if clips is not None:
            if not isinstance(clips, Clips):
                raise TypeError(f"Pipeline.image(clips=): expected forebay.Clips (got {type(clips).__name__})")
            clips = clips.windowed()
        pixels = Pixels() if pixels is None else pixels
        if not isinstance(pixels, Pixels):
            raise TypeError(f"Pipeline.image(pixels=): expected forebay.Pixels (got {type(pixels).__name__})")
        if not pixels.rgb8:
            for bad, why in ((jpeg is not Jpeg.CPU, f"jpeg={jpeg!r}"), (format is not ImageFormat.AUTO, "FBZC"),
                             (clips is not None, "clips")):
                if bad:
                    raise ValueError(f"Pipeline.image(pixels={pixels!r}): {why} decodes 8-bit RGB only")
        bk = None if buckets is None else tuple((int(h), int(w)) for h, w in buckets)
        # (no transform yet: the stored size (None, resolved when the pipeline is built), or the largest bucket)
        size = None if bk is None else (max(h for h, _ in bk), max(w for _, w in bk))
        spec = _Image(size, (0.08, 1.0), (3 / 4, 4 / 3), False, dct_scaling, resize_on, clips, format, decompress,
                      Crop.NONE, None, False, bk, bucket_of, column, jpeg, Interpolation.BILINEAR,
                      float(jpeg_share), pixels=pixels, jpeg2000=jpeg2000, tiff=tiff)
        p = self._without_implicit_lane()
        if p._image is not None and p._image.column != column:
            if any(m.column == column for m in p._more_images):
                return replace(p, _more_images=tuple(spec if m.column == column else m for m in p._more_images))
            return replace(p, _more_images=p._more_images + (spec,))
        return replace(p, _image=spec)

    def _sized(self, im: _Image, fused: Fused) -> _Image:
        """`im` with a transform chain's opening sizing run (forebay.sizing.fuse) as its decoder settings."""
        what = ", ".join(type(o).__name__ for o in fused.ops)
        if im.sized:
            raise ValueError(f"transform: {what}: column {im.column!r} is sized already; one chain sizes it")
        size = fused.size
        if im.buckets is not None:
            if size is not None:
                raise ValueError(f"transform: {what}: with Pipeline.image(buckets=) each batch's shape is its "
                                 f"bucket's: give the sizing transform no size, as in forebay.Resize(None)")
            size = im.size
        elif size is None:
            raise ValueError(f"transform: {what}: a size, or Pipeline.image(buckets=)")
        if fused.fill is not None:
            raise ValueError(f"transform: {what}: images letterbox in black; fill= is for video")
        if im.clips is not None and (fused.crop is not Crop.NONE or fused.letterbox):
            raise ValueError(f"transform: {what}: image clips are cropped to their units' boxes; size them with "
                             f"forebay.Resize((height, width))")
        crop = Crop.RANDOM_RESIZED if im.clips is not None else fused.crop  # (clips: the lane's clip-box mode)
        return replace(im, size=size, crop=crop, crop_resize=fused.crop_resize, letterbox=fused.letterbox,
                       scale=fused.scale, ratio=fused.ratio, flip=fused.flip, interpolation=fused.interpolation,
                       stored_crop=fused.stored_crop, sized=True,
                       sized_by=", ".join(type(o).__name__ for o in fused.ops))

    def _sized_video(self, vd: _Video, fused: Fused) -> _Video:
        """`vd` with a transform chain's opening sizing run as its decoder's output size and fit."""
        what = ", ".join(type(o).__name__ for o in fused.ops)
        if vd.sized:
            raise ValueError(f"transform: {what}: video column {vd.column!r} is sized already; one chain sizes it")
        if fused.crop is not Crop.NONE:
            raise ValueError(f"transform: {what}: the video decoder resizes each clip's region to a size, so a video "
                             f"chain opens with forebay.Resize((height, width)), fit=forebay.Fit.CONTAIN for a "
                             f"letterbox; random crops follow it on the decoded clips (forebay.RandomScaleCrop, "
                             f"forebay.RandomAffine)")
        size = fused.size
        if vd.buckets is not None:
            if size is not None:
                raise ValueError(f"transform: {what}: with Pipeline.video(buckets=) each batch's shape is its "
                                 f"bucket's: forebay.Resize(None)")
            size = vd.size
        elif size is None:
            raise ValueError(f"transform: {what}: a size, or Pipeline.video(buckets=)")
        pad = fused.fill if fused.fill is not None else ((0, 0, 0) if fused.letterbox else None)
        return replace(vd, size=size, fit=Fit.CONTAIN if fused.letterbox else Fit.SQUASH, pad=pad, sized=True)

    def _resolved_video(self, vd: _Video) -> _Video:
        """`vd` with its stored size filled in (a video column no transform sized)."""
        return vd if vd.size is not None else replace(vd, size=self._stored_size(vd.column))

    def _left_behind(self, cols: Sequence[str], targets: Mapping[str, Role | str] | None) -> dict[str, Role]:
        """Return the spatial targets decoder-side sizing of `cols` would not handle.

        Those are masks, points, boxes, depth, flow or camera matrices given in `targets` or read with such a kind,
        the sized columns themselves included: the decoder resamples them as photos, which would blend mask labels
        and leave flow values unscaled."""
        from forebay.geometric import _targets_of

        out: dict[str, Role] = {}
        if targets is not None:
            out.update({c: r for c, r in _targets_of(targets).items() if r not in (Role.IMAGE, Role.NONE)})
        if self.plan.source is not None:
            from forebay.kinds import kinds

            try:
                ks = kinds(self.plan.source)
            except Exception:  # noqa: BLE001 (no kinds to read: nothing declared spatial)
                ks = {}
            read = ({t[0] for t in self._tensors} | set(self._fields) | {m.column for m in self._more_images}
                    | ({self._image.column} if self._image is not None else set()) | set(cols))
            out.update({c: ks[c].role for c in read if c in ks and ks[c].role not in (Role.IMAGE, Role.NONE)
                        and c not in out})
        return out

    def _refuse_left_behind(self, what: str, left: Mapping[str, Role], why: str) -> None:
        """Raise for spatial targets that cannot follow decoder-side sizing (see `_left_behind`)."""
        if left:
            listed = ", ".join(f"{c} ({r.name})" for c, r in sorted(left.items()))
            raise ValueError(
                f"transform: {what} run in the decoder, before the batch exists, and {listed} cannot follow them: "
                f"{why}. Size everything after decoding instead: keep the images' stored size and use a geometric op "
                f"such as RandomScaleCrop, which moves every target by its role")

    def _followers(self, what: str, specs: Sequence[_Image], cols: Sequence[str], left: Mapping[str, Role],
                   video: bool) -> tuple[dict[str, Role], list[str]]:
        """Split a sizing chain's spatial targets into those `FollowCrops` moves and mask image columns.

        The decoder sizes mask image columns itself, by nearest neighbour, with the images' crops.

        Raises:
            ValueError: A target cannot follow: the chain sizes video, image clips or only masks, or an image
                column holds a spatial target other than a mask."""
        if not left:
            return {}, []
        if video:
            self._refuse_left_behind(what, left, "video clips are sized in the video decoder, which moves no targets")
        if any(m.clips is not None and m.column in cols for m in specs):
            self._refuse_left_behind(what, left, "image clips are cropped to their units' boxes, which move no "
                                                 "targets")
        by_col = {m.column: m for m in specs}
        images = {c: r for c, r in left.items() if c in by_col}
        bad = {c: r for c, r in images.items() if r is not Role.MASK}
        if bad:
            self._refuse_left_behind(what, bad, "the image decoder reads 8-bit RGB, so only masks follow as image "
                                                "columns; read the others with Pipeline.tensor")
        masks = [c for c in images if by_col[c].sized]
        if masks:
            self._refuse_left_behind(what, {c: images[c] for c in masks}, "they are sized by an earlier chain")
        if not any(c in by_col and c not in images for c in cols):
            raise ValueError(f"transform: {what}: {list(cols)} are masks; the chain sizes an image column, and its "
                             f"masks follow it")
        return {c: r for c, r in left.items() if c not in by_col}, list(images)

    def _following(self, targets: Mapping[str, Role]) -> Pipeline:
        """This pipeline with `targets` following the decoder's crops, when an earlier chain sized the images.

        Raises:
            ValueError: A target is an image column that the decoder did not size as a mask."""
        from forebay.geometric import FollowCrops

        specs = ([self._image] if self._image is not None else []) + list(self._more_images)
        sized = [m for m in specs if m.sized]
        spatial = {c: r for c, r in targets.items() if r not in (Role.IMAGE, Role.NONE)}
        if not sized or not spatial:
            return self
        by_col = {m.column: m for m in specs}
        bad = {c: r for c, r in spatial.items()
               if c in by_col and (r is not Role.MASK or by_col[c].interpolation is not Interpolation.NEAREST)}
        self._refuse_left_behind(sized[0].sized_by or "the sizing transforms", bad,
                                 "the decoder sized them as photos; name them in the targets of the chain that sizes "
                                 "the images")
        follow = {c: r for c, r in spatial.items() if c not in by_col}
        if not follow:
            return self
        maps = list(self._maps)
        at = next((i for i, f in enumerate(maps) if isinstance(f, FollowCrops)), None)
        if at is None:
            image = next(m.column for m in sized if m.interpolation is not Interpolation.NEAREST)
            key = "crop" if specs[0].column == image else f"{image}.crop"
            maps.insert(0, FollowCrops(follow, image, key))  # (first: before any stage changes the batch)
        else:
            maps[at] = cast("FollowCrops", maps[at]).with_targets(follow)
        return replace(self, _maps=tuple(maps))

    def _check_built_targets(self) -> None:
        """Check, on the finished pipeline, that every spatial target follows decoder-side sizing.

        Columns read after the transform, and the targets of later stages, count too.

        Raises:
            ValueError: A spatial target would not follow the decoder's sizing."""
        from forebay.geometric import FollowCrops

        specs = ([self._image] if self._image is not None else []) + list(self._more_images)
        sized = [m for m in specs if m.sized]
        if not sized:
            return
        # (later stages' targets count when the lanes read them; a key a .map makes after decoding is already in the
        # sized images' coordinates)
        read = ({t[0] for t in self._tensors} | set(self._fields) | {m.column for m in specs})
        stage_targets: dict[str, Role | str] = {}
        for m in self._maps:
            t = getattr(m, "targets", None)
            if isinstance(t, Mapping) and not isinstance(m, FollowCrops):
                stage_targets.update({k: v for k, v in t.items() if k in read})
        left = self._left_behind([m.column for m in sized], stage_targets or None)
        followed: set[str] = set()
        for f in self._maps:
            if isinstance(f, FollowCrops):
                followed |= set(f.targets) | set(f.masks)
        by_col = {m.column: m for m in specs}
        missed = {c: r for c, r in left.items() if c not in followed and not (
            c in by_col and r is Role.MASK and by_col[c].interpolation is Interpolation.NEAREST)}
        self._refuse_left_behind(sized[0].sized_by or "the sizing transforms", missed,
                                 "they were added after the chain that sizes the images; read them (or name them in "
                                 "its targets=) before that .transform()")

    def _stored_size(self, column: str) -> tuple[int, int]:
        """The one `(height, width)` every image of `column` is stored at, from the dataset's recorded sizes.

        Raises:
            ValueError: The dataset records no sizes of `column`, or its images are not all one size."""
        k = f"_stored_size:{column}"
        if k in self._state:
            hw: tuple[int, int] = self._state[k]
            return hw
        a = self.attributes()
        names = _forebay.size_columns(column, list(a.keys()))
        if names is None:
            raise ValueError("Pipeline.image: the images keep their stored size until a transform sizes them, and "
                             f"this dataset records no sizes of column {column!r} (width, height) to check that they "
                             "are all one "
                             "size: open .transform() with a sizing transform such as forebay.Resize((224, 224)). "
                             "forebay.index.files records the sizes of local images when every file's header "
                             "reads, and warns which files it could not read")
        both = np.stack([np.asarray(a[names[1]], np.int64), np.asarray(a[names[0]], np.int64)], 1)
        shapes, counts = np.unique(both, axis=0, return_counts=True)
        if len(shapes) != 1:
            top = np.argsort(-counts)[:3]
            seen = ", ".join(f"{int(counts[i])} at {int(shapes[i][0])}x{int(shapes[i][1])}" for i in top)
            raise ValueError(f"Pipeline.image: the images are not all one size, so they do not batch ({len(shapes)} "
                             f"sizes, height x width: {seen}, ...): open .transform() with a sizing transform, such "
                             f"as forebay.Resize((224, 224)) or forebay.RandomResizedCrop(224)")
        hw = (int(shapes[0][0]), int(shapes[0][1]))
        self._state[k] = hw
        return hw

    def _pixel_stages(self, specs: Sequence[_Image], rest: Sequence[object], dtype: DTypeArg | None) -> Pipeline:
        """Apply the transforms after the sizing ones to columns read with `Pixels` other than 8-bit RGB.

        They are `Normalize` alone, as a `forebay.pixels.PixelNormalize` stage.

        Raises:
            ValueError: Another transform follows the sizing ones, `dtype` is given, or the columns differ in their
                pixels."""
        from forebay.augment import Normalize
        from forebay.pixels import PixelNormalize

        what = f"columns {[m.column for m in specs]} read with {specs[0].pixels!r}"
        others = [type(o).__name__ for o in rest if not isinstance(o, Normalize)]
        if others or dtype is not None:
            raise ValueError(f"transform: {what} take the sizing transforms, HFlip and Normalize; "
                             f"{others or ['dtype=']} work on 8-bit RGB")
        if not rest:
            return self
        if len({m.pixels for m in specs}) > 1:
            raise ValueError(f"transform: Normalize: {what} differ in their pixels; normalise them separately")
        px = specs[0].pixels
        channels = px.channels if px.channels is not None else _stored_channels(self.plan.source, specs[0].column)
        stage = PixelNormalize(cast("Normalize", rest[0]), tuple(m.column for m in specs), channels, px.dtype)
        return replace(self, _maps=self._maps + (stage,))

    def _pixels_wire(self, im: _Image) -> tuple[int, str] | None:
        """The image lane's sample layout on the wire, `channels=None` read from the first image's header."""
        if im.pixels.rgb8:
            return None
        channels = im.pixels.channels
        if channels is None:
            channels = _stored_channels(self.plan.source, im.column)
        return im.pixels._wire(channels)

    def _resolved(self, im: _Image) -> _Image:
        """Return `im` with its stored size filled in.

        That is an image column no transform sized, or a centre crop of images stored at one size."""
        if im.size is not None and not (im.stored_crop and im.crop_resize is None):
            return im
        hw = self._stored_size(im.column)
        if im.size is None:
            return replace(im, size=hw)
        return replace(im, crop_resize=hw)  # (CenterCrop alone: the centre of the stored size, not resized)

    def _reserved(self) -> dict[str, str]:
        """The keys this pipeline's lanes write, each with what writes it (`forebay.keys`)."""
        from forebay import keys as K

        owned: dict[str, str] = {}

        def add(enum: type[StrEnum]) -> None:
            for m in enum:
                owned.setdefault(m.value, f"forebay.keys.{enum.__name__}.{m.name}")

        add(K.Meta)
        if self._image is not None or self._more_images:
            add(K.ImageKey)
        if self._video is not None:
            add(K.VideoKey)
            for vd in (self._video, *self._more_videos):
                for feat in vd.feats:
                    owned.setdefault(K.length_of(feat[0]), f"the lengths of tensor {feat[0]!r} (forebay.keys.length_of)")
        if self._audio is not None:
            add(K.AudioKey)
        if self._patches is not None:
            add(K.PatchKey)
        if self._tokens is not None:
            add(K.TokenKey)
        eng = self._engine()
        if eng is not None:
            for k, what in eng.keys().items():
                owned.setdefault(k, what)
        elif self._python is not None:
            add(K.SampleKey)
        for name, (_vals, _offs) in _list_fields(self).items():
            owned.setdefault(K.offsets_of(name), f"the offsets of list field {name!r} (forebay.keys.offsets_of)")
            owned.setdefault(K.length_of(name), f"the lengths of list field {name!r} (forebay.keys.length_of)")
        for name, _dt, _shape, ragged, _dec in self._tensors:
            if ragged:
                owned.setdefault(K.length_of(name), f"the lengths of tensor {name!r} (forebay.keys.length_of)")
        return owned

    def _named(self) -> list[tuple[str, str]]:
        """The keys this pipeline's user-chosen names put in its batches: (key, what names it)."""
        from forebay import keys as K

        out: list[tuple[str, str]] = []
        for im in ([self._image] if self._image is not None else []) + list(self._more_images):
            out.append((im.column, "image column"))
            if im.clips is not None and im.clips.extra is not None:
                out.append((im.clips.extra.blob, "Clips(extra=) column"))
        for vd in ([self._video] if self._video is not None else []) + list(self._more_videos):
            if self._more_videos:
                out.append((vd.column, "video column"))
            out.extend((feat[0], "tensor column") for feat in vd.feats)
        out.extend((t[0], "tensor column") for t in self._tensors)
        if self._python is not None and self._python.columns is not None and self._engine() is None:
            out.extend((c, "column") for c in self._python.columns)
        out.extend((f, ".fields(...) name") for f in self._fields)
        out.extend((K.is_null_of(f), ".fields(...) null mask (forebay.keys.is_null_of)") for f in self._fields)
        if self._python is None:
            out.extend((c, "Pipeline.raw_bytes column") for c in self._bytes)
        for f in self._maps:
            writes = getattr(f, "writes", None)
            if callable(writes):
                out.extend((k, f"{type(f).__name__} output") for k in writes())
        return out

    def _check_names(self) -> None:
        """Raise when a user-chosen name is a key the pipeline's lanes write.

        Raises:
            ValueError: A column, field or stage output has the name of a key forebay writes."""
        from forebay.keys import ImageKey

        owned = self._reserved()
        # (the image and video lanes' label is the dataset's label column: .fields("label") names the same values)
        same = {ImageKey.LABEL.value} if self._patches is None else set()
        for key, what in self._named():
            if key in same and what == ".fields(...) name":
                continue
            if key in owned:
                raise ValueError(f"forebay: the {what} {key!r} is a key forebay writes into this pipeline's batches "
                                 f"({owned[key]}): give it another name (an index's or .fields' column, a stage's "
                                 "out=)")

    def _check_lanes(self) -> None:
        """Raise unless one iterator delivers every requested input.

        A combination no iterator covers would leave some inputs out of the batch.

        Raises:
            ValueError: The pipeline reads a combination of inputs that no lane set delivers together."""
        kinds = [k for k, on in (("image", self._image is not None or bool(self._more_images)),
                                 ("tensor", bool(self._tensors)), ("video", self._video is not None),
                                 ("audio", self._audio is not None), ("patches", self._patches is not None),
                                 (self._engine_kind(), self._python is not None),
                                 ("tokens", self._tokens is not None),
                                 ("bytes", bool(self._bytes) and self._python is None)) if on]
        self._check_names()
        if self._engine() is not None and self._bytes:
            raise ValueError("forebay: Pipeline.raw_bytes beside a decode or window lane (Pipeline.lane, "
                             "Pipeline.windows): read the column with a decoder, or the bytes alone")
        if self._tokens is not None:
            self._check_token_plan()
        if self._fields and kinds in (["patches"], ["tokens"]):
            raise ValueError(f"forebay: Pipeline.fields: the {kinds[0]} lane does not deliver dataset fields; read "
                             "them from forebay.attributes by batch['row'] in a .map")
        if len(kinds) <= 1 or set(kinds) <= {"image", "tensor", "bytes"}:
            return
        hint = ""
        if "video" in kinds and ("tensor" in kinds or "audio" in kinds):
            hint = ("; after .video(), .tensor() and .audio() join each clip, so call them after .video() rather "
                    "than before it")
        raise ValueError(f"forebay: this pipeline reads {' + '.join(kinds)}, and no lane set delivers those together "
                         f"(images with tensor and bytes columns, or a video's clips with their audio and tensor columns, do)"
                         + hint)

    def _finalized(self) -> Pipeline:
        """Return this pipeline with every image column's stored size resolved.

        An image column that is not sized and not all one size fails here, when the pipeline is built, before
        anything is read, as does a combination of inputs no lane set delivers."""
        self._check_lanes()
        self._check_built_targets()
        p = self
        if self._image is not None:
            p = replace(p, _image=self._resolved(self._image),
                        _more_images=tuple(self._resolved(m) for m in self._more_images))
        if self._video is not None:
            p = replace(p, _video=self._resolved_video(self._video),
                        _more_videos=tuple(self._resolved_video(m) for m in self._more_videos))
        return p

    def video(self, frames: int = 16, stride: int | None = None, fps: float | None = None,
              align: Align = Align.RANDOM, short: Short = Short.PAD,
              buckets: Sequence[Sequence[int]] | None = None, bucket_of: Sequence[int] | None = None,
              manifest: str | None = None, decode: VideoDecode = VideoDecode.AUTO,
              crop: VideoCrop | Sequence[Sequence[float]] | None = None,
              crop_jitter: tuple[float, float] = (0.0, 0.0), offsets: Sequence[float] | None = None,
              spread: float | None = None, whole: bool = False, column: str = "media") -> Pipeline:
        """Read clips from a video column and add the decoded RGB frames to each batch.

        The default clip contains 16 consecutive source frames. Set `stride=3` to read every
        third source frame, or set `fps` to sample at a fixed rate across videos. The default
        media column produces `batch["video"]`, a uint8 array of shape `(B, T, 3, H, W)`.
        Reading changes nothing about the frames' size: they keep their stored size, so every video must be stored
        at one size, checked from the dataset's `width` and `height` when the pipeline is built. To size them, open
        a [`transform`][forebay.Pipeline.transform] chain with `forebay.Resize((height, width))`, which the decoder
        runs. Call `video` again with a different column to read another camera with the same plan and clip draws.

        Args:
            frames: Number of output frames per clip.
            stride: Distance between samples in source frames. Defaults to one.
            fps: Sampling rate in frames per second. Set either `stride` or `fps`.
            align: `Align.RANDOM` can start between keyframes. `KEYFRAME` chooses a keyframe
                with room for the clip, saving the decode work before its first displayed frame.
            short: `Short.PAD` repeats the last frame of a short video. `SKIP` fills the batch
                with subsequent samples.
            buckets: `(H, W)` or `(T, H, W)` shapes: each batch has one of them. The sizing transform then takes no
                size, as in `forebay.Resize(None)`; with none, each clip is stretched to its bucket's shape.
            bucket_of: The bucket index of each video. By default Forebay assigns buckets by aspect ratio.
            manifest: An explicit manifest: a `_forebay` directory or a version's penstock. By default Forebay
                uses the dataset's current version.
            decode: `VideoDecode.AUTO` uses hybrid CPU and NVDEC decoding on CUDA and CPU decoding
                on a CPU pipeline. `CPU`, `NVDEC` and `HYBRID` select an explicit decoder. Output
                placement follows the output device even when the CPU decodes the frames.
            crop: Crop boxes `(x0, y0, x1, y1)` in source pixels, one per video. Use
                `VideoCrop.UNITS` for boxes supplied by the unit table. The default uses the full
                frame. `batch["crop"]` reports the applied boxes as `(x, y, width, height)`.
            crop_jitter: Relative size and position jitter for crop boxes.
            offsets: Sample one frame at each offset in seconds from an anchor. Supply one
                offset per output frame. Out-of-range times repeat an edge frame and have
                frame index `-1` in `batch["frame"]`.
            spread: Sample frames across this many seconds from the clip start. Repeat the last
                frame when the window contains too few frames.
            whole: Read from the unit's first frame in display order, up to `frames`. Pad
                unused slots with the last frame and report frame index `-1` for those slots.
            column: Encoded video column. The default `media` column uses the output key `video`.

        Returns:
            A pipeline that delivers the selected video clips.

        Raises:
            ValueError: Both `stride` and `fps` were supplied, or shape buckets were requested for a multi-camera
                pipeline."""
        align = Align.of(align, "Pipeline.video(align=)")
        short = Short.of(short, "Pipeline.video(short=)")
        decode = VideoDecode.of(decode, "Pipeline.video(decode=)")
        if crop is not None and not isinstance(crop, (list, tuple)):
            crop = VideoCrop.of(crop, "Pipeline.video(crop=)")
        if stride is not None and fps is not None:
            raise ValueError("give stride or fps, not both")
        shapes: tuple[tuple[int, int, int], ...] | None = None
        hw: tuple[int, int] | None = None  # (no transform yet: the stored size, resolved when the pipeline is built)
        if buckets is not None:
            shapes = tuple((frames, int(s[0]), int(s[1])) if len(s) == 2 else (int(s[0]), int(s[1]), int(s[2]))
                           for s in buckets)
            hw = (shapes[0][1], shapes[0][2])
        spec = _Video(frames, stride, fps, hw, manifest,
                      align=align, short=short, decode=decode,
                      crop=crop, crop_jitter=(crop_jitter[0], crop_jitter[1]),
                      offsets=None if offsets is None else tuple(float(x) for x in offsets),
                      spread=None if spread is None else float(spread), whole=bool(whole),
                      buckets=shapes,
                      sample_buckets=None if bucket_of is None else tuple(int(b) for b in bucket_of), column=column)
        if self._video is not None and self._video.column != column:
            # Another camera: its own video lane over the same plan (same units, starts and draws).
            if spec.buckets or self._video.buckets:
                raise ValueError("several video columns cannot use buckets")
            others = tuple(m for m in self._more_videos if m.column != column)
            return replace(self, _more_videos=others + (spec,))
        return replace(self._without_implicit_lane(), _video=spec)

    def audio(self, rate: int = 16000, mono: bool = True, seconds: float | None = None,
              max_seconds: float = 30.0, buckets: Sequence[float] | None = None, column: str = "audio",
              budget: "Budget | None" = None) -> Pipeline:
        """Decode audio, resample it and add a float32 waveform to each batch.

        After `video`, audio starts at the presentation time of the clip's first displayed
        frame. `batch["audio"]` has shape `(B, C, S)`, including a channel dimension for mono.
        For standalone audio, each dataset row supplies one file. Forebay decodes it on the
        CPU and pads the batch to its longest waveform. The output shape is `(B, T)` for
        mono or `(B, 2, T)` for stereo. `batch["length"]` gives the valid sample count per item.

        Args:
            rate: Output sample rate in Hz.
            mono: Downmix to one channel. Set to false for stereo.
            seconds: Window duration. For standalone audio, draw a window at a random start
                and pad short clips. Omit to use the whole clip up to `max_seconds`. After video,
                the default is `frames / fps` for an unbucketed fixed-rate clip or the duration
                of a `spread` window. Supply an explicit duration for other sampling modes.
            max_seconds: Maximum duration in seconds for standalone audio.
            buckets: Duration boundaries in seconds for standalone files. Requires a `duration`
                attribute. Grouping similar durations reduces padding.
            column: Source column for standalone audio files.
            budget: [`Budget`][forebay.Budget] for variable-size standalone audio batches.

        Returns:
            A new pipeline that includes the waveform."""
        if self._video is not None:
            return replace(self, _video=replace(self._video, audio_rate=rate, audio_channels=1 if mono else 2,
                                                audio_seconds=seconds))
        out = replace(self._without_implicit_lane(), _audio=_Audio(rate, 1 if mono else 2, max_seconds, seconds,
                                          None if buckets is None else tuple(float(b) for b in buckets), column,
                                          budget))
        out._check_resume_layout(out._start_step, out._resume_ranks)
        return out

    def patches(self, size: int | tuple[int, int, int] = (96, 96, 96), samples: int = 4, pos: float = 1.0,
                neg: float = 1.0, ratios: Sequence[float] | None = None, pad_value: float = 0.0,
                intensity: Sequence[float] | None = None, decompress: Decompress = Decompress.AUTO) -> Pipeline:
        """Sample 3D patches from a volume dataset written by `forebay.tools.ingest_volumes`.

        The sampling follows MONAI's `RandCropByPosNegLabel`. Each volume yields `samples` patches per epoch,
        scaled by the plan's weights. A patch is centred on a foreground voxel (any label above 0) with odds
        `pos : neg`, otherwise on a background voxel, then shifted to lie inside the volume. A volume smaller
        than `size` is padded with `pad_value`. The centres are drawn at planning time, so
        [`plan_view`][forebay.Pipeline.plan_view] lists every patch's row, class, centre and start before any
        data is read.

        Each batch contains:

        - `batch["image"]`: `[B, C, D, H, W]` in the stored dtype, or float32 when `intensity` is given;
        - `batch["label"]`: `[B, 1, D, H, W]` uint8;
        - `batch["row"]`, `batch["class"]`, `batch["centre"]` and `batch["start"]`, one entry per patch.

        With `Plan(window=StorageWindow(reuse=samples))`, each volume is read whole once and serves all of its patches.

        Args:
            size: The patch size `(D, H, W)`, or one integer for a cube.
            samples: Patches per volume per epoch.
            pos: The odds weight of a patch centred on foreground.
            neg: The odds weight of a patch centred on background.
            ratios: One weight per class, which picks the centre's class instead of `pos` and `neg`, as MONAI's
                `RandCropByLabelClasses` does. Index 0 is background; indices 1 to K are the label values.
            pad_value: The value that pads a volume smaller than `size`, in the stored units.
            intensity: `(a_min, a_max, b_min, b_max)`, optionally followed by `clip` (default `True`), as in
                MONAI's `ScaleIntensityRange`. The image is then float32. `None` keeps the stored dtype.
            decompress: Where the compressed chunks are decoded. With `forebay.Decompress.CPU`, worker threads
                decompress the chunks and assemble the patches. With `GPU`, nvCOMP decompresses all of a batch's
                chunks in one call and a gather kernel assembles the patches, while the workers only copy
                compressed bytes; this requires `nvidia-libnvcomp`. `AUTO` chooses `GPU` when nvCOMP is installed
                and the volumes were ingested with frames of at most 16 KiB (`frame_kb`, recorded in
                `_forebay/volumes.json`), otherwise `CPU`. On a CPU pipeline, `AUTO` means `CPU`, `GPU` raises,
                and the batch arrays are the assembled patches themselves, as NumPy arrays without a copy.

        Returns:
            The pipeline with the patch lane.

        Raises:
            ValueError: `size` is not `(D, H, W)` or an int; `intensity` is not 4 or 5 values."""
        decompress = Decompress.of(decompress, "Pipeline.patches(decompress=)")
        sz = (size,) * 3 if isinstance(size, int) else tuple(int(x) for x in size)
        if len(sz) != 3:
            raise ValueError("size: (D, H, W) or an int")
        if intensity is not None and len(intensity) not in (4, 5):
            raise ValueError("intensity: (a_min, a_max, b_min, b_max[, clip])")
        return replace(self._without_implicit_lane(), _patches=_Patches((sz[0], sz[1], sz[2]), int(samples), float(pos), float(neg),
                                               None if ratios is None else tuple(float(r) for r in ratios),
                                               float(pad_value), None if intensity is None else tuple(intensity),
                                               decompress))

    def python(self, fn: Callable[..., Any], columns: Sequence[str] | None = None,
               collate: Callable[[list[Any]], Any] | None = None, device: _DeviceArg | None = None,
               on_error: OnError = OnError.RAISE, blobs: Blobs = Blobs.VIEW,
               worker_init: Callable[[Worker], Any] | None = None) -> Pipeline:
        """Call your own Python function on each sample, with Forebay planning and reading the data.

        Forebay plans every step as it does for its built-in lanes: the shuffle, filters, weights and batch rules,
        window plans, data-parallel ranks, resume and [`plan_view`][forebay.Pipeline.plan_view]. It reads each
        planned row's `columns` ahead of time and calls `fn(sample)` on a pool of threads, sized by
        `forebay.tuning.Python(threads=, lookahead=)`. The results of a batch are collated in plan order, then
        moved to `device` if one is given. See `forebay.python_stage` for the stage on its own.

        The `sample` passed to `fn` carries its row, position, epoch, copy number and draw key (`sample["draw"]`, the
        `batch["draw"]` that a lane gives that use: draw from it with `forebay.random.Random(sample["draw"])`), the
        bytes of each requested column, the row's attributes
        through `.fields(...)`, and `read(rows, columns)` for reading other rows.

        `worker_init`, like a torch DataLoader's `worker_init_fn`, sets up each worker thread: it is called once per
        thread, before the thread's first sample, with a [`Worker`][forebay.python_stage.Worker] (its `id` and the
        `count` of threads), and its return value is `fn`'s second argument on that thread. Build objects there
        that are expensive to make and change as they run, such as an Albumentations `Compose` that is reseeded for
        every sample: each thread gets its own, so `fn` needs no locks.

        ```python
        def make_aug(worker):                       # once per worker thread
            return A.Compose([A.RandomResizedCrop((224, 224)), A.HorizontalFlip()])

        def augment(sample, aug):                   # forebay calls it for each sample, with its thread's aug
            aug.set_random_seed(forebay.random.Random(sample["draw"]).seed())
            return {"image": aug(image=decode(sample["image"]))["image"]}

        pipe = forebay.Pipeline(plan).python(augment, worker_init=make_aug, columns=["image"])
        ```

        Args:
            fn: The function called with each sample: `fn(sample)`, or `fn(sample, state)` with `worker_init`.
            columns: The blob columns to read. `None` reads every column.
            collate: The function that combines a batch's results, in plan order. `None` stacks arrays key by key.
            device: Where to move each collated batch, for example `"cuda:0"`. `None` leaves it in host memory.
            on_error: `forebay.OnError.RAISE`, the default, raises when `fn` fails. `REPLACE` fills the failed
                sample with another sample from its batch and counts it in `batch["failures"]` (see
                `to_torch(max_failures=)`).
            blobs: `forebay.Blobs.VIEW`, the default, passes read-only views of Forebay's read buffers without a
                copy. They support the buffer protocol, so `np.frombuffer`, `memoryview` and `cv2.imdecode`
                accept them. `BYTES` copies each column into a `bytes` object.
            worker_init: Called once per worker thread with its `Worker`; its return value is `fn`'s second
                argument on that thread. `None`: `fn(sample)`.

        Returns:
            A pipeline with the Python lane."""
        from forebay.python_stage import _Python

        if self._engine() is not None:
            raise ValueError("forebay: Pipeline.python on a pipeline with a decode or window lane (Pipeline.lane, "
                             "Pipeline.windows): a pipeline has one of them")
        on_error = OnError.of(on_error, "Pipeline.python(on_error=)")
        blobs = Blobs.of(blobs, "Pipeline.python(blobs=)")
        return replace(self, _python=_Python(fn, None if columns is None else tuple(columns), collate,
                                             device, on_error, blobs, worker_init))

    def _patch_args(self) -> tuple[tuple[str, int, tuple[int, int, int]], _LaneKw]:
        """PatchLane / PatchPlanner arguments of this pipeline."""
        pa, p = self._patches, self.plan
        assert pa is not None
        kw: _LaneKw = dict(samples=pa.samples, pos=pa.pos, neg=pa.neg, ratios=None if pa.ratios is None else list(pa.ratios),
                  pad_value=pa.pad_value, seed=p.seed, start_step=self._start_step, dp_size=p.world_size,
                  dp_rank=p.rank, shuffle=p.shuffle.value, threads=self._worker_threads(), lookahead=self._lookahead,
                  device=self._device, max_batches_out=self._max_batches_out, io_limit=max(self._io_limit, 32),
                  endpoint=p.source.endpoint, region=p.source.region)
        if self._device is None:
            pass  # the CPU path: CPU workers decompress (decompress=GPU raises in _check_cpu)
        elif pa.decompress is Decompress.AUTO and _volume_frame_kb(p.source) > 16:
            pass  # large frames (or unknown: datasets ingested before frame_kb was recorded): CPU
        elif pa.decompress is not Decompress.CPU:
            lib = _nvcomp_path()
            if lib is None and pa.decompress is Decompress.GPU:
                raise ImportError('patches(decompress=forebay.Decompress.GPU) needs nvCOMP: pip install nvidia-libnvcomp-cu13 or -cu12')
            if lib is not None:
                kw.update(gpu_decompress=True, nvcomp_lib=lib)
        if pa.intensity is not None:
            a0, a1, b0, b1 = (float(x) for x in pa.intensity[:4])
            kw.update(intensity=(a0, a1, b0, b1, bool(pa.intensity[4]) if len(pa.intensity) > 4 else True))
        kw.update(self._spec_kw())
        if self._tuning is not None:
            kw.update(self._tuning.lane_kw("patches"))
        return (p.source.uri, p.local_batch_size, pa.size), kw

    def _iter_patches(self, lanes: list[_Lane]) -> _Gen:
        lib = self._lib
        pa = self._patches
        assert pa is not None
        args, kw = self._patch_args()
        lane = _forebay.PatchLane(*args, **kw, failed_step=self._failed_step.value)
        lanes.append(lane)
        while True:
            (step, image, label, row_b, pos_b, class_b, centre_b, start_b, failures, epoch_b,
             valid, replaced) = lane.next()
            img = lib.wrap(image)  # (float32 with intensity: mapped by the lane)
            batch = {PatchKey.IMAGE.value: img, PatchKey.LABEL.value: lib.wrap(label), Meta.ROW.value: np.frombuffer(row_b, np.int64),
                     Meta.POSITION.value: np.frombuffer(pos_b, np.int64), Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64),
                     PatchKey.CLASS.value: lib.host(np.frombuffer(class_b, np.int64)),
                     PatchKey.CENTRE.value: lib.host(np.frombuffer(centre_b, np.int64).reshape(-1, 3)),
                     PatchKey.START.value: lib.host(np.frombuffer(start_b, np.int64).reshape(-1, 3)),
                     Meta.FAILURES.value: failures, PatchKey.REPLACED.value: replaced, "_valid": valid}
            self._propose(step + 1)
            yield step, batch

    def raw_bytes(self, *columns: str) -> Pipeline:
        """Deliver blob columns' bytes with each batch: `batch[column]` is a list of `bytes`, one per sample.

        For data that no lane decodes, read in a `.map` that works on whole batches (a decoder of your own, a GPU
        kernel that takes the batch's payloads). The columns are read ahead on the Python stage's threads, as for
        [`python`][forebay.Pipeline.python], and the plan, resume and ranks apply as to every lane. With an image or
        tensor lane, the bytes come with the same samples as that lane's batch.

        ```python
        pipe = forebay.Pipeline(plan).image().raw_bytes("annotation").map(parse_annotations)
        ```

        Args:
            columns: The blob columns.

        Returns:
            A pipeline that delivers the columns' bytes.

        Raises:
            ValueError: No column is given."""
        from forebay.python_stage import BytesOf, _Python

        if not columns:
            raise ValueError("Pipeline.raw_bytes: name at least one blob column")
        cols = tuple(dict.fromkeys((*self._bytes, *columns)))
        alone = not self._without_implicit_lane()._has_lane()
        python = _Python(BytesOf(cols), cols, None, None, OnError.RAISE, Blobs.BYTES) if alone else self._python
        return replace(self, _bytes=cols, _python=python)

    def _without_implicit_lane(self) -> Self:
        """This pipeline without the rows lane that `raw_bytes` or `fields` alone run on, for another lane to take.

        The bytes columns become a lane beside the others; the fields come with the other lane's batches."""
        from forebay.python_stage import BytesOf, FieldsOf

        if self._python is not None and isinstance(self._python.fn, (BytesOf, FieldsOf)):
            return replace(self, _python=None)
        return self

    def _has_lane(self) -> bool:
        """Whether the pipeline reads anything besides its fields: a media, tensor, token, patch or Python lane."""
        from forebay.python_stage import FieldsOf

        return (self._image is not None or bool(self._more_images) or bool(self._tensors) or self._video is not None
                or self._audio is not None or self._patches is not None or self._tokens is not None
                or (self._python is not None and not isinstance(self._python.fn, FieldsOf)))

    def _decoder(self) -> Decoder | None:
        """The decoder of this pipeline's decode lane (`lane`), if it has one."""
        from forebay._decode import Decoded

        return self._python.fn.decoder if self._python is not None and isinstance(self._python.fn, Decoded) else None

    def _engine(self) -> Decoded | Windowed | None:
        """The engine-run lane on the rows lane's plan (a decode lane or a window lane), if the pipeline has one."""
        from forebay._decode import Decoded
        from forebay.windows import Windowed

        fn = self._python.fn if self._python is not None else None
        return fn if isinstance(fn, (Decoded, Windowed)) else None

    def _engine_kind(self) -> str:
        """The name `_check_lanes` gives the pipeline's rows-lane function: decoder, windows or python."""
        from forebay.windows import Windowed

        eng = self._engine()
        return "python" if eng is None else "windows" if isinstance(eng, Windowed) else "decoder"

    def windows(self) -> Pipeline:
        """Read windows of the chunked array a `forebay.index.zarr` dataset indexes. Unstable until forebay 0.1.

        Each sample is one window ([`forebay.Window`][forebay.Window]): `batch[name]`, where `name` is the array's
        name, holds the batch's windows, `(B, *window)` in the array's data type, on the output device. Forebay
        plans the steps over the dataset's rows (shuffled, sharded and resumed as any rows), reads each chunk a step
        needs once however many of its windows overlap it, decodes it (Zstandard or Blosc) on
        `forebay.tuning.Python(threads=)` threads and cuts every window from the decoded chunks. With
        `forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=))` decoded chunks are kept for later steps,
        dropping the one the plan needs furthest ahead when the pool is full: a chunk in the pool is neither read
        nor decoded again. A chunk the store does not hold is the array's fill value; a chunk that cannot be read
        or decoded fails the windows that overlap it, each replaced whole by another sample of its batch.

        ```python
        indexed = forebay.index.zarr("data/t2m-windows", "data/era5.zarr", "t2m",
                                     forebay.Window(dims={"time": 24, "lat": 64, "lon": 64}))
        pipe = forebay.Pipeline(forebay.Plan(indexed.dataset, global_batch_size=16, seed=0)).windows()
        for step, batch in pipe.to_torch("cuda").epoch(0):
            x = batch["t2m"]                                     # (16, 24, 64, 64) float32
        ```

        A window lane runs alone or with `.fields(...)` (each window's origin is a field named after its
        dimension). `pipe.explain()` lists its counters: windows and their bytes, the chunks they overlap,
        the chunks read and decoded, and the pool's hits.

        Returns:
            A pipeline with the window lane.

        Raises:
            ValueError: The dataset is not an index of `forebay.index.zarr`, or the pipeline has a `.python` stage
                or a decode lane."""
        from forebay.python_stage import _Python
        from forebay.windows import Windowed, sidecar

        base = self._without_implicit_lane()
        if base._python is not None and base._engine_kind() != "windows":
            raise ValueError("forebay: Pipeline.windows on a pipeline with a .python stage or a decode lane: a "
                             "pipeline has one of them")
        side = sidecar(base)
        fn = Windowed(str(side["name"]), DType(side["dtype"]), tuple(int(n) for n in side["size"]))
        return replace(base, _python=_Python(fn, (), on_error=OnError.REPLACE))

    def lane(self, decoder: Decoder) -> Pipeline:
        """Decode a blob column with a decoder of this build, on the engine's threads. Unstable until forebay 0.1.

        A decoder is Rust code that turns each row's bytes into the outputs it declares
        ([`forebay.Decoder.outputs`][forebay.Decoder.outputs]): fixed-shape arrays, ragged ones (each sample its own
        number of rows, delivered end to end beside `forebay.keys.offsets_of(name)` and
        `forebay.keys.length_of(name)`), and null masks. Forebay plans the steps, reads the column, runs the decoder
        on `forebay.tuning.Python(threads=)` threads, replaces a sample that fails to decode with another sample of
        its batch (counted in `batch["failures"]`), and resumes and previews (`item_at`, `batch_at`) as for every
        lane. `forebay.Decoder.available()` lists this build's decoders.

        ```python
        pipe = forebay.Pipeline(plan).lane(forebay.Decoder("pointcloud", column="cloud")).fields("label")
        for step, batch in pipe.epoch(0):
            points, offsets = batch["points"], batch[forebay.keys.offsets_of("points")]
        ```

        A decode lane runs alone or with `.fields(...)`. The decoder also gets its column's
        [`Kind`][forebay.kinds.Kind] from the dataset's manifest.

        Args:
            decoder: The decoder and its column and options.

        Returns:
            A pipeline with the decode lane.

        Raises:
            ValueError: No decoder of this build has the name (the error lists those that exist), the decoder
                refuses its options or its column's kind, or the pipeline already has a `.python` stage."""
        from forebay._decode import Decoded
        from forebay.kinds import kinds
        from forebay.python_stage import _Python

        if not isinstance(decoder, Decoder):
            raise TypeError(f"Pipeline.lane: a forebay.Decoder, not {type(decoder).__name__}")
        src = self.plan.source
        kind = (kinds(src).get(decoder.column) if isinstance(src, Dataset) and src.kind is SourceKind.MANIFEST
                else None)
        decoder.outputs(kind)  # (checks the name, the options and the column's kind now, before anything is read)
        base = self._without_implicit_lane()
        if base._python is not None and base._decoder() is None:
            raise ValueError("forebay: Pipeline.lane on a pipeline with a .python stage or a window lane: a pipeline "
                             "has one of them")
        return replace(base, _python=_Python(Decoded(decoder, kind), (decoder.column,), on_error=OnError.REPLACE))

    def _bytes_sub(self) -> Self:
        """The one-lane pipeline of this pipeline's bytes columns (a lane of several)."""
        from forebay.python_stage import BytesOf, _Python

        return replace(self, _image=None, _more_images=(), _tensors=(), _fields=(), _maps=(),
                       _python=_Python(BytesOf(self._bytes), self._bytes, None, None, OnError.RAISE, Blobs.BYTES))

    def tokens(self, seq_len: int, column: str = "tokens", documents: Documents | None = None,
               fim: FIM | None = None, loss_mask: bool = False,
               packing: DocumentPacking | None = None, dtype: DType = DType.INT64,
               document_order: DocumentOrder = DocumentOrder.STORAGE) -> Pipeline:
        """Deliver windows of a tokenized corpus for language-model training.

        The dataset is token shards indexed with [`forebay.index.tokens`][forebay.index.tokens]:
        one stream of ids per source, in row order. Sample `j` of a source is its tokens
        `[j * seq_len, j * seq_len + seq_len + 1)`, so `batch["tokens"]` is int64 `(B, seq_len + 1)` (or `dtype`):
        the inputs are `tokens[:, :-1]` and the next-token targets `tokens[:, 1:]`. A window can cross a document
        boundary.

        The plan sets the order. `forebay.Shuffle.GLOBAL` permutes every source's windows each epoch, one read per
        window. `forebay.Blocks(block, window)` reads `block` consecutive windows at once (about 1 MiB of tokens is
        a good block on SSDs and object stores) and permutes the windows of `window` blocks together: far fewer and
        larger reads, the shuffle of a pool of `block * window` windows. `forebay.Shuffle.NONE` reads each source
        front to back.

        `Plan(weights=forebay.Mixture(attr, proportion={...}))` blends sources by a row attribute, such as a
        `corpus` field from `forebay.index.tokens(path=)`: every 4096 samples hold each source's share, and each
        source cycles through its own epochs. Sources not named share the rest by their token counts. An epoch
        (`pipe.epoch(e)`, `steps_per_epoch`) is as many samples as all the sources' windows. `Plan(last=)` sets the
        epoch's last step: `forebay.Last.PARTIAL` delivers its last samples in a smaller batch, so an evaluation pass
        holds every window once. `Plan(rows=)` builds the streams from the named rows alone: no window holds a token
        of another row.

        Besides `tokens`, a batch holds per sample its `position`, `epoch`, `row` (the shard holding its first
        token), `source` (the source's code), `window` (its window in the source: its first token is
        `window * seq_len` of the source's stream) and `source_epoch` (its pass over its source).

        `document_order=forebay.DocumentOrder.SHUFFLED` shuffles each source's documents every epoch before the
        windows are cut, as Megatron-LM does, so the documents that share a window change from epoch to epoch.

        `documents=forebay.Documents(...)` adds document boundaries to each batch (`cu_seqlens` and `max_seqlen`,
        `segment_ids`, `position_ids`), for attention that stays within documents. `fim=forebay.FIM(...)` rewrites
        documents for fill-in-the-middle training.

        Args:
            seq_len: Tokens per training sequence: each window holds `seq_len + 1` ids.
            column: The blob column of token ids.
            documents: The document boundaries to deliver. `None`: none.
            fim: Fill-in-the-middle. `None`: off.
            loss_mask: Deliver `batch["loss_mask"]`, float32 `(B, seq_len)`: 1 where the target `tokens[:, 1:]`
                counts in the loss, from the loss masks beside the files (`forebay.index.tokenize(prompt=)` writes
                them for supervised fine-tuning; datatrove's `.loss`). Rows without one count every id. With
                `packing`, targets in the padding or in the next document count 0, with or without masks; with
                `Documents(eos=)`, so does a target whose input is the end-of-document id (Megatron's
                `--eod-mask-loss`).
            dtype: The ids' type in the batch: `forebay.DType.INT64` (what PyTorch's embeddings and
                `cross_entropy` targets take) or `forebay.DType.INT32` (half the bytes; JAX's default integer).
            packing: Pack whole documents into each sample ([`forebay.DocumentPacking`][forebay.DocumentPacking])
                instead of cutting windows from the stream. `batch["window"]` is then each sample's bin in its
                source's epoch.
            document_order: The order of each source's documents in the stream the windows are cut from
                ([`forebay.DocumentOrder`][forebay.DocumentOrder]). `DocumentOrder.SHUFFLED` permutes the documents
                every epoch. Documents end at each file's end and at the ends the document index records, and
                `batch["window"]` counts windows in that epoch's stream. Each document then costs a read of its own.

        Returns:
            A pipeline that delivers token windows.

        Raises:
            ValueError: `seq_len` is not positive, `documents` and `fim` give different `eos` ids, `loss_mask` or
                `packing` comes with `fim` (the rewrite moves the ids they cover), `packing` comes with
                `DocumentOrder.SHUFFLED` (packing orders the documents itself), or `dtype` is not an integer type it
                delivers."""
        if int(seq_len) < 1:
            raise ValueError("Pipeline.tokens(seq_len=): a positive number of tokens")
        if (documents is not None and fim is not None and None not in (documents.eos, fim.eos)
                and documents.eos != fim.eos):
            raise ValueError("Pipeline.tokens: Documents(eos=) and FIM(eos=) differ")
        if loss_mask and fim is not None:
            raise ValueError("Pipeline.tokens: loss_mask and fim together: the rewrite moves the ids the mask covers")
        if packing is not None and fim is not None:
            raise ValueError("Pipeline.tokens: packing and fim together: pack the documents, or rewrite them")
        dtype = dtype_of(dtype, "Pipeline.tokens(dtype=)")
        if dtype not in (DType.INT64, DType.INT32):
            raise ValueError("Pipeline.tokens(dtype=): forebay.DType.INT64 or forebay.DType.INT32")
        if not isinstance(document_order, DocumentOrder):
            raise TypeError("Pipeline.tokens(document_order=): a forebay.DocumentOrder")
        if packing is not None and document_order is DocumentOrder.SHUFFLED:
            raise ValueError("Pipeline.tokens: packing and DocumentOrder.SHUFFLED together: packing orders the "
                             "documents itself")
        return replace(self._without_implicit_lane(), _tokens=_Tokens(column, int(seq_len), documents, fim, bool(loss_mask), packing,
                                             dtype, document_order))

    def tensor(self, column: str, dtype: DType = DType.BFLOAT16, shape: Sequence[int] = (),
               ragged: bool = False, rate: float | None = None, seconds: float | None = None,
               decompress: Decompress = Decompress.AUTO) -> Pipeline:
        """Add a stored tensor column to each batch.

        For a standalone column, `batch[column]` has shape `(B, *shape)`. After
        [`video`][forebay.Pipeline.video], omit `rate` to attach the video's whole tensor
        to each clip, or supply `rate` to read the clip's window from a time series.
        Call `tensor` once per column to combine features such as caption embeddings
        and time-aligned audio embeddings.

        Args:
            column: Source column and output batch key.
            dtype: Element type of the stored bytes.
            shape: Output shape per item. For a time series, give the shape of one feature
                row. The batch then has shape `(B, F, *shape)`, where `F = round(seconds * rate)`.
            ragged: For a standalone variable-length column, use `shape=(max_rows, *row_shape)`.
                Forebay pads each item with zeros and reports valid row counts in `batch[column + "_len"]`.
                Video-associated tensors also report lengths. For a whole tensor, the first
                dimension of `shape` limits the number of rows delivered.
            rate: Feature rows per second, for a time series following `video`. The window
                starts at `round(start * rate)`, where `start` is the clip start in seconds.
                Rows past the end of the series are zero.
            seconds: Duration of a time-series window. Defaults to `frames / fps` when the
                video specifies a frame rate. Supply a duration when using a frame stride.
            decompress: Where the items of a column stored with `forebay.Codec.FBZC` decompress. `AUTO` uses nvCOMP
                on a CUDA pipeline when it is installed, else the decode threads. `GPU` needs nvCOMP and a CUDA
                pipeline. `CPU` decodes on the decode threads. Raw columns ignore it.

        Returns:
            A pipeline that delivers the named column with each batch.

        Raises:
            ValueError: A video column is repeated, a whole video-associated tensor has
                no shape, or the time-series arguments do not specify a valid rate and duration."""
        dtype = dtype_of(dtype, "Pipeline.tensor(dtype=)")
        decompress = Decompress.of(decompress, "Pipeline.tensor(decompress=)")
        if self._video is not None:
            if any(f[0] == column for f in self._video.feats):
                raise ValueError(f"Pipeline.tensor after .video(): {column!r} is already delivered")
            shp = tuple(int(x) for x in shape)
            entry: tuple[str, float | None, float | None, DType, tuple[int, ...]]
            if rate is None:
                if not shp:
                    raise ValueError("Pipeline.tensor after .video() without rate: give the item's shape")
                if seconds is not None:
                    raise ValueError("Pipeline.tensor(seconds=) is for a window (rate=)")
                entry = (column, None, None, dtype, shp)
            else:
                if not rate > 0:
                    raise ValueError("Pipeline.tensor after .video(): rate= must be positive (rows per second)")
                if seconds is None and self._video.fps is None:
                    raise ValueError("Pipeline.tensor after .video(stride=): give seconds= (a clip's span in "
                                     "seconds differs per video)")
                entry = (column, float(rate), seconds, dtype, shp)
            return replace(self, _video=replace(self._video, feats=self._video.feats + (entry,)))
        if rate is not None or seconds is not None:
            raise ValueError("Pipeline.tensor(rate=, seconds=) are for a window per clip: call .video() first")
        p = self._without_implicit_lane()
        return replace(p, _tensors=p._tensors + ((column, dtype, list(shape), bool(ragged), decompress),))

    def to_torch(self, device: _DeviceArg | list[_DeviceArg] | tuple[_DeviceArg, ...] = "cuda",
                 max_failures: int | None = None, max_failure_rate: float | None = None,
                 failed_step: FailedStep | None = None, tuning: Tuning | None = None) -> Pipeline:
        """Deliver batches as PyTorch tensors on the selected device or devices.

        On CUDA, Forebay makes the consumer stream wait until the batch is ready. On the
        CPU, tensors can share the loader's buffers and built-in transforms run on CPU
        workers. CUDA-only features, such as NVDEC and custom Triton kernels, require a CUDA output.

        Args:
            device: A device index, device string or `torch.device`. With a list of `n` CUDA
                devices, each step yields a list of per-device batches. Device `i` uses
                data-parallel rank `rank * n + i`.
            max_failures: Maximum cumulative number of failed or skipped samples. Forebay
                raises if the total exceeds this value.
            max_failure_rate: Maximum fraction of failed or skipped samples, checked after
                at least 1,000 samples have been delivered.
            failed_step: What a step whose every real sample failed does:
                [`forebay.FailedStep.RAISE`][forebay.FailedStep] (the default) raises, and `DELIVER`
                delivers it with each failed sample's payload zeroed and its planned identity. Omit to
                keep the current setting.
            tuning: [`Tuning`][forebay.Tuning] settings for threads, prefetch and I/O. Omit
                to keep the current settings. Use [`tune`][forebay.tune] to measure settings
                for this pipeline on the current machine.

        Returns:
            A pipeline that delivers PyTorch tensors."""
        tuning = self._tuning if tuning is None else tuning
        knobs: dict[str, Any] = tuning.pipeline_overrides() if tuning is not None else {}  # (replace's kwargs)
        fail: dict[str, Any] = dict(_max_failures=self._max_failures if max_failures is None else max_failures,
                    _max_failure_rate=self._max_failure_rate if max_failure_rate is None else max_failure_rate,
                    _failed_step=self._failed_step if failed_step is None
                    else FailedStep.of(failed_step, "to_torch(failed_step=)"),
                    _tuning=tuning)
        if isinstance(device, (list, tuple)):
            idx = [_device_index(x) for x in device]
            devs = tuple(d for d in idx if d is not None)
            if len(devs) != len(idx):
                raise ValueError("to_torch(device=[...]): a list of CUDA devices (one CPU pipeline: device='cpu')")
            return replace(self, _devices=devs, _device=devs[0], _library="torch", **knobs, **fail)._finalized()
        return replace(self, _device=_device_index(device), _library="torch", **knobs, **fail)._finalized()

    def to_jax(self, device: int = 0, max_failures: int | None = None, max_failure_rate: float | None = None,
               failed_step: FailedStep | None = None, tuning: Tuning | None = None) -> Pipeline:
        """Deliver batches as JAX arrays on a GPU.

        Each array is a `jax.Array` on `jax.devices("gpu")[device]`, handed over through DLPack without a copy.
        Per-sample metadata, such as `batch["row"]`, arrives as NumPy arrays. PyTorch is not required.

        Python `map` stages run on the thread that iterates the pipeline. JAX schedules its own GPU work, so
        Forebay does not overlap these stages on a side stream as it does for PyTorch.

        Args:
            device: CUDA device index.
            max_failures: Maximum cumulative number of failed or skipped samples, as in
                [`to_torch`][forebay.Pipeline.to_torch].
            max_failure_rate: Maximum fraction of failed or skipped samples, as in `to_torch`.
            failed_step: What a step whose every real sample failed does, as in `to_torch`.
            tuning: [`Tuning`][forebay.Tuning] settings. Omit to keep the pipeline's current settings.

        Returns:
            A pipeline that delivers JAX arrays."""
        p = self.to_torch(device, max_failures=max_failures, max_failure_rate=max_failure_rate,
                          failed_step=failed_step, tuning=tuning)
        return replace(p, _library="jax")._finalized()

    def to_dlpack(self, device: int | None = 0, max_failures: int | None = None,
                  max_failure_rate: float | None = None, failed_step: FailedStep | None = None,
                  tuning: Tuning | None = None) -> Pipeline:
        """Deliver batches as Forebay's own tensors, for any library that accepts DLPack or a raw pointer.

        On CUDA device `device`, each batch array is a `forebay._forebay.GpuTensor`, `label` and the dataset fields
        included. With `device=None`, the pipeline runs on the CPU without touching CUDA, and each array is a
        `forebay._forebay.HostTensor`. Per-sample metadata, such as `batch["row"]`, arrives as NumPy arrays in both
        cases. No array library is required.

        A host tensor can be viewed in place with `np.asarray(t)`, or handed over once through DLPack with
        `torch.from_dlpack(t)` or `np.from_dlpack(t)`. Its memory returns to the loader when the consumer
        releases it.

        A device tensor can be handed over once, in one of two ways:

        - **Through DLPack**, for example `cupy.from_dlpack(t)` or
          `tf.experimental.dlpack.from_dlpack(t.__dlpack__(stream=s))`. The consumer's stream waits for the
          tensor on the GPU, without a host synchronisation. Forebay reuses the buffer only after the work that
          the consumer queued before releasing it.
        - **As a raw pointer**, with `with t.export(stream) as v:`. The view exposes `v.ptr`, `v.shape`,
          `v.strides` (in elements; `None` when contiguous), `v.dtype`, `v.nbytes` and
          `__cuda_array_interface__` for Numba, CuPy or PyCUDA. `stream` is a CUstream handle (1 is the legacy
          default stream, 2 the per-thread default stream), and it waits for the tensor. Queue all work on the
          memory on that stream. The view is released at the end of the `with` block, by `v.release()`, or by
          garbage collection; Forebay reuses the buffer only after the work queued on `stream` until then.

        Built-in stages, such as `augment`, `geometric`, `mixup` and custom kernels, run as they do for
        [`to_torch`][forebay.Pipeline.to_torch]. Python `map` stages receive these tensors and run on the thread
        that iterates the pipeline.

        Args:
            device: CUDA device index, or `None` to run on the CPU.
            max_failures: Maximum cumulative number of failed or skipped samples, as in `to_torch`.
            max_failure_rate: Maximum fraction of failed or skipped samples, as in `to_torch`.
            failed_step: What a step whose every real sample failed does, as in `to_torch`.
            tuning: [`Tuning`][forebay.Tuning] settings. Omit to keep the pipeline's current settings.

        Returns:
            A pipeline that delivers Forebay tensors."""
        p = self.to_torch("cpu" if device is None else device, max_failures=max_failures,
                          max_failure_rate=max_failure_rate, failed_step=failed_step, tuning=tuning)
        return replace(p, _library="dlpack")._finalized()

    def to_numpy(self, device: int | None = None, max_failures: int | None = None,
                 max_failure_rate: float | None = None, failed_step: FailedStep | None = None,
                 tuning: Tuning | None = None) -> Pipeline:
        """Deliver batches as NumPy arrays in host memory.

        With `device=None`, Forebay decodes and processes data on the CPU. Built-in
        transforms such as `augment`, `geometric` and `mixup` run on CPU workers.
        Arrays that view lane buffers keep those buffers alive until the arrays are released.
        Python `map` stages on this path receive NumPy arrays.

        An integer device index runs the CUDA pipeline, then copies its output arrays
        to the host. This is useful for inspecting the results of GPU transforms.

        Args:
            device: CUDA device index, or `None` to run entirely on the CPU (the default).
            max_failures: Maximum total number of failed or skipped samples.
            max_failure_rate: Maximum fraction of failed or skipped samples, checked after
                at least 1,000 samples have been delivered.
            failed_step: What a step whose every real sample failed does, as in
                [`to_torch`][forebay.Pipeline.to_torch].
            tuning: Runtime settings. Omit to keep the pipeline's current settings.

        Returns:
            A pipeline that delivers NumPy arrays.

        Raises:
            RuntimeError: A CPU pipeline requests a CUDA-only feature such as NVDEC or a custom Triton kernel.
            TypeError: An output array uses bfloat16, which this NumPy output does not support."""
        return replace(self.to_dlpack(device, max_failures=max_failures, max_failure_rate=max_failure_rate,
                                      failed_step=failed_step, tuning=tuning), _library="numpy")

    @property
    def _lib(self) -> Library:
        """This pipeline's array library adapter (forebay.arrays.Library), made once per pipeline."""
        lib = self._state.get("_lib")
        if lib is None or lib.index != self._device or lib.name != self._library:
            from forebay.arrays import adapter

            lib = self._state["_lib"] = adapter(self._library, self._device)
        return lib

    def tuned(self, tuning: Tuning | None) -> Pipeline:
        """Return this pipeline with `tuning`'s settings, without choosing an output.

        Use it for pipelines that never call `to_torch`, such as those with `.python()` stages. Output methods take
        `tuning=` directly.

        Args:
            tuning: The [`forebay.Tuning`][forebay.Tuning] to apply. `None` clears the pipeline's tuning.

        Returns:
            A pipeline with the tuning."""
        overrides: dict[str, Any] = tuning.pipeline_overrides() if tuning is not None else {}  # (replace's kwargs)
        return replace(self, _tuning=tuning, **overrides)

    def fields(self, *names: str) -> Pipeline:
        """Add the requested attributes to each batch.

        Each attribute has its own array, with one value per sample, on the output device. A column of the
        dataset's own keeps the dtype it was written with: an int64 ID stays exact, and int32, float64 and bool
        columns stay int32, float64 and bool. int8, uint32 and uint64 columns widen to int16, int64 and int64,
        since not every array library carries them. An integer or bool column with missing values (nulls)
        arrives with 0 at each null, beside a bool array `batch[forebay.keys.is_null_of(name)]`
        (`<name>_is_null`), True at each null. A float column's missing values are NaN. An annotation's number
        is float64. Categorical (string) values are
        `int64` codes assigned in sorted order, with -1 for a missing value. Look up a category by indexing
        `forebay.attributes(ds).names[name]` with its code.

        A column of lists of numbers (a recommender's history of item IDs) is ragged: `batch[name]` holds the
        samples' lists end to end, in the dtype they were written with, beside `batch[forebay.keys.offsets_of(name)]`
        (`B + 1` int64 offsets from 0: sample `i` is `batch[name][offsets[i]:offsets[i + 1]]`) and
        `batch[forebay.keys.length_of(name)]` (each list's length). A missing list is an empty one.

        Without another lane, the fields are the batch: `Pipeline(plan).fields("price", "label")` delivers the
        planned rows' values with their metadata (`row`, `position`, `epoch`, `draw`, `failures`), and reads no
        blob.

        Args:
            *names: Attribute names. For example, `fields("quality")` adds `batch["quality"]`.

        Returns:
            A new pipeline with the requested fields.

        Raises:
            ValueError: An attribute is unknown or contains multiple tags per sample.
                Forebay checks the fields when iteration starts."""
        from forebay.python_stage import FieldsOf, _Python

        p = replace(self, _fields=self._fields + tuple(names))
        if names and not p._has_lane() and p._python is None:
            p = replace(p, _python=_Python(FieldsOf(), ()))
        return p

    def attributes(self) -> Attributes:
        """Return the dataset's attributes (annotations + its own columns), see `forebay.attributes`.

        Returns:
            The attributes."""
        from forebay.annotations import attributes

        return attributes(self.plan.source)

    def unit_attributes(self) -> UnitAttributes | None:
        """Return per-unit attributes and the unit table (row, start, end).

        Only when the plan's units come from annotations (`Intervals` / `TimeWindows`), else `None`. See
        `forebay.spec.unit_attributes`.

        Returns:
            The unit attributes, or `None`."""
        from forebay.spec import unit_attributes

        u = self.plan.units
        if not isinstance(u, (Intervals, TimeWindows)):
            return None
        if "_units" not in self._state:
            self._state["_units"] = unit_attributes(self.attributes(), u)
        ua: UnitAttributes = self._state["_units"]
        return ua

    def _distribution(self, by: str | None = None) -> tuple[I64, NDArray] | None:
        """Each row's group under `by`, and the plan's intended uses per epoch of each group.

        `by`: a category attribute or one of integer values, such as a camera or source; `None` groups by the
        attribute the plan's batch rule groups by, else by `label`. The intended uses are the rows' expected uses after `where`, `rows` and
        the weights, summed per group. None when the rows have no such attribute or the plan samples units.

        Raises:
            ValueError: `by` names an attribute that does not group rows (fractions or tags)."""
        if self.plan.units is not None:
            return None
        attr = by if by is not None else (self.plan.rule.attr if self.plan.rule is not None and
                                          self.plan.rule.attr is not None else "label")
        try:
            a = self.attributes()
        except (FileNotFoundError, KeyError, ValueError):  # (no attribute table)
            return None
        if attr not in a:
            if by is not None:
                raise ValueError(f"diversity by {by!r}: the dataset has no such attribute (have {sorted(a.keys())})")
            return None
        from forebay.spec import _groups

        try:  # (grouped as the batch rules group: a category, or integer values)
            codes_or_none, tags, _ = _groups(a, attr)
        except ValueError as e:
            raise ValueError(f"diversity by {attr!r}: {e}") from e
        if codes_or_none is None or tags is not None:
            raise ValueError(f"diversity by {attr!r}: tags give a row several groups; group by a category")
        codes = np.asarray(codes_or_none).astype(np.int64)
        import warnings

        with warnings.catch_warnings():  # (the spec's rule warnings are raised where the plan is checked, once)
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
        """(weights or None, the lanes' rule and policy names (rule None: no rule), groups or None).

        Weights are float64 and groups uint32 arrays: the planners read them through the buffer protocol."""
        from forebay.spec import Homogeneous, Term, compile_weights, rule_groups

        p = self.plan
        if self._image is not None and self._image.buckets:
            # Variable-size batches: every batch one bucket (strict: never mixed shapes).
            if p.rule is not None:
                raise ValueError("image buckets set the batch rule (one bucket per batch): drop rule=")
            bucket_groups = np.ascontiguousarray(self._image_buckets(), np.uint32)
            bucket_w: NDArray | None = None
            if p.where is not None or p.rows is not None or isinstance(p.weights, Term) or p.epoch_size is not None:
                attrs: Attributes | UnitAttributes = self.attributes()
                wa = compile_weights(attrs, p.where, p.weights if isinstance(p.weights, Term) else None,
                                     keep=None if p.rows is None else _working.selection(p.rows, attrs.rows))
                if p.weights is not None and not isinstance(p.weights, Term):
                    wa = wa * np.asarray(p.weights, float)
                if p.epoch_size is not None:
                    wa = wa * (p.epoch_size / wa.sum())
                bucket_w = np.ascontiguousarray(wa, np.float64)
            elif p.weights is not None:
                bucket_w = np.asarray(p.weights, np.float64)
            return bucket_w, Homogeneous().spec(), RulePolicy.STRICT.value, bucket_groups
        rule = None if p.rule is None else p.rule.spec()
        policy = RulePolicy.CARRY.value if p.rule is None else p.rule.policy.value
        on_attr = p.rule is not None and p.rule.attr is not None
        uses_attrs = (p.where is not None or p.rows is not None or isinstance(p.weights, Term) or on_attr
                      or p.epoch_size is not None)
        if not uses_attrs:
            plain_w = (None if p.weights is None or isinstance(p.weights, Term)
                       else np.asarray(p.weights, np.float64))
            self._check_label_rule(plain_w)
            return plain_w, rule, policy, None
        # The working set (expected uses per row) is cached per plan and dataset version: a hit skips loading the
        # attributes unless a rule groups by one.
        wkey = None if on_attr else _working.key(p)
        cached = None if wkey is None else _working.load(wkey)
        if cached is not None:
            w = cached
            if p.rule is not None:
                self._check_label_rule(w)
            return np.ascontiguousarray(w, np.float64), rule, policy, None
        units = self.unit_attributes()
        attrs = units or self.attributes()
        keep = None
        if p.rows is not None:
            sel = _working.selection(p.rows, self.attributes().rows)
            keep = sel[units.row] if units is not None else sel
        w = compile_weights(attrs, p.where, p.weights if isinstance(p.weights, Term) else None, keep=keep)
        if p.weights is not None and not isinstance(p.weights, Term):
            pw = np.asarray(p.weights, float)
            w = w * (pw[units.row] if units is not None and len(pw) != attrs.rows else pw)
        if p.epoch_size is not None:
            w = w * (p.epoch_size / w.sum())
        if wkey is not None:
            _working.save(wkey, w)
        groups = rule_groups(attrs, p.rule) if on_attr and p.rule is not None else None
        if groups is not None and p.rule is not None:
            _check_rule_feasible(p.rule, np.asarray(groups)[np.asarray(w) > 0], p.global_batch_size)
        elif p.rule is not None and not isinstance(p.units, UnitTable) and units is None:
            self._check_label_rule(np.asarray(w))
        if isinstance(p.units, UnitTable):
            # Row-level spec over a unit table: one value per unit (the lane takes table weights per unit).
            vid = np.asarray(p.units.video, np.int64)
            w = w[vid]
            groups = None if groups is None else groups[vid]
        return (np.ascontiguousarray(w, np.float64), rule, policy,
                None if groups is None else np.ascontiguousarray(groups, np.uint32))

    def _check_label_rule(self, w: NDArray | None) -> None:
        """Check a batch rule over the rows' labels (`attr=None`) against the labels of the kept rows (`w > 0`)."""
        rule = self.plan.rule
        if rule is None or rule.attr is not None or not isinstance(rule, (Distinct, PerBatch)):
            return
        try:
            a = self.attributes()
        except (FileNotFoundError, KeyError):  # (no attribute table: the planner reads the labels itself)
            return
        if "label" not in a:
            return
        labels = np.asarray(a["label"])
        _check_rule_feasible(rule, labels if w is None or len(w) != len(labels) else labels[w > 0], self.plan.global_batch_size)

    def transform(self, *ops: _TransformOp, columns: Sequence[str] | None = None,
                targets: Mapping[str, Role] | None = None, dtype: DTypeArg | None = None) -> Pipeline:
        """Transform image or video columns: size, crop, flip and augment them, then convert them to floating point.

        The transforms follow torchvision's semantics. A chain over image columns opens with the sizing transforms
        from `forebay.sizing` (`Resize`, `CenterCrop`, `RandomResizedCrop`, `ResizeShortestEdge`), which Forebay
        runs inside the image decoder together with an `HFlip` that follows them; `forebay.sizing` lists the
        chains it runs. The rest are fused kernels on the decoded batch, on the GPU or natively on a CPU pipeline;
        `forebay.augment.reference` holds a reference implementation of each for testing. The output is float32,
        or `dtype` when given, such as `torch.bfloat16`. A chain of only sizing and geometric transforms keeps the
        dtype, so uint8 images stay uint8, as torchvision's geometric transforms do.

        The geometric ops transform every spatial target by its [`forebay.Role`][forebay.Role]: an image is
        resampled, a mask by nearest neighbour, a vector field such as optical flow is resampled and its values
        scale with the resize and negate on a flip, and points, boxes and camera intrinsics are mapped.

        Pass the transforms in the order in which they apply, using at most one of each kind:

        0. the sizing transforms, for image columns;
        1. the geometric ops `RandomScaleCrop`, `HFlip`, `VFlip` and `RandomAffine`, or `RandAugment`, but not both;
        2. `ColorJitter`, then `RandomGrayscale`, then `RandomGamma`;
        3. `GaussianBlur` or `BoxBlur`, then `RandomNoise`;
        4. `Normalize`;
        5. `RandomErasing`, then `Occlude`.

        `RandAugment` works on uint8 images, so a timm-style chain is `RandomResizedCrop`, `HFlip`, `RandAugment`
        and the rest: the crop and flip run in the decoder, and `RandAugment` on its uint8 output.

        The random draws are keyed by the sample's draw key, `batch["draw"]`, which holds the plan's seed and the
        sample's use, so a resumed run repeats them exactly. The geometric ops move the batch's other spatial targets, such as masks or boxes,
        with the same draws. The stage runs as a map stage, overlapped with training.

        The sizing transforms move the targets too. Right after decoding, each sample's crop box and flip
        (`batch["crop"]`, `batch["flip"]`) are applied to the targets the lanes read, through
        `forebay.geometric.FollowCrops`, and a mask image column is sized in the decoder by nearest neighbour.
        Name the targets in this chain or a later one, or declare them as column kinds; a target column read
        after this chain is refused when the pipeline is built.

        Args:
            *ops: The transforms, in the order above.
            columns: The uint8 columns to transform. `None` augments `"image"`, or `"video"` after `.video()`, where
                each clip gets one draw for all of its frames.
            targets: `{column: role}` for the other spatial targets. `None` uses the dataset's kinds.
            dtype: The output dtype. `None` means float32, or the decoder's uint8 when the chain has only sizing
                transforms. Given with no transforms, the chain converts the images to it, in `[0, 1]`.

        Returns:
            A pipeline with the transforms.

        Raises:
            TypeError: An op is not a transform.
            ValueError: The ops are out of order, an op kind appears twice, `RandAugment` is combined with
                geometric ops, a sizing transform is not at the start, an image column is sized twice, an op's
                options are invalid, or a target cannot follow the sizing transforms (video, image clips, or an
                image column that is not a mask)."""
        ops = tuple(frozen(o) for o in ops)  # (list arguments, as torchvision takes them, become tuples)
        from forebay.augment import Augment
        from forebay.sizing import fuse

        cols = tuple(columns) if columns is not None else ("video",) if self._video is not None else ("image",)
        fused, rest = fuse(ops)
        p = self
        if fused is not None and self._maps:
            raise ValueError(f"transform: {', '.join(type(o).__name__ for o in fused.ops)} run in the decoder, before "
                             f"every stage, so they cannot follow the {type(self._maps[-1]).__name__} stage added "
                             f"before them: put the transform chain that sizes the images before .map() and the "
                             f"other stages")
        from forebay.geometric import FollowCrops, Geometric, HFlip, RandomAffine, RandomScaleCrop, VFlip

        if fused is not None:
            what = ", ".join(type(o).__name__ for o in fused.ops)
            specs = ([self._image] if self._image is not None else []) + list(self._more_images)
            videos = ([self._video] if self._video is not None else []) + list(self._more_videos)
            # (a video column's batch key: "video" for the default media column, which several cameras call "media")
            vcols = [m for m in videos if m.column in cols or m.column == "media" and "video" in cols]
            if not any(m.column in cols for m in specs) and not vcols:
                raise ValueError(f"transform: {what} size image and video columns, and none of {list(cols)} is one")
            left = self._left_behind(cols, targets)
            follow, masks = self._followers(what, specs, cols, left, bool(vcols))
            if specs:
                nearest = replace(fused, interpolation=Interpolation.NEAREST)
                sized = [self._sized(m, nearest if m.column in masks else fused)
                         if m.column in cols or m.column in masks else m for m in specs]
                p = replace(p, _image=sized[0], _more_images=tuple(sized[1:]))
            if videos:
                vs = [self._sized_video(m, fused) if m in vcols else m for m in videos]
                p = replace(p, _video=vs[0], _more_videos=tuple(vs[1:]))
            if follow or masks:
                image = next(m.column for m in specs if m.column in cols and m.column not in masks)
                key = "crop" if specs[0].column == image else f"{image}.crop"
                p = replace(p, _maps=p._maps + (FollowCrops(follow, image, key, tuple(masks)),))
        elif targets is not None:
            from forebay.geometric import _targets_of

            # (targets named by a later chain follow the decoder's crops too, when an earlier chain sized the images)
            p = p._following(_targets_of(targets))

        native = [m for m in ([p._image] if p._image is not None else []) + list(p._more_images)
                  if m.column in cols and not m.pixels.rgb8]
        if native:
            return p._pixel_stages(native, rest, dtype)
        if rest and dtype is None and all(isinstance(o, (RandomScaleCrop, HFlip, VFlip, RandomAffine)) for o in rest):
            # Geometric ops only: every target, the columns included, keeps its dtype (uint8 stays uint8).
            geo = cast("tuple[_GeometricOp, ...]", rest)
            return replace(p, _maps=p._maps + (Geometric(geo, targets, self.plan.source, cols),))
        if rest or dtype is not None:  # (dtype alone: a conversion to float in [0, 1])
            aug = cast("tuple[_AugmentOp, ...]", rest)  # (fuse() leaves no sizing transform in the rest)
            p = replace(p, _maps=p._maps + (Augment(aug, cols, self.plan.source, targets, dtype),))
        return p

    def offsets(self, values: ArrayLike, deltas: Sequence[int], groups: ArrayLike | None = None, key: str = "unit",
                out: str = "offsets") -> Pipeline:
        """Add the values at fixed row offsets from each sample, such as a robot's states and action chunks.

        For each delta, `batch[out]` holds `values` at the anchor row plus the delta. An offset that falls outside the
        anchor's group, a run of contiguous rows such as one episode, is clamped to the group's edge and marked in
        `batch[out + "_is_pad"]`. This reproduces LeRobot's `delta_timestamps` for states and actions. The stage runs as
        a map stage; see `forebay.offsets`.

        Args:
            values: An `[N, ...]` array aligned with `batch[key]`.
            deltas: The offsets from the anchor, in rows.
            groups: Each row's group. Offsets are clamped within the anchor's group. `None` puts every row in one group.
            key: The anchor: `"unit"` for video units, otherwise `"row"`.
            out: The output's batch key.

        Returns:
            A pipeline with the offsets stage."""
        from forebay.offsets import Offsets

        return replace(self, _maps=self._maps + (Offsets(values, deltas, groups, key, out),))

    def mosaic(self, m: Mosaic) -> Pipeline:
        """Apply YOLO Mosaic + RandomPerspective (`forebay.mosaic.Mosaic`).

        Works on `batch["image"]` (resized with the long side `m.imgsz`, top-left:
        `.transform(forebay.ResizeShortestEdge(s, max_size=s, divisibility=s))`) with per-image boxes /
        classes; partners from the batch, draws keyed by the samples' draw keys. Runs as a `.map` stage.

        Args:
            m: The mosaic settings.

        Returns:
            The pipeline with the stage."""
        m = frozen(m)
        from forebay.mosaic import MosaicStage

        return replace(self, _maps=self._maps + (MosaicStage(m),))

    def kernel(self, *kernels: Kernel) -> Pipeline:
        """Run your own Triton kernels (`forebay.kernel.Kernel` declarations) as a stage.

        Compiled for this GPU once (cached on disk), launched from Rust per batch on the batch's columns,
        their outputs added to the batch; the plan seed and the samples' draw keys bind to `forebay.kernel.SEED` and `DRAWS`. Runs as a `.map` stage.

        Args:
            *kernels: The kernel declarations.

        Returns:
            The pipeline with the stage."""
        from forebay.kernel import KernelStage

        return replace(self, _maps=self._maps + (KernelStage(kernels, self.plan.seed),))

    def heatmaps(self, hm: Heatmaps) -> Pipeline:
        """Render landmark points as Gaussian heatmaps, with a `forebay.heatmap.Heatmaps` spec.

        The stage reads the points in `batch[hm.column]`, `[B, K, 2]` or `[B, T, K, 2]` after `.augment`, and writes
        `batch[hm.out]`, float32 `[B, K, H / stride, W / stride]` (with `T` after `B` for clips), where `(H, W)` is the
        size of `batch[hm.image]`. The Gaussians can be stretched along contours. The work is one GPU kernel, or native
        code on a CPU pipeline, and runs as a map stage.

        Args:
            hm: The heatmap settings.

        Returns:
            A pipeline with the heatmap stage."""
        hm = frozen(hm)
        from forebay.heatmap import HeatmapStage

        return replace(self, _maps=self._maps + (HeatmapStage(hm),))

    def mixup(self, mx: Mixup) -> Pipeline:
        """Apply timm Mixup / CutMix (`forebay.mixup.Mixup`) on `batch[mx.column]` after `.augment`.

        Gives mixed images and `batch[mx.out]` soft targets `[B, num_classes]`; draws keyed by the draw key of the
        local batch's first sample (deterministic, resumable). Runs as a `.map` stage.

        Args:
            mx: The mixup settings.

        Returns:
            The pipeline with the stage."""
        mx = frozen(mx)
        from forebay.mixup import MixupStage

        return replace(self, _maps=self._maps + (MixupStage(mx),))

    def text(self, column: str, *ops: _text.Choice | _text.Longest | _text.TagShuffle | _text.TagDropout | _text.CaptionDropout,
             tokenizer: Callable[[Sequence[str]], Array] | _text.Tokenizer | None = None, out: str | None = None) -> Pipeline:
        """Add a string column to each batch, after applying text ops and, optionally, a tokenizer.

        `batch[column]` is a list of strings. The ops come from `forebay.text`: `Choice`, `Longest`, `TagShuffle`,
        `TagDropout` and `CaptionDropout`. Their draws are keyed by the sample's draw key, so a resumed
        run repeats them exactly.

        The stage runs as a map stage on the thread that iterates the pipeline. A Python tokenizer can then limit
        throughput: open_clip's takes about 20 ms per 256 captions. To tokenize batches in parallel, give the stage
        worker processes with `forebay.Tuning(text={out: forebay.tuning.Text(workers=N)})`, keyed by the stage's
        `out` name.

        Args:
            column: The string column.
            *ops: The text ops, applied in the order given.
            tokenizer: A function from a list of strings to a tensor, such as `open_clip.get_tokenizer(...)`, or a
                `forebay.text.Tokenizer`. Its output is `batch[out]`. `None` adds no tokens.
            out: The batch key of the tokens, which also names the stage in `forebay.Tuning(text=)`. `None` means
                `f"{column}_tokens"`.

        Returns:
            A pipeline with the text stage."""
        from forebay.text import Text

        return replace(self, _maps=self._maps + (Text(column, ops, self.plan.source, tokenizer, out),))

    def _text_outputs(self) -> list[str]:
        """The `out` names of this pipeline's tokenizing `.text` stages (their keys in `Tuning.text`)."""
        from forebay.text import Text

        return [f.out for f in self._maps if isinstance(f, Text) and f.tokenizer is not None]

    def _maps_tuned(self) -> tuple[Any, ...]:
        """The map stages as they run: `.text` stages with `Tuning.text[out].workers` (copies, made once).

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
                raise ValueError(f"forebay.Tuning(text=): no .text stage writes {unknown}; this pipeline's text stages "
                                 f"are {self._text_outputs()} (their `out` names)")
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

    def map(self, fn: Callable[[Batch], Batch], overlap: bool = True) -> Pipeline:
        """Apply `fn(batch) -> batch` to every batch: GPU transforms such as augmentation or normalisation.

        Several `.map` calls compose in order.

        With `overlap` (default), batch k+1's transforms are launched on a side CUDA stream before batch k is
        handed out, so their GPU work runs next to the training step instead of after it. The consumer's stream
        waits for that work before the batch is used, inputs are kept alive until then (so forebay does not
        recycle a buffer the transform still reads), and `state_dict()` still resumes exactly. To overlap, `fn`
        should only queue GPU work (no `.item()`, `.cpu()` or other host syncs).

        Args:
            fn: The transform.
            overlap: `False`: run `fn` inline on the current stream.

        Returns:
            The pipeline with the stage."""
        return replace(self, _maps=self._maps + (fn,), _map_overlap=overlap)

    def _lanes_max_batches_out(self) -> int:
        """Return the output buffers per column the lanes are given.

        `max_batches_out`, and with prefetch what is held ahead: both queues, the map thread's batch and its
        one-ahead launch, and the consumer's."""
        prefetch = self._prefetch_depth()
        return self._max_batches_out + (2 * prefetch + 2 if prefetch > 0 else 0)

    def _prefetch_depth(self) -> int:
        """Batches produced (and mapped) ahead on helper threads.

        to_torch(prefetch=) when set, else 2 without map
        stages, with only forebay's own stages, or when a map stage does GIL-free host work (e.g. .text with forebay.text.Tokenizer: ~8 ms per batch of 256 in
        Rust, then off the consumer's path; CLIP primed: inline 11.7k/s, 1 ahead 12.5k, 2 ahead
        12.9k = open_clip's tokenizer in 4 processes, 3 ahead 12.6k), else 0 (Python stages hold the
        GIL: a helper thread gained 0-3%)."""
        if self._prefetch is not None:
            return int(self._prefetch)
        if not self._maps:
            # No map stages: still produce 2 ahead on a helper thread, so the lanes' uploads and kernels are
            # issued off the training loop's thread (A100, ResNet-18: issued inline they waited for the loop's
            # per-step host syncs and the batch upload ran after each step instead of during it, +17% per step).
            return 2
        if any(getattr(f, "host_work", False) for f in self._maps):
            return 2
        # Only forebay's own stages: on a device pipeline their work is kernel launches, and on the CPU native work on
        # the stage pool with the GIL released, so a helper thread takes it off the training loop (ImageNet-500,
        # .augment RandAugment + Normalize + RandomErasing, ResNet-style step on an RTX 2060 SUPER: 12.0k inline, 15.0k
        # with 2 ahead). A user .map keeps running inline: its Python holds the GIL, and it may not expect another
        # thread.
        from forebay.augment import Augment
        from forebay.geometric import FollowCrops, Geometric
        from forebay.heatmap import HeatmapStage
        from forebay.kernel import KernelStage
        from forebay.mixup import MixupStage
        from forebay.mosaic import MosaicStage
        from forebay.offsets import Offsets

        builtin = (Geometric, FollowCrops, Augment, Offsets, MosaicStage, KernelStage, HeatmapStage, MixupStage)
        if all(isinstance(f, builtin) for f in self._maps):
            return 2
        return 0

    def _pipelined(self, make_src: Callable[[Pipeline], _Gen]) -> _Gen:
        """The batches of make_src(pipeline) after the map stages (if any), produced ahead when _prefetch > 0.

        Two helper threads: one gathers the lanes' batches (issuing their uploads and kernels), one
        runs the maps, so the consumer's step overlaps both and each batch costs the slowest stage
        rather than their sum (RAFT primed: the lane gathers, Augment and uploads ran one after the
        other on the training thread). Each thread works on its own copy of the pipeline's state;
        every batch carries its step / position, restored when the consumer takes it, so
        state_dict() stays exact. The consumer's stream waits for the map thread's work."""
        prefetch = self._prefetch_depth()
        post = self._epoch_post()
        # Each step's failed samples, counted from the lane's batch before any map or collate can reshape it
        # (_timed_loop takes them in step order; the python stage adds its own).
        self._state["_fails"] = collections.deque()
        if prefetch <= 0:
            src = self._per_step(make_src(self), post)
            try:
                yield from self._mapped(src)
            finally:
                # (a map that raised leaves the source suspended, and its traceback keeps it: close it now, so what
                # it holds goes with the loop)
                src.close()
            return
        import copy
        import queue
        import threading

        lib = self._lib
        cuda = False
        if lib.overlap:  # (stream events: libraries with CUDA streams)
            import torch

            cuda = torch.cuda.is_available() and self._device is not None

        def clone() -> Pipeline:
            p = copy.copy(self)
            object.__setattr__(p, "_state", dict(self._state))  # (shares "stats": map timings)
            return p

        pg, pm = clone(), clone()
        # The lanes' output buffers must cover what is held ahead: both queues, the map thread's
        # batch and its one-ahead launch, and the consumer's (else the gather thread waits for a
        # buffer only the consumer can free while the consumer waits for the queue).
        object.__setattr__(pg, "_max_batches_out", self._lanes_max_batches_out())
        keys = (_NEXT_STEP, _NEXT_POSITION, "_mapped_n")
        # Shutdown order: the map thread stops first (its kernels read the lanes' buffers), the
        # device finishes its queued work, then the gather thread closes the lanes.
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

            Torch's current stream is per
            thread: the lanes' DLPack hand-offs make the CURRENT stream wait for a batch's ready event, and on
            the shared default stream - the training loop's - that wait for a batch produced ahead stalled the
            step in flight until the batch's upload finished (A100 ResNet-18: +17% per step)."""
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
                            evg.record()  # (after this batch's hand-off waits and label copies on the side stream)
                        if not put(q1, (item, {k: pg._state[k] for k in keys if k in pg._state}, evg), stop_g):
                            return
                    put(q1, (end, None, None), stop_g)
                except BaseException as e:  # noqa: BLE001 (re-raised on the consumer's thread)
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
                    raise x
                if evg is not None:
                    torch.cuda.current_stream(self._device).wait_event(evg)
                assert isinstance(snap, dict)
                pm._state.update(snap)
                assert isinstance(x, tuple)  # (a step: the end marker returned above)
                yield x

        def mapper() -> None:
            with side_stream():
                g = pm._mapped(pm._per_step(gathered(), post))
                try:
                    for item in g:
                        ev = None
                        if cuda:
                            ev = _cuda_event()
                            ev.record()  # (this thread's side stream: the maps' work is queued before it)
                        if not put(q2, (item, {k: pm._state[k] for k in keys if k in pm._state}, ev), stop_m):
                            return
                    put(q2, (end, None, None), stop_m)
                except BaseException as e:  # noqa: BLE001
                    put(q2, (e, "error", None), stop_m)
                finally:
                    g.close()

        tensors = _batch_tensors

        threads = [threading.Thread(target=gather, name="forebay-gather", daemon=True),
                   threading.Thread(target=mapper, name="forebay-map", daemon=True)]
        for t in threads:
            t.start()
        try:
            while True:
                try:
                    x, snap, ev = q2.get(timeout=0.5)
                except queue.Empty:
                    if not threads[1].is_alive():
                        raise RuntimeError("forebay: the map thread stopped without a batch or an error")
                    continue
                if x is end:
                    return
                if snap == "error":
                    assert isinstance(x, BaseException)
                    raise x
                assert isinstance(snap, dict)
                self._state.update(snap)
                if ev is not None:
                    import torch

                    cs = torch.cuda.current_stream(self._device)
                    cs.wait_event(ev)
                    if cs != torch.cuda.default_stream(self._device):
                        for t in tensors(x, lib.is_array):
                            if t.is_cuda:
                                t.record_stream(cs)  # (made on the map thread's stream)
                assert isinstance(x, tuple)  # (a step: the end marker returned above)
                yield x
        finally:
            stop_m.set()
            threads[1].join(timeout=30)
            # Batches still queued hold lane buffers: drop them, and let the maps' queued GPU work
            # finish, before the lanes close.
            while not q2.empty():
                q2.get_nowait()
            lib.synchronize()
            stop_g.set()
            threads[0].join(timeout=30)

    def _per_step(self, gen: _Gen, post: Callable[[_Step], _Step] | None) -> _Gen:
        """Give every lane batch the plan's per-step work, before the maps.

        That is `_epoch_post` (a partial epoch's padding trimmed, epochs, draw keys) and its failed samples counted
        into `_state["_fails"]`, so a map or a custom collate that returns another structure can neither see the
        padding nor hide a failure."""
        fails: collections.deque[int] = self._state["_fails"]
        own = self._python is not None  # (the python stage counts its own: its output may not be a dict)
        # (list fields of a batch assembled in Python (rows, raw bytes, `.python`, decoders): gathered natively by
        # its delivered rows here, on the consumer's side, overlapping the next batch's assembly; the native lanes
        # and the joins deliver them already)
        lists = _list_gather(self) if self._fields else None
        probe = offsets_of(next(iter(_list_fields(self)))) if lists is not None else ""
        lib = self._lib
        for item in gen:
            if post is not None:
                item = post(item)
            b = item[1]
            if not own and isinstance(b, dict):
                fails.append(_count(b.get("failures")) + _count(b.get("skipped")))
            if lists is not None and isinstance(b, dict) and Meta.ROW in b and probe not in b:
                got = _gathered(lists, np.asarray(b[Meta.ROW], np.int64))
                b.update({k: lib.device(v) for k, v in got.items()})
            yield item

    def _mapped(self, gen: _Gen) -> _Gen:
        """Apply self._maps to the batches of gen (see .map)."""
        if not self._maps:
            yield from gen
            return
        lib = self._lib
        maps = self._maps_tuned()

        def count(b: object) -> int:
            if not isinstance(b, dict):
                return 0
            return len(b["row"] if "row" in b else b.get("position", []))

        import time as _time

        owned = self._reserved()
        unchecked = {id(f) for f in maps if not _forebay_stage(f)}  # (user stages: checked on their first batch)

        def run(f: Callable[[Batch], Batch], b: Batch) -> Batch:
            # Host time of each stage (its launches are asynchronous, so this is what it costs the
            # consumer's thread): summed per stage for explain(), and a trace span map.<Stage>.
            t0 = _time.monotonic_ns()  # (the clock of the python.wait / python.step spans)
            valid = b.pop("_valid", None)  # (the lane's real items, for _epoch_post: no stage sees it)
            before = {k: v for k, v in b.items() if k in owned} if id(f) in unchecked else None
            with _nvtx_range(f"map.{type(f).__name__}"):
                out = f(b)
            if before is not None:
                unchecked.discard(id(f))
                _check_stage_keys(f, before, out, owned)
            if valid is not None and isinstance(out, dict):
                out["_valid"] = valid
            t1 = _time.monotonic_ns()
            st = self._state.get("stats")
            if st is not None and st["steps"] >= 2:  # (the first batches compile kernels)
                m = st.setdefault("map_ns", {})
                ns, calls = m.get(type(f).__name__, (0, 0))
                m[type(f).__name__] = (ns + (t1 - t0), calls + 1)
            if _TRACING[0]:
                _forebay.trace_record(f"map.{type(f).__name__}", t0, t1)
            return out

        if self._device is None:  # the CPU: inline, the built-in stages on this pipeline's pool
            from forebay.host import using_stage_pool

            pool = self._stage_pool()
            for step, b in gen:
                self._state["_mapped_n"] = count(b)
                with using_stage_pool(pool):
                    for f in maps:
                        b = run(f, b)
                yield step, b
            return
        if not (self._map_overlap and lib.overlap):  # (inline: no overlap)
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
            snap: dict[str, Any] = {k: self._state[k] for k in (_NEXT_STEP, _NEXT_POSITION) if k in self._state}
            side.wait_stream(torch.cuda.current_stream(dev))  # the batch is ready on the current stream
            with torch.cuda.stream(side):
                out = b
                for f in maps:
                    out = run(f, out)
            ev = _cuda_event()
            ev.record(side)
            return step, b, out, snap, ev

        tensors = _batch_tensors
        # Items launched on the side stream whose inputs are still held: an input (the lanes'
        # buffers) is released only after the consumer stream waited for its transforms, also
        # when the consumer stops early (close() would otherwise free the batch launched ahead
        # while its transforms still read it).
        launched: list[tuple[int, Batch, Batch, dict[str, Any], torch.cuda.Event]] = []
        try:
            launched.append(launch(next(gen)))
            for nxt in gen:
                launched.append(launch(nxt))  # batch k+1's transforms queue before batch k is handed out
                step, inp, out, snap, ev = launched.pop(0)
                cs = torch.cuda.current_stream(dev)
                cs.wait_event(ev)
                for t in tensors(out, lib.is_array):
                    if t.is_cuda:
                        t.record_stream(cs)  # made on the side stream, used on the consumer's
                after: dict[str, Any] = {k: self._state[k] for k in (_NEXT_STEP, _NEXT_POSITION) if k in self._state}
                self._state.update(snap)
                self._state["_mapped_n"] = count(inp)
                del inp  # released after the consumer stream's wait: covers the side-stream reads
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
        """The plan's fingerprint (forebay._resume) with this pipeline's own sample settings, computed once per plan."""
        cache = self._state.setdefault("_plan_fingerprints", {})
        key = id(self.plan)
        if key not in cache:
            from forebay import _resume

            tk, au, vd, im = self._tokens, self._audio, self._video, self._image
            own: dict[str, Any] = {}
            # (a token pipeline's settings choose each sample's tokens: its window, boundaries, packing, FIM, mask)
            if tk is not None:
                own["tokens"] = {
                    "column": tk.column, "seq_len": tk.seq_len, "documents": tk.documents, "fim": tk.fim,
                    "loss_mask": tk.loss_mask, "packing": tk.packing, "document_order": tk.document_order}
            # (a lane's buckets, an audio budget and its clip limit choose which samples share a batch)
            if im is not None and (im.buckets is not None or im.bucket_of is not None):
                bucket_of = im.bucket_of if isinstance(im.bucket_of, (str, np.ndarray)) or im.bucket_of is None \
                    else np.asarray(im.bucket_of, np.int64)
                own["image_buckets"] = {"buckets": im.buckets, "bucket_of": bucket_of}
            if au is not None and (au.buckets is not None or au.budget is not None):
                own["audio_buckets"] = au.buckets
                own["audio_budget"] = au.budget
                own["audio_max_seconds"] = au.max_seconds
            if vd is not None and (vd.buckets is not None or vd.sample_buckets is not None):
                own["video_buckets"] = {"buckets": vd.buckets, "sample_buckets": vd.sample_buckets}
            # (a .python stage that replaces failing samples delivers other samples than one that raises)
            if self._python is not None:
                own["failures"] = self._python.on_error
            cache[key] = (self.plan, _resume.fingerprint(self.plan, own or None))  # (the plan kept alive: ids stay unique)
        fp: tuple[str, dict[str, str]] = cache[key][1]
        return fp

    def _pin_fingerprint(self) -> None:
        """Fingerprint the plan as this iteration opens its dataset, for the checkpoints it saves.

        A manifest is versioned and can be re-published while an iterator reads the version it opened: the
        fingerprint taken at the first `state_dict()` would then name the new version's rows. Taken here, a
        checkpoint names what the iterator reads, and resuming on another version reports the difference. (Other
        sources hash their keys, which is costly: they keep the fingerprint taken once.)"""
        src = self.plan.source
        if not (isinstance(src, Dataset) and src.kind is SourceKind.MANIFEST):
            return
        from forebay import _resume

        self._state.setdefault("_plan_fingerprints", {}).pop(id(self.plan), None)
        try:
            self._plan_fingerprint()
        except TypeError:  # (an Order of Python functions: its checkpoints carry no fingerprint)
            pass
        self._state["_data"] = _resume.data_identity(self.plan)

    def _propose(self, step: int, position: int | None = None) -> None:
        """Record where the stream continues after the batch being made: its next step and stream position.

        A source calls it as it hands a batch on. Nothing is committed: `_commit` copies the proposal into the
        progress `state_dict()` reports only once the batch is about to reach the caller, after its maps,
        conversion and checks, so a batch that fails on the way is never counted as delivered."""
        st = self._state
        st[_NEXT_STEP] = step
        if position is not None:
            st[_NEXT_POSITION] = position

    def _commit(self) -> None:
        """Make the batch about to be yielded the delivered one: its proposed step and position become progress."""
        st = self._state
        if _NEXT_STEP in st:
            st["step"] = st[_NEXT_STEP]
        if _NEXT_POSITION in st:
            st["position"] = st[_NEXT_POSITION]

    def state_dict(self) -> ResumeState:
        """Return the information needed to resume at the next training step.

        Save this dictionary alongside the model and optimizer state. After a batch is
        delivered, the dictionary includes the rank's position in the sample stream.
        Skipping unreadable items can change that position. When the rank layout changes,
        Forebay resumes from the saved global step. Bucketed video also resumes from the step.
        A [`Budget`][forebay.Budget] plan resumes only on the world size it was saved on.

        Returns:
            A [`ResumeState`][forebay.ResumeState] containing the next step, the rank layout and,
            when available, the stream position. The plan fingerprint, its format version and its
            fields are omitted for an order supplied as a Python function."""
        from forebay import _resume

        d: ResumeState = {"step": self._state.get("step", self._start_step)}
        if "position" in self._state:
            d["position"] = self._state["position"]
        d["ranks"], d["rank"] = int(self.plan.world_size), int(self.plan.rank)
        if not (self.plan.order is not None and callable(self.plan.order.source)):
            d["format"] = _resume.FORMAT
            d["plan"], d["plan_fields"] = self._plan_fingerprint()
        data = self._state["_data"] if "_data" in self._state else self._data_identity()
        if data is not None:
            d["data"] = data
        return d

    def _data_identity(self) -> str | None:
        from forebay import _resume

        return _resume.data_identity(self.plan)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Resume from `state`, saved by `state_dict()`, on this or any other number of GPUs.

        The next iteration of this pipeline, and of any pipeline derived from it afterwards, starts there. The saved
        sample position is used only when the state was saved under the same data-parallel layout (`Plan.world_size` and `rank`);
        otherwise the pipeline resumes at the saved step. A step names the same global batches on any world size,
        except under an audio [`Budget`][forebay.Budget], whose batches depend on the world size: its state resumes
        only on the world size it was saved on. The plan must be the one the state was saved from, with the
        same fields and the same dataset rows, wherever the dataset is now stored, and a token pipeline the same
        `tokens()` settings but `dtype`. A state that carries a `plan` fingerprint is checked against this pipeline's:
        the dataset's rows, the sampling rules, the bucket mappings, batch costs and limits, the epoch tail policy and
        a `.python` stage's failure policy must match, and the error names the parts that differ. A fingerprint of
        another format version is refused. Runtime tuning (`forebay.Tuning`) never changes the data, so a state
        resumes under any tuning.

        Args:
            state: A dictionary from `state_dict()`.

        Raises:
            ValueError: The state is from a different plan (the message names the parts and fields that differ),
                its fingerprint is of another format version, the dataset's rows changed since it was saved (indexed
                again), or a `Budget` plan's state was saved on another world size."""
        if "plan" in state and not (self.plan.order is not None and callable(self.plan.order.source)):
            from forebay import _resume

            if state.get("format") != _resume.FORMAT:
                raise ValueError(f"forebay: this state's plan fingerprint is of format {state.get('format', 1)}, and "
                                 f"this forebay checks format {_resume.FORMAT}, so it cannot tell whether the plan is "
                                 "the same; pass the state without its 'plan' key to resume at the step regardless")
            fp, fields = self._plan_fingerprint()
            if state["plan"] != fp:
                old = state.get("plan_fields") or {}
                changed = [k for k in sorted({*fields, *old}) if old.get(k) != fields.get(k)]
                parts = list(dict.fromkeys(_resume.part_of(k).value for k in changed))
                diff = [f"{k}: {old.get(k, '-')} -> {fields.get(k, '-')}" for k in changed]
                raise ValueError("forebay: this state was saved from a different plan (" + ", ".join(parts or ["its "
                                 "fields"]) + " changed), so resuming here would train on another sequence of samples; "
                                 "build the same plan (" + "; ".join(diff or ["fields"]) + "), or pass the state "
                                 "without its 'plan' key to resume at the step regardless")
        if "data" in state:
            now = self._data_identity()
            if now is not None and now != state["data"]:
                raise ValueError("forebay: the dataset was indexed again since this state was saved, and its rows' "
                                 "data changed (the manifest's rows and locations differ), so resuming here would "
                                 "train on other samples; resume against the version it was saved from, or pass the "
                                 "state without its 'data' key to resume at the step regardless")
        self._check_resume_layout(int(state["step"]), None if state.get("ranks") is None else int(state["ranks"]))
        layout = (state.get("ranks"), state.get("rank"))
        same = "position" in state and (layout == (None, None) or layout == (self.plan.world_size, self.plan.rank))
        position = int(state["position"]) if same else None
        object.__setattr__(self, "_start_step", int(state["step"]))
        object.__setattr__(self, "_start_position", position)
        for k in ("position", _NEXT_STEP, _NEXT_POSITION):
            self._state.pop(k, None)
        self._state["step"] = int(state["step"])
        object.__setattr__(self, "_resume_step", int(state["step"]))  # (an epoch(e) loop continues from it)
        object.__setattr__(self, "_resume_ranks", None if state.get("ranks") is None else int(state["ranks"]))
        if position is not None:
            self._state["position"] = position

    def _check_resume_layout(self, step: int, ranks: int | None) -> None:
        """Refuse a loaded state that this pipeline's plan cannot resume under its rank layout.

        A budgeted audio plan groups clips into batches of at most `local_batch_size` clips and gives each step
        `world_size` consecutive batches, so its batches past a step depend on the world size the run had before
        it: a state saved on one world size names no step of the schedule on another.

        Raises:
            ValueError: The state was saved past step 0 of a budgeted audio plan under another world size."""
        au = self._audio
        if au is None or au.budget is None or ranks is None or ranks == self.plan.world_size or step == 0:
            return
        raise ValueError(f"forebay: this state was saved at step {step} on {ranks} ranks, and this "
                         f"pipeline runs on {self.plan.world_size}; a Budget plan's batches depend on the world size "
                         "(each rank's batch holds at most global_batch_size // world_size clips, and a step takes "
                         "world_size consecutive batches), so no step of this layout continues the saved one. Resume "
                         f"on {ranks} ranks, or pass the state without its 'ranks' key to replay this layout's "
                         "schedule to the saved step regardless")

    def positions_of(self, row: int, epochs: Iterable[int] = (0,)) -> list[int]:
        """Return the positions at which dataset row `row` is delivered in `epochs`, in order.

        A position is a sample's absolute index in the plan's stream of samples (`batch["position"]`, all ranks
        together); in a plain plan with no failed reads, its step, the batch's index, is
        `position // plan.global_batch_size`. The plan is a function of its arguments,
        and every random draw (crop, flip, augmentation parameters) comes from the seed and the sample, so where a
        row is delivered, and how it will look there, are known before training reaches it: `item_at(position)`
        returns the sample, `batch_at(step)` its batch. The positions come from inverting the plan's shuffle and
        weights directly; window plans, duration buckets and budgets make their batches their own way, and for those
        the plan is walked step by step. Nothing is read.

        Args:
            row: The dataset row (for video, the video; for patches, the volume).
            epochs: The epochs to search, such as `[89]` or `range(3)`.

        Returns:
            The positions, in order (none when the plan never reads the row: a weight of 0 or a `where` filter).

        Raises:
            TypeError: `epochs` is a number, not epochs (`range(n)` searches the first n)."""
        import numpy as np

        if isinstance(epochs, int):
            raise TypeError(f"positions_of(epochs={epochs}): pass the epochs, such as [{epochs}] or range({epochs})")
        es = [int(e) for e in epochs]
        pl = self._planner()
        direct = None if isinstance(pl, _forebay.TokenPlanner) else pl.row_positions(row, es)
        if direct is not None:
            return [int(p) for _, p in direct]
        out: list[int] = []
        for e in es:
            a, b = self.epoch_bounds(e)
            for s0 in range(a, b, 2048):
                sm = self.plan_view(steps=min(2048, b - s0), start=s0).samples
                out += [int(p) for p in np.asarray(sm["position"])[np.asarray(sm["row"]) == row]]
        return out

    def batch_at(self, step: int, start_position: int | None = None) -> Batch:
        """Return the batch of step `step` (the batch's index), as training will receive it there.

        Any step, the last epoch's included, is made on its own: the same samples and the same random draws, since
        those depend only on the plan. The step alone is exact while no read failed before it in the run. A failed
        read is replaced by the next sample (`batch["skipped"]` counts them), which moves every later sample one
        position on; to reproduce a step after that exactly, pass `start_position`, the stream position the run's
        `state_dict()["position"]` held before the step. It starts the lanes on a copy of this pipeline (the
        pipeline's own resume point is unchanged), so it costs a lane start-up; to look at many steps, iterate
        `steps(start_step=)` instead. Pixels can differ slightly between CPU and GPU decoding, so ask the pipeline
        that trains (with its output call). With several ranks, it is this rank's part of the batch.

        Args:
            step: The step.
            start_position: The stream position the step starts at (a run's saved `state_dict()["position"]`).
                `None`: the plan's, as in a run whose reads before the step all succeeded.

        Returns:
            The batch: the same dict the training loop gets, on the same device."""
        it = self._iter_from(step, start_position)
        try:
            got, batch = next(it)
        finally:
            it.close()
        if got != step:
            raise RuntimeError(f"batch_at({step}): the pipeline delivered step {got}")
        return cast(Batch, batch)

    def _iter_from(self, step: int, start_position: int | None, progress: bool = False) -> _Gen:
        """Iterate a copy of this pipeline from `step`, at stream position `start_position` when given.

        The pipeline's own resume point is unchanged. With `progress`, the copy reports its progress to this
        pipeline (`state_dict`, `stats`): the step stream; without, it is an inspection that leaves it as it was."""
        sub = replace(self, _start_step=step, _start_position=None if start_position is None else int(start_position),
                      _resume_step=None)
        if progress:
            object.__setattr__(sub, "_state", self._state)
        return sub.__iter__()

    def _step_of(self, position: int) -> int:
        """The step whose batch holds `position` on this rank, from the plan.

        A plan the planner inverts directly places position p in step p // batch. Duration buckets, budgets and
        window plans make their batches their own way, and reorder or regroup positions: the plan view is searched
        over the position's epoch and the next."""
        import numpy as np

        if self._positional():
            return position // self.plan.global_batch_size
        e = int(self._planner().epochs_of([position])[0])
        a, _ = self.epoch_bounds(e)
        _, b = self.epoch_bounds(e + 1)
        for s0 in range(a, b, 2048):
            sm = self.plan_view(steps=min(2048, b - s0), start=s0).samples
            hit = np.flatnonzero(np.asarray(sm["position"]) == position)
            if len(hit):
                return int(sm["step"][hit[0]])
        raise ValueError(f"item_at({position}): no step of epochs {e} and {e + 1} delivers position {position} on "
                         f"rank {self.plan.rank} of {self.plan.world_size}")

    def item_at(self, position: int, start_step: int | None = None,
                start_position: int | None = None) -> dict[str, Any]:
        """Return the sample at `position` (its absolute index in the plan's stream), as training will receive it.

        The sample's entries of its step's batch (`batch_at`): its tensors (`image`, `label`, ...) on the output
        device and its metadata (`row`, `position`, `epoch`), with the step added. A token sample's `cu_seqlens`
        are its own segment offsets, from 0 to `seq_len`, and its `max_seqlen` its longest segment. `positions_of(row)` gives the
        positions of a dataset row, so `item_at(positions_of(row, epochs=[89])[0])` shows how that row will be
        augmented in epoch 89. The step comes from the plan (duration buckets and budgets regroup positions), and
        the sample is found in it by its position: exact while no read failed before it in the run. A failed read is
        replaced by the next sample, which moves every later sample on, possibly into a later step. To reproduce a
        run after that exactly, pass a saved state's step and position (`state_dict()["step"]` and
        `["position"]`, from before the position): the batches from there are made in turn until one holds it.

        Args:
            position: The position.
            start_step: The step of a saved state at or before the position's step.
            start_position: The stream position at `start_step` in that state (with `start_step`).

        Returns:
            The sample's entries, by key.

        Raises:
            ValueError: Another rank delivers the position; `start_position` is given without `start_step`; or no
                batch holds the position: its read failed (the sample was replaced), or, without a saved state,
                one before it moved it to the next step."""
        import numpy as np

        p = self.plan
        size, rank = p.world_size, p.rank
        if self._positional():
            i = position % p.global_batch_size
            if i // p.local_batch_size != rank:
                raise ValueError(f"item_at({position}): rank {i // p.local_batch_size} of {size} delivers it, not "
                                 f"rank {rank}")
        if start_position is not None and start_step is None:
            raise ValueError(f"item_at({position}): start_position is a position at a step: pass that state's "
                             "start_step too")
        if start_step is None:
            step = self._step_of(position)
            batch = self.batch_at(step)
            hit = np.flatnonzero(np.asarray(batch.get("position", [])) == position)
            if not len(hit):
                raise ValueError(f"item_at({position}): step {step}'s batch does not hold it: its read failed and was "
                                 "replaced, or a failed read before it moved it on (pass a saved state's start_step "
                                 "and start_position)")
        else:
            step, batch, hit = self._find(position, start_step, start_position)
        item = self._sample_of(batch, int(hit[0]))
        item["step"] = step
        return item

    def _sample_of(self, batch: Batch, slot: int) -> dict[str, Any]:
        """One sample's entries of a batch, each key cut by its declaration (`_outputs`).

        A per-sample key gives the sample's entry. A token batch's `cu_seqlens`, offsets in the flattened
        `(B * seq_len)` inputs, gives the offsets within the sample's window, from 0, and `max_seqlen` the longest of
        those segments. Batch-wide counts (`failures`, `skipped`) are left out."""
        from forebay._outputs import sample_of

        return sample_of(self._outputs(), batch, slot)

    def _outputs(self) -> dict[str, Output]:
        """The declarations of this pipeline's batch keys (`forebay._outputs.Output`, by key).

        The metadata every batch carries, the token lane's keys, each tensor and its lengths, and each field with
        its null mask when the column has nulls. Other lanes' keys are undeclared: a sample takes a key whose length
        is the batch's."""
        from forebay import keys as K
        from forebay._outputs import Output, Place, Slicing

        sample, host = Slicing.SAMPLE, Place.HOST
        out: dict[str, Output] = {k.value: Output(sample, DType.INT64, host)
                                  for k in (K.Meta.ROW, K.Meta.POSITION, K.Meta.EPOCH, K.Meta.DRAW)}
        out[K.Meta.FAILURES.value] = out[K.Meta.SKIPPED.value] = Output(Slicing.BATCH)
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
                out[T.CU_SEQLENS.value] = Output(Slicing.OFFSETS, DType.INT32, dev, of=T.TOKENS.value,
                                                 span=tk.seq_len)
                out[T.MAX_SEQLEN.value] = Output(Slicing.LONGEST, of=T.CU_SEQLENS.value)
        for name, dt, _shape, ragged, _dec in self._tensors:
            out[name] = Output(sample, dt, Place.OUTPUT)
            if ragged:
                out[K.length_of(name)] = Output(sample, place=Place.OUTPUT)
        eng = self._engine()
        if eng is not None:
            out.update(eng.declarations())
        lists = _list_fields(self)
        for n, (vals, _) in lists.items():
            out[n] = Output(Slicing.RAGGED, DType(vals.dtype.name), Place.OUTPUT, offsets=K.offsets_of(n))
            out[K.offsets_of(n)] = Output(Slicing.OFFSETS, DType.INT64, Place.OUTPUT, of=n)
            out[K.length_of(n)] = Output(sample, DType.INT64, Place.OUTPUT)
        if self._fields:
            values = _resolve_fields(self)
            for n in self._fields:
                if n in lists:
                    continue
                mask = K.is_null_of(n)
                nullable = mask in values
                out[n] = Output(sample, DType(values[n].dtype.name), Place.OUTPUT,
                                null_mask=mask if nullable else None)
                if nullable:
                    out[mask] = Output(sample, DType.BOOL, Place.OUTPUT, mask_of=n)
        return out

    def _find(self, position: int, start_step: int, start_position: int | None) -> tuple[int, Batch, Any]:
        """The step and batch holding `position` in a run resumed at (`start_step`, `start_position`), and its slots.

        Raises:
            ValueError: The batches pass the position without holding it (its read failed), or it lies before the
                state, or beyond the epoch after its own."""
        import numpy as np

        _, end = self.epoch_bounds(int(self._planner().epochs_of([position])[0]) + 1)
        it = self._iter_from(start_step, start_position)
        try:
            for step, batch in it:
                pos = np.asarray(batch.get("position", []))
                hit = np.flatnonzero(pos == position)
                if len(hit):
                    return step, batch, hit
                if len(pos) and int(pos.min()) > position or step + 1 >= end:
                    break
        finally:
            it.close()
        raise ValueError(f"item_at({position}): no batch from step {start_step} (at position {start_position}) holds "
                         "it: its read failed and it was replaced, or it lies before that state")

    def steps(self, start_step: int | None = None) -> _Gen:
        """Iterate the step stream: `(step, batch)` pairs across epoch boundaries, without end.

        `for step, batch in pipe` is `pipe.steps()`. The stream starts at `start_step`, or at the resume point
        (`load_state_dict`, else step 0); the start belongs to this iterator alone, so a later iteration starts at
        the resume point again. The pipeline reports the stream's progress: `state_dict()` saved after a batch
        resumes after it. For one epoch, iterate [`epoch`][forebay.Pipeline.epoch]; a trainer takes
        [`forebay.Epochs`][forebay.Epochs].

        Args:
            start_step: The first step. `None` starts at the resume point.

        Returns:
            A generator of `(step, batch)` pairs. Close it to release the lanes."""
        if start_step is None:
            return self.__iter__()
        return self._iter_from(start_step, None, progress=True)

    def stats(self) -> PipelineStats:
        """Report what the iteration delivered so far.

        Steps and samples delivered, rate, time the consumer waited for batches (the mean over the run, the p99
        over the last 10,000 batches, in ms) and the IO scheduler summary of the current lane(s). A batch that
        failed on its way (a `.map` that raised, a failure limit exceeded) is not delivered and is not counted.

        Returns:
            A `PipelineStats`; empty before the first batch."""
        st = self._state.get("stats")
        if not st:
            return {}
        waits = sorted(st["waits"]) or [0.0]  # (the recent ones: for the percentile)
        wall = max(st["last"] - st["t0"], 1e-9)
        return {
            "steps": st["steps"],
            "samples": st["samples"],
            "samples_per_s": st["samples"] / wall,
            "wait_ms_mean": 1e3 * st["wait_s"] / max(st["steps"], 1),
            "wait_ms_p99": 1e3 * waits[min(len(waits) - 1, int(len(waits) * 0.99))],
            "io": [lane.io_stats() for lane in st["lanes"]],
        }

    def batch_schema(self) -> _schema.BatchSchema:
        """Describe the batches this pipeline delivers: each key, and its kind, dtype, shape and device.

        Forebay builds a separate iterator, takes its first batch (the one the pipeline would deliver next) and
        describes it, so every stage, `.map` included, is accounted for. The pipeline's own position, statistics and
        checkpoint state are unchanged. Use it to check a recipe before training, for example that every input is
        in the batch, on the device and of the dtype the model expects.

        Returns:
            A [`BatchSchema`][forebay.schema.BatchSchema]: `{key: BatchField}`, printed as one line per key.

        Raises:
            ValueError: The pipeline cannot be built, for the same reasons as iterating it."""
        from forebay.schema import BatchSchema, describe

        sub = replace(self)
        for k in ("_planner", "_order", "_order_errors"):
            if k in self._state:
                sub._state[k] = self._state[k]
        it = sub.steps()
        try:
            step, b = next(it)
        finally:
            it.close()
        if isinstance(b, list):  # (several devices: the first device's batch)
            b = b[0]
        if not isinstance(b, dict):
            return BatchSchema({"batch": describe(b)}, step)
        return BatchSchema({k: describe(v) for k, v in b.items()}, step)

    def explain(self, print_report: bool = True) -> Report:
        """Report how long the consumer waited for batches and what limited delivery.

        Call this after consuming batches so the report has measurements to summarize.
        The findings are ordered by estimated gain.

        Args:
            print_report: Print a human-readable summary in addition to returning the report.

        Returns:
            A [`Report`][forebay.explain.Report] with the measurements and recommendations.

        Raises:
            RuntimeError: The pipeline has no iteration statistics."""
        from forebay.explain import explain

        return explain(self, print_report=print_report)

    def _timed(self, gen: _Gen, lanes: list[_Lane], n_of: Callable[[_Step], int]) -> Iterator[_Step]:
        import time

        t0 = time.perf_counter()
        st: _Stats = {"steps": 0, "samples": 0, "waits": collections.deque(maxlen=10000), "wait_s": 0.0,
                      "lanes": lanes, "t0": t0, "last": t0}
        self._state["stats"] = st
        import os

        nsys = bool(os.environ.get("NVTX_INJECTION64_PATH"))  # set by Nsight Systems itself
        rec = _forebay.trace_record
        failed = True
        try:
            yield from self._timed_loop(gen, st, nsys, rec, n_of)
            failed = False
        except GeneratorExit:
            failed = False
            raise
        finally:
            # Iteration ended (exhausted, closed, or the loop broke out): every lane is signalled before any is
            # waited for (a helper thread may be waiting in a lane's `next`), what stats() and explain() read is
            # kept, and the lanes go. Holding the lanes kept their decoders, threads and device memory (~2 GB for
            # a hybrid video lane) alive until the Pipeline was freed.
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
            # (an error after the last delivered batch, raised unless another one is already on its way)
            if late is not None and not failed:
                raise late

    def _timed_loop(self, gen: _Gen, st: _Stats, nsys: bool, rec: Callable[[str, int, int], None],
                    n_of: Callable[[_Step], int]) -> Iterator[_Step]:
        import time

        lib = self._lib

        while True:
            t = time.perf_counter()
            if _TRACING[0] or nsys:
                w0 = time.monotonic_ns()
                if "step_ns" in st:  # (absent on the first traced step)
                    rec("python.step", st["step_ns"], w0)  # the consumer's time between batches
                with _nvtx_range("forebay.wait"):
                    item = next(gen)
                st["step_ns"] = time.monotonic_ns()
                rec("python.wait", w0, st["step_ns"])
            else:
                item = next(gen)
            item = lib.finish(item)  # (to_numpy: the host copies count as loader time)
            now = time.perf_counter()
            n = n_of(item)
            # (each step's failures, counted before the maps; absent for device sub-pipelines, whose batches count them)
            fails = self._state.get("_fails")
            self._check_failures(st, item, fails.popleft() if fails else None, n)
            sup = self._state.get("_supervised")
            # The one commit point: the batch made it through its maps, conversion and checks, so it is delivered.
            # Its progress and the delivery counters change together, right before the caller gets it.
            wait = now - t
            st["waits"].append(wait)
            st["wait_s"] += wait
            st["steps"] += 1
            st["samples"] += n
            st["last"] = now
            if st["steps"] == 1:  # time to the first batch (planning, lane start-up)
                st["first"], st["first_samples"], st["first_wait"] = now, st["samples"], wait
            if sup:  # (a token lane's loss mask: supervised targets and target slots, per source)
                counted, slots = sup.popleft()
                st["supervised"] = st["supervised"] + counted if "supervised" in st else counted
                st["target_slots"] = st["target_slots"] + slots if "target_slots" in st else slots
            self._commit()
            yield item

    def _epoch_post(self) -> Callable[[_Step], _Step] | None:
        """What every delivered batch gets from the plan.

        Its items' `epoch` and only its real items (each per-item value cut to them: views, no copies): at a
        `Last.PARTIAL` epoch's end, and wherever a lane reports fewer than it holds (a budgeted epoch's last step
        for a rank it has no batch left for).

        None for a pipeline of device sub-pipelines (theirs did it)."""
        if self._devices and len(self._devices) > 1:
            return None
        partial = self.plan.last is Last.PARTIAL
        local = self.plan.local_batch_size
        planner: list[_Planner] = []

        def get() -> _Planner:
            if not planner:
                if "_planner" not in self._state:
                    self._state["_planner"] = self._planner()
                planner.append(self._state["_planner"])
            return planner[0]

        p = self.plan
        if p.last is Last.DROP and p.window is None and p.weights is None and p.where is None and p.epoch_size is None:
            rows = int(get().len)
            if rows < p.global_batch_size:
                raise ValueError(f"Plan(last=forebay.Last.DROP): an epoch of {rows} items holds no whole batch of {p.global_batch_size}")

        # (made here, before the lanes' threads copy the state, so an order error recorded there reaches this thread)
        errors: list[BaseException] = self._state.setdefault("_order_errors", [])
        # An order's next epoch is computed on this thread when an epoch starts, between batches, so the lanes
        # find it cached and never wait for the GIL (made now, before the lanes copy the state).
        order = self._order_source() if p.order is not None else None
        seen_epoch = [-1]
        # Every key a lane writes is declared: forebay.keys for the lanes, and the pipeline's own names. (A
        # .python function's batches hold what it and its collate return.)
        declared: set[str] | None = None if self._python is not None else (
            set(self._reserved()) | {k for k, _ in self._named()})
        ragged = {offsets_of(n): n for n in _list_fields(self)}  # (list fields: padding items hold empty lists)

        def post(item: _Step) -> _Step:
            if errors:
                raise errors[0]
            step, b = item
            if not isinstance(b, dict):
                return item
            valid = b.pop("_valid", None)  # (a lane that reports its batch's real items)
            if declared is not None:
                undeclared = b.keys() - declared
                if undeclared and not all(_derived(k, declared) for k in undeclared):
                    raise RuntimeError(f"forebay: a lane wrote {sorted(undeclared)}, which forebay.keys does not "
                                       "declare for this pipeline (a forebay bug: please report it)")
            if Meta.EPOCH not in b and Meta.POSITION in b:
                b[Meta.EPOCH.value] = np.asarray(get().epochs_of(np.asarray(b[Meta.POSITION], np.int64).tolist()),
                                                 np.int64)
            if Meta.DRAW not in b and Meta.POSITION in b:
                b[Meta.DRAW.value] = _draw_keys(p.draws, p.seed, b)
            if order is not None and b.get("epoch") is not None and len(b["epoch"]):
                e = int(b["epoch"][-1])
                if e != seen_epoch[0]:
                    seen_epoch[0] = e
                    order.prefetch(e + 1)
            held = len(b["position"]) if "position" in b else local
            if valid is not None:  # (a lane that reports its real items: a budget's filler, a trimmed tail)
                if valid < held:
                    b = _narrow(b, valid, held, ragged)
            elif partial:
                n = get().valid(step)
                if n < local:
                    b = _narrow(b, n, local, ragged)
            return step, b

        return post

    def _check_failures(self, st: _Stats, item: _Step, counted: int | None = None, samples: int = 0) -> None:
        """Warn at the loop's first failed sample, and raise once the failure budget is exceeded.

        The budget is `to_torch(max_failures=, max_failure_rate=)`, checked against the totals this batch would
        make: `samples` is its delivered samples, not yet counted. `counted` is the step's failures counted before
        the maps (`_per_step`); without it they are read from the batch (device sub-pipelines' dicts). The failures
        are added to the statistics even when the batch is refused, so `stats()` and `explain()` show them."""
        bs = item[1] if isinstance(item[1], list) else [item[1]]
        # Failed samples: decode / read failures replaced in the batch, and unreadable items skipped
        # (the batch filled from the following ones).
        new = counted if counted is not None else sum(
            _count(b.get("failures")) + _count(b.get("skipped")) for b in bs if isinstance(b, dict))
        if not new:
            return
        before = st.get("failures", 0)
        st["failures"] = before + new
        f, n = st["failures"], st["samples"] + samples
        if not before and self._max_failures != 0:
            warnings.warn(f"forebay: {new} sample(s) of step {item[0]} failed to read or decode: a failed sample is "
                          "replaced, whole (every output of its slot), by another sample of its batch, and an "
                          "unreadable one is skipped for the samples after it (batch['failures'] and "
                          "batch['skipped'] count them); pipe.explain() shows "
                          "the lanes' counters, and to_torch(max_failures=0) raises instead. Warned once per loop.",
                          RuntimeWarning, skip_file_prefixes=(os.path.dirname(os.path.abspath(__file__)),))
        if self._max_failures is not None and f > self._max_failures:
            raise RuntimeError(f"forebay: {f} failed samples in {n} delivered exceeds max_failures="
                               f"{self._max_failures} (each failed sample was replaced by another sample of its batch; "
                               f"pipe.stats() / pipe.explain() show the lanes' counters)")
        if self._max_failure_rate is not None and n >= 1000 and f / n > self._max_failure_rate:
            raise RuntimeError(f"forebay: failure rate {f / n:.2%} ({f} of {n}) exceeds max_failure_rate="
                               f"{self._max_failure_rate:.2%}")

    def check(self, plan: bool = True, steps: int = 300, print_report: bool = True,
              raise_on: _options.Severity | None = _options.Severity.ERROR) -> CheckReport:
        """Find problems with this pipeline's spec and plan, before reading a byte (see `forebay.check`).

        Rules the data cannot meet, oversampling without reuse, self-defeating windows, and with `plan` the
        planned share of batches that meet the rule (an error below the rule's `min_share`), GETs per sample and
        padding over `steps` steps. With `plan` on documents packed with a loss mask, the documents
        `DocumentPacking` cuts to a sample and those that lose every supervised target to the cut (this reads the
        document index and the cut documents' loss masks).

        Args:
            plan: Also plan `steps` steps and report on them.
            steps: Steps to plan.
            print_report: Print the report.
            raise_on: Raise `forebay.check.CheckFailed` when an issue is this severe or worse: `Severity.ERROR`
                (the default), `Severity.WARNING`, or `None` to only return the report.

        Returns:
            The report: a list of Issues (severity, title, detail, fix), worst first.

        Raises:
            forebay.check.CheckFailed: An issue reached `raise_on`."""
        from forebay.check import check

        return check(self, plan=plan, steps=steps, print_report=print_report, raise_on=raise_on)

    def diversity(self, windows: int = 8, steps: int = 50, epochs: int = 2, by: str | None = None) -> Across:
        """Measure how well the plan mixes its batches, through its first epochs and across its ranks, without IO.

        One plan view measures only the steps it covers: a plan can mix well at its start and cluster later, or on
        another rank. This plans `windows` windows of `steps` steps spread through the first `epochs` epochs, one
        straddling each epoch boundary, taking the ranks in turn, and compares each window's batches with the
        plan's intended distribution of `by`, after `where`, `rows` and the weights.

        Args:
            windows: The windows planned.
            steps: The steps in each window.
            epochs: The epochs the windows are spread through.
            by: The attribute whose groups should mix: a category, or one of integer values, such as a camera or
                a source. `None` groups by the attribute the plan's batch rule groups by, else by the label.

        Returns:
            Each window's diversity (distinct groups per batch against i.i.d. sampling, 1 as random as i.i.d.)
            and the groups it held none of, the lowest and the median diversity, and the steps between repeated
            uses of one row within a window (`forebay.tools.plan_metrics.Across`).

        Raises:
            ValueError: `by` is not an attribute that groups rows."""
        from forebay.tools.plan_metrics import diversity_across

        return diversity_across(self, windows, steps, epochs, by)

    def tradeoffs(self, candidates: list[Candidate] | None = None, steps: int = 300, print_report: bool = True,
                  **estimate_kw: Unpack[EstimateKw]) -> Tradeoffs:
        """Compare the cost and quality of candidate plans, all planned without reading data.

        By default the candidates are shuffles, and window plans with different reuse, pool and block sizes. For each
        one, the table reports the predicted samples/s and the stage that limits it, GET requests and MB per sample, the
        GET cost per epoch, read amplification, the label diversity of the batches and the share of batches that meet the
        plan's rule. Candidates that no other beats on every count are marked as the Pareto set. The result is a
        [`Tradeoffs`][forebay.tradeoffs.Tradeoffs] table.

        Args:
            candidates: Dictionaries of `Plan` overrides. `None` uses the default candidates above.
            steps: The steps planned for each candidate.
            print_report: Print the table.
            **estimate_kw: Arguments for `PlanView.estimate`, such as `decode_ms_per_sample=` or `step_ms=`.

        Returns:
            The tradeoffs table."""
        from forebay.tradeoffs import tradeoffs

        return tradeoffs(self, candidates, steps=steps, print_report=print_report, **estimate_kw)

    def _check_cpu(self) -> None:
        """A CPU pipeline (device None) uses only what runs without CUDA; the GPU-only parts raise (named)."""
        if self._patches is not None and self._patches.decompress is Decompress.GPU:
            raise RuntimeError("forebay: Pipeline.patches(decompress=forebay.Decompress.GPU) needs a CUDA device, and this "
                               "pipeline runs on the CPU (to_numpy(), to_torch('cpu'), or no to_*() call): decompress on "
                               "the CPU (decompress=forebay.Decompress.CPU / AUTO) or pick a GPU with to_torch('cuda')")
        for vd in ([self._video, *self._more_videos] if self._video is not None else []):
            gpu_only = [(vd.decode in (VideoDecode.NVDEC, VideoDecode.HYBRID), f"decode={vd.decode!r}"),
                        (self._tuning is not None and bool(self._tuning.video.gpu_pool_mb),
                         "a GPU decoded pool (forebay.tuning.Video(gpu_pool_mb=))")]
            for on, what in gpu_only:
                if on:
                    raise RuntimeError(f"forebay: Pipeline.video({what}) needs a CUDA device, and this pipeline runs on "
                                       "the CPU (to_numpy(), to_torch('cpu'), or no to_*() call): decode on the CPU "
                                       "(decode=forebay.VideoDecode.CPU / AUTO) or pick a GPU with to_torch('cuda')")
        for f in self._maps:
            if getattr(f, "cuda_only", False):
                raise RuntimeError(f"forebay: the {type(f).__name__} stage runs on a CUDA device only so far; the CPU "
                                   "path (to_numpy(), to_torch('cpu'), or no to_*() call) runs .map / .text stages: pick "
                                   "a GPU with to_torch('cuda')")

    def __iter__(self) -> _Gen:
        g = self._iterate()
        _LIVE_ITERATORS.add(g)  # (closed at interpreter exit if still open: see _close_live_iterators)
        return g

    def _iterate(self) -> _Gen:
        object.__setattr__(self, "_resume_step", None)  # (this iteration starts at the resume point itself)
        self._state.pop(_NEXT_STEP, None)  # (a proposal of an earlier iteration is not this one's progress)
        self._state.pop(_NEXT_POSITION, None)
        self._state.pop("_supervised", None)  # (a token lane's loss-mask counts: this iteration's own, if any)
        self._pin_fingerprint()
        self._check_lanes()
        self._check_built_targets()
        if not self._state.get("_checked"):
            from forebay.check import warn_on_start

            self._state["_checked"] = True
            warn_on_start(self)
        if self._library == "numpy" and any(dt is DType.BFLOAT16 for _, dt, _, _, _ in self._tensors):
            from forebay.arrays import BFLOAT16_NUMPY

            raise TypeError(BFLOAT16_NUMPY)
        if self._device is None and not self._devices:
            self._check_cpu()
        elif getattr(_forebay, "HAS_CUDA", False):
            # The built-in Triton kernels compiled for this GPU before any lane loads them (once per
            # process; on failure they run from the embedded baseline PTX, with a warning).
            from forebay.kernels import ensure_compiled

            for d in (self._devices or ((self._device,) if self._device is not None else ())):
                ensure_compiled(d)
        lanes: list[_Lane] = []
        if self._devices and len(self._devices) > 1:
            # One lane per device in this process: device i is data-parallel rank r * n + i.
            n, size, r = len(self._devices), self.plan.world_size, self.plan.rank
            subs = [_checked(replace(self, plan=replace(self.plan, world_size=size * n, rank=r * n + i), _devices=(),
                                     _device=d)) for i, d in enumerate(self._devices)]
            its = [iter(sp) for sp in subs]
            def gen() -> _Gen:
                while True:
                    outs = [next(it) for it in its]
                    if not lanes:  # the sub-pipelines' lanes exist once they have started
                        lanes.extend(lane for sp in subs for lane in sp._state["stats"]["lanes"])
                    self._propose(outs[0][0] + 1)
                    yield outs[0][0], [b for _, b in outs]

            def n_of_devices(item: _Step) -> int:
                return sum(len(b["row"] if "row" in b else b.get("position", [])) for b in item[1])

            yield from self._timed(gen(), lanes, n_of_devices)
            return

        def n_of(item: _Step) -> int:
            b = item[1]
            if self._maps:
                return int(self._state.get("_mapped_n", 0))
            if isinstance(b, dict):
                return len(b["row"] if "row" in b else b.get("position", []))
            return self.plan.local_batch_size  # a custom collate's non-dict batch
        if self._more_images or (self._tensors and self._image is not None) or (self._bytes and self._python is None):
            yield from self._timed(self._pipelined(lambda p: p._iter_multi(lanes)), lanes, n_of)
            return
        if self._tensors:
            yield from self._timed(self._pipelined(lambda p: p._iter_tensors(lanes)), lanes, n_of)
            return
        if self._tokens is not None:
            if self._tokens.loss_mask:  # (each batch's supervised targets per source, which _timed_loop adds up)
                self._state["_supervised"] = collections.deque()
            yield from self._timed(self._pipelined(lambda p: p._iter_tokens(lanes)), lanes, n_of)
            return
        if self._patches is not None:
            yield from self._timed(self._pipelined(lambda p: p._iter_patches(lanes)), lanes, n_of)
            return
        if self._python is not None:
            from forebay.python_stage import iter_python

            yield from self._timed(self._pipelined(lambda p: iter_python(p, lanes)), lanes, n_of)
            return
        if self._video is not None and self._more_videos:
            yield from self._timed(self._pipelined(lambda p: p._iter_multi_video(lanes)), lanes, n_of)
            return
        if self._video is not None:
            yield from self._timed(self._pipelined(lambda p: p._iter_video(lanes)), lanes, n_of)
            return
        if self._audio is not None:
            yield from self._timed(self._pipelined(lambda p: p._iter_audio(lanes)), lanes, n_of)
            return
        yield from self._timed(self._pipelined(lambda p: p._iter_image(lanes)), lanes, n_of)

    def _multi_window_lens(self, specs: Sequence[_Image]) -> tuple[int, ...]:
        """Each row's bytes over every lane's columns (image columns + tensors), from the manifest."""
        import numpy as np

        from forebay.tools.union import _read_manifest

        rows, _, _ = _read_manifest(self.plan.source.uri, getattr(self.plan.source, "endpoint", None))
        cols = [m.column for m in specs] + [t[0] for t in self._tensors]
        total = np.zeros(rows.num_rows, np.int64)
        for c in cols:
            total += np.asarray(rows[f"{c}.len"], np.int64)
        return tuple(int(x) for x in total)

    def _lane_subs(self) -> list[tuple[str, Self]]:
        """The one-lane pipelines a pipeline of several lanes runs, as `(name, pipeline)`.

        Each image column, then the tensors (`"tensors"`). Execution and `plan_view` both use them, so a preview reads what the lanes read. Every lane plans the same
        rows, by the bytes of all their columns when a window or rule groups the reads; the first delivers the
        fields, except list fields, which the join gathers by its delivered rows."""
        p = self.plan
        specs = ([self._image] if self._image is not None else []) + list(self._more_images)
        wl = self._multi_window_lens(specs) if (p.window is not None or p.rule is not None) else None
        lists = _list_fields(self)
        own = tuple(n for n in self._fields if n not in lists)
        subs = [(m.column, replace(self, _image=m, _more_images=(), _tensors=(), _bytes=(), _fields=own if i == 0 else (),
                                   _maps=(), _window_lens=wl)) for i, m in enumerate(specs)]
        if self._tensors:
            subs.append(("tensors", replace(self, _image=None, _more_images=(), _fields=(), _maps=(),
                                            _window_lens=wl, _bytes=())))
        if self._bytes:
            subs.append(("bytes", self._bytes_sub()))
        return subs

    def _plan_view_lanes(self, steps: int, start: int | None, shuffle: ShuffleSpec | None) -> PlanView:
        """The plan view of a pipeline of several lanes.

        The first lane's samples and steps, with every lane's bytes and requests as columns of their own
        (`bytes_<lane>`, `gets_<lane>`, ...) and summed into `bytes`, `reads`, `gets` and `fetched`."""
        from forebay.plan_view import PlanView

        views = [(name, sub._plan_view(steps, start, shuffle)) for name, sub in self._lane_subs()]
        first = views[0][1]
        samples, steps_t = dict(first.samples), dict(first.steps)
        for name, v in views:
            if not np.array_equal(v.samples["row"], first.samples["row"]):
                raise RuntimeError(f"forebay: plan_view: the {name} lane plans other rows than the {views[0][0]} lane")
            samples[f"bytes_{name}"] = v.samples["bytes"]
            for k in ("reads", "bytes", "gets", "fetched"):
                if k in v.steps:
                    steps_t[f"{k}_{name}"] = v.steps[k]
        samples["bytes"] = np.sum([np.asarray(v.samples["bytes"], np.int64) for _, v in views], axis=0)
        for k in ("reads", "bytes", "gets", "fetched"):
            if all(k in v.steps for _, v in views):
                steps_t[k] = np.sum([np.asarray(v.steps[k], np.int64) for _, v in views], axis=0)
        return PlanView(samples, steps_t, kind=first.kind, shuffle=first.shuffle, epoch_samples=first.epoch_samples,
                        source=first.source, batch=first.batch, ceiling=first.ceiling)

    def _iter_multi(self, lanes: list[_Lane]) -> _Gen:
        """Several lanes over one plan (image columns + tensors), advanced in lockstep.

        Every lane
        plans the same rows per step (checked), their batches merge (shared keys once; failures
        summed; colliding keys prefixed with the lane's column), then .fields()."""
        if any(m.buckets for m in ([self._image] if self._image is not None else []) + list(self._more_images)):
            raise ValueError("several lanes in one pipeline cannot use image buckets (each lane would batch "
                             "its own shapes)")
        th = self._lane_threads(len(self._more_images) + (self._image is not None))
        subs = [(name, _checked(sub if name == "tensors" else replace(sub, _threads=th)))
                for name, sub in self._lane_subs()]
        if self._native_join():
            yield from self._iter_joined(lanes, subs)
            return
        from forebay.python_stage import iter_python

        if self._bytes and (self.plan.window is not None or self.plan.rule is not None):
            raise ValueError("Pipeline.raw_bytes beside other lanes takes no window plan or rule (the lanes would group "
                             "their reads apart)")
        gens = [sub._iter_tensors(lanes, joined=True) if name == "tensors" else iter_python(sub, lanes)
                if name == "bytes" else sub._iter_image(lanes, joined=True) for name, sub in subs]
        # (every lane plans the same samples: one copy of their keys; the draw keys are equal by construction)
        shared = {"row", "position", "epoch", "draw", "label", "_valid"}
        lists = _list_gather(self)  # (by the joined rows: after every lane's replacements)
        lib = self._lib
        names = [name for name, _ in subs]
        while True:
            reports = [next(g) for g in gens]
            _check_join(names, reports, _JOIN_IDENTITY, "lanes")  # (before any replacement can hide a shift)
            outs, _ = _whole_examples(reports, self._failed_step, lib)
            step = outs[0][0]
            rows0 = outs[0][1]["row"]
            merged: Batch = {}
            for (name, _), (_, b) in zip(subs, outs):
                for k, v in b.items():
                    if k in ("failures", "skipped"):
                        merged[k] = merged.get(k, 0) + (v or 0)
                    elif k not in merged:
                        merged[k] = v
                    elif k not in shared:
                        merged[camera_key(name, k)] = v
            if lists is not None:
                got = _gathered(lists, np.asarray(rows0, np.int64), merged.get("_valid"))
                merged.update({k: lib.device(v) for k, v in got.items()})
            self._propose(step + 1)
            yield step, merged

    def _native_join(self) -> bool:
        """Whether the join runs natively: one image column of items beside tensors (`_iter_joined`)."""
        return (self._image is not None and self._image.clips is None and not self._more_images
                and bool(self._tensors) and not self._bytes)

    def _iter_joined(self, lanes: list[_Lane], subs: list[tuple[str, Self]]) -> _Gen:
        """An image lane and a tensor lane over one plan, joined natively.

        Both lanes take the plan's groups from one shared feed and report their failed examples; the native join
        checks each step's examples agree, settles the failures of both lanes once and resolves both with the same
        decision (`_forebay.Join`), so slot i of every output is one example and each failed example counts once."""
        (iname, isub), (tname, tsub) = subs
        feed = _forebay.JoinFeed(2)
        ilane, image_of = isub._image_lane(lanes, feed=feed)
        tlane, tensor_of = tsub._tensor_lane(lanes, feed=feed)
        join = _forebay.Join([ilane, tlane], [iname, tname], failed_step=self._failed_step.value)
        shared = {Meta.ROW.value, Meta.POSITION.value, Meta.EPOCH.value, Meta.DRAW.value, ImageKey.LABEL.value,
                  "_valid"}
        lists = _list_gather(self)
        lib = self._lib
        while True:
            step, (ib, tb), failures, _ = join.next()
            _, merged, _ = image_of(ib)  # (step only: nothing shifts, so a step names its position)
            _, tensors = tensor_of(tb)
            for k, v in tensors.items():
                if k not in merged:
                    merged[k] = v
                elif k not in shared and k not in (Meta.FAILURES.value, Meta.SKIPPED.value):
                    merged[camera_key(tname, k)] = v
            merged[Meta.FAILURES.value] = failures
            if lists is not None:
                got = _gathered(lists, np.asarray(merged[Meta.ROW.value], np.int64), merged.get("_valid"))
                merged.update({k: lib.device(v) for k, v in got.items()})
            self._propose(step + 1)
            yield step, merged

    def _iter_audio(self, lanes: list[_Lane]) -> _Gen:
        lib = self._lib
        au = self._audio
        assert au is not None
        args, kw = self._audio_args()
        lane_fields = _lane_fields(self)
        lane = _forebay.AudioLane(*args, **kw, fields=lane_fields, failed_step=self._failed_step.value)
        lanes.append(lane)
        while True:
            step, audio, len_b, row_b, pos_b, bucket, failures, epoch_b, valid, field_ts, replaced = lane.next()
            a = lib.wrap(audio)
            if au.channels == 1:
                # [B, 1, S] -> [B, S]; forebay's own tensors (to_dlpack / to_numpy) reshape, they don't index.
                own = isinstance(a, (_forebay.GpuTensor, _forebay.HostTensor))
                a = a.reinterpret(a.dtype, [a.shape[0], a.shape[-1]]) if own else a[:, 0]
            batch = {AudioKey.AUDIO.value: a, AudioKey.LENGTH.value: lib.host(np.frombuffer(len_b, np.int64)),
                     Meta.ROW.value: np.frombuffer(row_b, np.int64), Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                     Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64), AudioKey.BUCKET.value: bucket, Meta.FAILURES.value: failures,
                     AudioKey.REPLACED.value: replaced, "_valid": valid,
                     **{n: lib.wrap(t) for n, t in field_ts}}
            self._propose(step + 1)
            yield step, batch

    def _iter_tensors(self, lanes: list[_Lane], joined: bool = False) -> _Gen:
        """The tensor lane's batches.

        `joined`: beside other lanes resolved here, each failed example is zeroed and reported (`_zeroed`, with the
        `_payload` keys) for `_whole_examples`."""
        lane, batch_of = self._tensor_lane(lanes, joined)
        while True:
            step, batch = batch_of(lane.next())
            self._propose(step + 1)
            yield step, batch

    def _tensor_lane(self, lanes: list[_Lane], joined: bool = False,
                     feed: _forebay.JoinFeed | None = None) -> tuple[Any, Callable[[Any], _Step]]:
        """The tensor lane (appended to `lanes`) and the function that turns its `next()` into a step's batch.

        `joined`: the batches carry `_zeroed` and `_payload` for `_whole_examples`. `feed`: the lane takes its groups
        from a native join's shared feed and reports its failures to that join."""
        import numpy as np

        lib = self._lib
        args, kw = self._tensor_args()
        lane_fields = _lane_fields(self)
        lane = _forebay.TensorLane(*args, **kw, fields=lane_fields, failed_step=self._failed_step.value,
                                   report_failures=joined or feed is not None, feed=feed)
        lanes.append(lane)

        def batch_of(got: Any) -> _Step:
            step, tensors, row_b, pos_b, failures, epoch_b, valid, field_ts, len_bs, (_, zeroed) = got
            rows = np.frombuffer(row_b, np.int64)
            batch = {name: lib.wrap(t) for name, t in tensors}
            batch.update({Meta.ROW.value: rows, Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                          Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64), Meta.FAILURES.value: failures,
                          "_valid": valid})
            if lane_fields:
                batch.update({n: lib.wrap(t) for n, t in field_ts})
            for (name, _dt, _shape, ragged, _dec), len_b in zip(self._tensors, len_bs):
                if ragged:
                    batch[length_of(name)] = lib.host(np.frombuffer(len_b, np.int64))
            if joined:  # (for the join of several lanes: this lane's failed examples, zeroed)
                batch["_zeroed"] = zeroed
                batch["_payload"] = tuple(k for t in self._tensors for k in (t[0], length_of(t[0])) if k in batch)
            return step, batch

        return lane, batch_of

    def _positional(self) -> bool:
        """Whether the plan is a function of the position: position `p` is in step `p // global_batch_size`."""
        pl = self._planner()
        return isinstance(pl, _forebay.TokenPlanner) or pl.row_positions(0, []) is not None

    def _check_token_plan(self) -> None:
        """Raise on plan settings a token pipeline does not take.

        Raises:
            ValueError: The plan has units, a window, a rule, `where`, an order, an epoch size, `Runs`, or draws
                other than `Draws.PER_USE`."""
        p = self.plan
        off = [n for n, on in (("units", p.units is not None), ("window", p.window is not None),
                               ("rule", p.rule is not None), ("where", p.where is not None),
                               ("order", p.order is not None), ("epoch_size", p.epoch_size is not None),
                               ("draws", p.draws is not Draws.PER_USE),
                               ("shuffle=Runs", isinstance(p.shuffle, Runs))) if on]
        if off:
            raise ValueError(f"forebay: Pipeline.tokens plans windows of token streams: Plan({', '.join(off)}) does "
                             "not apply (order them with shuffle=Shuffle.GLOBAL, Blocks or Shuffle.NONE)")
        if p.weights is not None and not (isinstance(p.weights, Mixture) and p.weights.proportion is not None):
            raise ValueError("forebay: Pipeline.tokens blends sources with Plan(weights=forebay.Mixture(attr, "
                             "proportion={...}))")

    def _token_sources(self) -> tuple[NDArray, list[float]]:
        """Each row's source code (0 .. k) and each source's weight, from `Plan(weights=Mixture(...))`.

        A row `Plan(rows=)` leaves out has the code `_UNSELECTED`: the lane builds the streams without it.

        Raises:
            ValueError: A source of the mixture has no selected rows."""
        cached = self._state.get("_token_sources")
        if cached is not None:
            return cast("tuple[NDArray, list[float]]", cached)
        from forebay.spec import _code_of, _groups

        p = self.plan
        n = len(cast(Dataset, p.source))
        selected = None if p.rows is None else _working.selection(p.rows, n)
        if selected is not None and not selected.any():
            raise ValueError("forebay: Pipeline.tokens: Plan(rows=) selects no rows")
        if p.weights is None:
            out: tuple[NDArray, list[float]] = (np.zeros(n, np.uint32), [1.0])
        else:
            mix = cast(Mixture, p.weights)
            assert mix.proportion is not None
            attrs = self.attributes()
            g, _, _ = _groups(attrs, mix.attr)
            if g is None:
                raise ValueError("Mixture over tags is ambiguous: mix over a category")
            uniq, codes = np.unique(np.asarray(g), return_inverse=True)
            codes = codes.astype(np.uint32)
            if selected is not None:
                empty = [str(uniq[i]) for i in range(len(uniq)) if not selected[codes == i].any()]
                if empty:
                    raise ValueError(f"forebay: Pipeline.tokens: Plan(rows=) selects no rows of {mix.attr} {empty}: "
                                     "select rows of every source, or index without them")
            named = {int(np.searchsorted(uniq, _code_of(attrs, mix.attr, k))): float(v)
                     for k, v in mix.proportion.items()}
            if any(not v >= 0 for v in named.values()):
                raise ValueError("Mixture(proportion=): shares must be non-negative")
            # Natural shares: each source's windows (a planner with even weights reads only the manifest).
            listed = codes if selected is None else np.where(selected, codes, _UNSELECTED).astype(np.uint32)
            args, kw = self._token_args((listed, [1.0] * len(uniq)))
            kw.pop("device", None)
            kw.pop("shuffle_documents", None)  # (the windows per source do not depend on the order)
            windows = np.asarray(_forebay.TokenPlanner(*args, **kw).sources()["windows"], float)
            total_named = sum(named.values())
            scale = 1.0 / total_named if total_named > 1 else 1.0
            rest = [i for i in range(len(uniq)) if i not in named]
            left = max(0.0, 1.0 - total_named * scale)
            if not rest and left > 0:
                scale = 1.0 / total_named
            weights = [named.get(i, 0.0) * scale for i in range(len(uniq))]
            natural = float(windows[rest].sum()) if rest else 0.0
            for i in rest:
                weights[i] = left * float(windows[i]) / natural if natural else 0.0
            keep = [w > 0 for w in weights]
            if not all(keep):
                raise ValueError(f"Mixture(proportion=): every source needs a positive share (zero for "
                                 f"{[str(uniq[i]) for i, k in enumerate(keep) if not k]}); index without them instead")
            out = (codes, weights)
        if selected is not None:
            out = (np.where(selected, out[0], _UNSELECTED).astype(np.uint32), out[1])
        self._state["_token_sources"] = out
        return out

    def _token_args(self, sources: tuple[NDArray, list[float]] | None = None
                    ) -> tuple[tuple[str, int, int, NDArray, list[float]], _LaneKw]:
        """TokenLane / TokenPlanner arguments of this pipeline."""
        from forebay.kinds import kinds as kinds_of

        tk, p = self._tokens, self.plan
        assert tk is not None
        codes, weights = self._token_sources() if sources is None else sources
        kinds = kinds_of(p.source)
        kind = kinds.get(tk.column)
        if kind is None or kind.dtype not in (DType.UINT16, DType.UINT32, DType.INT32):
            raise ValueError(f"forebay: Pipeline.tokens: column {tk.column!r} is not token ids (index the corpus with "
                             "forebay.index.tokens)")
        sh = p.shuffle
        whole_epoch = (1 << 64) - 1  # (a pool of every chunk)
        if isinstance(sh, Blocks):
            chunk, pool, ordered = int(sh.block), int(sh.window or 64), False
        elif tk.packing is not None:  # (GLOBAL and NONE pack the whole epoch, a document per read)
            chunk, pool, ordered = 1, whole_epoch, sh is Shuffle.NONE
        elif sh is Shuffle.NONE:
            chunk, pool, ordered = 0, 1, True
        else:
            chunk, pool, ordered = 1, 1, False
        kw: _LaneKw = dict(token_bytes=2 if kind.dtype is DType.UINT16 else 4, chunk=chunk, pool=pool, seed=p.seed,
                           ordered=ordered, start_step=self._start_step, dp_size=p.world_size, dp_rank=p.rank,
                           device=self._device, max_batches_out=self._max_batches_out, lookahead=self._lookahead,
                           io_limit=max(self._io_limit, 32), endpoint=p.source.endpoint, region=p.source.region,
                           manifest=self._manifest, column=tk.column, last=p.last.value)
        if self._tuning is not None:
            kw["tuning"] = self._tuning.as_kw()
        docs, fim = tk.documents, tk.fim
        eos = next((e for e in (docs.eos if docs else None, fim.eos if fim else None) if e is not None), None)
        if eos is not None:
            kw["eos"] = int(eos)
        if docs is not None:
            kw.update(cu_seqlens=docs.cu_seqlens, segment_ids=docs.segment_ids, position_ids=docs.position_ids)
        if tk.loss_mask:
            kw["loss_mask"] = True
        if tk.dtype is DType.INT32:
            kw["int64"] = False
        if tk.document_order is DocumentOrder.SHUFFLED:
            kw["shuffle_documents"] = True
        if tk.packing is not None:
            if not any(c in kinds for c in ("doc_lengths", "doc_ends")):
                raise ValueError("forebay: DocumentPacking needs a document index: index Megatron .bin/.idx or "
                                 "datatrove .ds files, or tokenize with forebay.index.tokenize")
            kw["packing"] = int(tk.packing.pad_id)
        if fim is not None:
            kw["fim"] = (float(fim.rate), float(fim.spm_rate), int(fim.prefix_id), int(fim.middle_id),
                         int(fim.suffix_id))
        return (p.source.uri, p.local_batch_size, tk.seq_len, codes, weights), kw

    def _iter_tokens(self, lanes: list[_Lane]) -> _Gen:
        lib = self._lib
        tk = self._tokens
        assert tk is not None
        args, kw = self._token_args()
        lane = _forebay.TokenLane(*args, **kw)
        lanes.append(lane)
        if "_planner" not in self._state:
            self._state["_planner"] = self._planner()
        planner = self._state["_planner"]
        local = self.plan.local_batch_size
        supervised = self._state.get("_supervised")
        n_sources = len(args[4])
        while True:
            step, tokens, pos_b, src_b, win_b, ep_b, row_b, (cu_b, max_seqlen, seg_b, pid_b, loss_b) = lane.next()
            positions = np.frombuffer(pos_b, np.int64)
            # A Last.PARTIAL epoch's last step: its real samples, a prefix of the batch (the rest is padding).
            n, seq = int(planner.valid(step)), tk.seq_len
            per_sample: dict[str, Any] = {
                TokenKey.TOKENS.value: lib.wrap(tokens), Meta.POSITION.value: positions,
                Meta.EPOCH.value: np.asarray(planner.epochs_of(positions.tolist()), np.int64),
                Meta.ROW.value: np.frombuffer(row_b, np.int64), TokenKey.SOURCE.value: np.frombuffer(src_b, np.int64),
                TokenKey.WINDOW.value: np.frombuffer(win_b, np.int64),
                TokenKey.SOURCE_EPOCH.value: np.frombuffer(ep_b, np.int64)}
            if tk.loss_mask:
                mask = np.frombuffer(loss_b, np.float32).reshape(local, seq)
                per_sample[TokenKey.LOSS_MASK.value] = mask
                if supervised is not None:  # (counted on the host, before the upload: no device sync)
                    src = per_sample[TokenKey.SOURCE.value][:n]
                    supervised.append((np.bincount(src, weights=mask[:n].sum(axis=1), minlength=n_sources),
                                       np.bincount(src, minlength=n_sources) * seq))
            docs = tk.documents
            if docs is not None and docs.segment_ids:
                per_sample[TokenKey.SEGMENT_IDS.value] = np.frombuffer(seg_b, np.int32).reshape(local, seq)
            if docs is not None and docs.position_ids:
                per_sample[TokenKey.POSITION_IDS.value] = np.frombuffer(pid_b, np.int32).reshape(local, seq)
            batch = _narrow(per_sample, n, local) if n < local else per_sample
            for k in (TokenKey.LOSS_MASK, TokenKey.SEGMENT_IDS, TokenKey.POSITION_IDS):
                if k.value in batch:
                    dt = "float32" if k is TokenKey.LOSS_MASK else "int32"
                    batch[k.value] = lib.device(np.ascontiguousarray(batch[k.value]), dt)
            if docs is not None and docs.cu_seqlens:
                cu = np.frombuffer(cu_b, np.int32)
                if n < local:  # (each padding sample is one segment: the real samples' end is a boundary)
                    cu = cu[cu <= n * seq]
                    max_seqlen = int(np.diff(cu).max()) if len(cu) > 1 else 0
                batch[TokenKey.CU_SEQLENS.value] = lib.device(cu, "int32")
                batch[TokenKey.MAX_SEQLEN.value] = int(max_seqlen)
            batch[Meta.FAILURES.value] = 0
            batch["_valid"] = n
            self._propose(step + 1)
            yield step, batch

    def _iter_multi_video(self, lanes: list[_Lane]) -> _Gen:
        """Several video columns (cameras) over one plan, advanced in lockstep.

        Every lane plans the
        same units, starts and draws (one plan), so the clips are synchronised. Per camera
        batch[column], batch[column + ".frame"] / [".crop"]; shared keys once."""
        assert self._video is not None
        specs = [self._video, *self._more_videos]
        # (the first lane delivers the fields: the lanes plan the same units; list fields are gathered by the
        # joined batch's rows or units)
        lists = _list_fields(self)
        own_fields = tuple(n for n in self._fields if n not in lists)
        subs = [(m.column, _checked(replace(self, _video=m, _more_videos=(), _fields=own_fields if i == 0 else (),
                                            _maps=()))) for i, m in enumerate(specs)]
        gens = [sub._iter_video(lanes, joined=True) for _, sub in subs]
        own = ("video", "frame", "crop", "audio", "short")
        per_unit = self.unit_attributes() is not None
        gather = _list_gather(self, by_unit=per_unit)
        lib = self._lib
        names = [name for name, _ in subs]
        while True:
            reports = [next(g) for g in gens]
            _check_join(names, reports, _CAMERA_IDENTITY, "video lanes")  # (before any replacement can hide a shift)
            # (a failed clip is replaced, whole, in every camera)
            outs, swaps = _whole_examples(reports, self._failed_step, lib)
            for _, b_ in outs:
                b_[VideoKey.REPLACED.value] = swaps
            step = outs[0][0]
            merged: Batch = {}
            for (name, _), (_, b) in zip(subs, outs):
                for k, v in b.items():
                    if k == VideoKey.VIDEO:
                        merged[name] = v
                    elif k in own:
                        merged[camera_key(name, k)] = v
                    elif k in ("failures", "skipped"):
                        merged[k] = merged.get(k, 0) + (v or 0)
                    elif k not in merged:
                        merged[k] = v
            if gather is not None:
                at = np.asarray(merged[VideoKey.UNIT.value] if per_unit else merged[Meta.ROW.value], np.int64)
                merged.update({k: lib.device(v) for k, v in _gathered(gather, at, merged.get("_valid")).items()})
            self._propose(step + 1)
            yield step, merged

    def _iter_video(self, lanes: list[_Lane], joined: bool = False) -> _Gen:
        """The video lane's batches.

        `joined`: beside other cameras, each failed clip is zeroed and reported (`_zeroed`, with the `_payload`
        keys) for `_whole_examples`."""
        lib = self._lib
        vd, p = self._video, self.plan
        assert vd is not None
        args, kw = self._video_args()
        per_unit = self.unit_attributes() is not None
        lane_fields = _lane_fields(self, by_unit=per_unit)
        lane = _forebay.VideoLane(*args, **kw, fields=lane_fields, fields_by_unit=per_unit,
                                  failed_step=self._failed_step.value, report_failures=joined)
        lanes.append(lane)
        while True:
            step, frames, audio, label_b, row_b, pos_b, start_b, meta, label_t, field_ts = lane.next()
            (failures, skipped, (replaced, zeroed), end_position, bucket, short, frame_b, crop_b, unit_b, feats, epoch_b,
             valid) = meta
            rows = np.frombuffer(row_b, np.int64)
            units = np.frombuffer(unit_b, np.int64)
            batch = {
                VideoKey.VIDEO.value: lib.wrap(frames),
                **({VideoKey.AUDIO.value: lib.wrap(audio)} if audio is not None else {}),
                VideoKey.LABEL.value: (lib.wrap(label_t) if label_t is not None
                          else lib.device(np.frombuffer(label_b, np.int64), "int64")),
                Meta.ROW.value: rows,
                Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64),
                VideoKey.START.value: np.frombuffer(start_b, np.float64),
                Meta.FAILURES.value: failures,
                Meta.SKIPPED.value: skipped,
                VideoKey.REPLACED.value: replaced,
                VideoKey.BUCKET.value: bucket,
                VideoKey.SHORT.value: short,
                VideoKey.FRAME.value: lib.host(np.frombuffer(frame_b, np.int64).reshape(len(rows), -1)),
                VideoKey.CROP.value: lib.host(np.frombuffer(crop_b, np.float32).reshape(-1, 4)),
                VideoKey.UNIT.value: units,
                "_valid": valid,
            }
            for (name, rate, _s, _d, shape), (t, n) in zip(vd.feats, feats):
                ft = lib.wrap(t)
                if rate is None and len(shape) == 1:  # (a whole item of shape (n,): [B, n], not [B, n, 1])
                    ft = ft.reshape(len(rows), shape[0])
                batch[name] = ft
                batch[length_of(name)] = lib.host(np.frombuffer(n, np.int64))
            if lane_fields:
                batch.update({n: lib.wrap(t) for n, t in field_ts})
            if joined:  # (for the join of several cameras: this lane's failed clips, zeroed)
                batch["_zeroed"] = zeroed
                batch["_payload"] = tuple(k for k in (VideoKey.VIDEO.value, VideoKey.AUDIO.value,
                                                      *(k for f in vd.feats for k in (f[0], length_of(f[0]))))
                                          if k in batch)
            self._propose(step + 1, end_position)
            yield step, batch

    def _tensor_codecs(self, columns: Iterable[str]) -> dict[str, Codec]:
        """How the dataset stores each column: `Codec.FBZC` for a compressed tensor, else `Codec.RAW`."""
        from forebay.kinds import kinds as kinds_of

        ks = kinds_of(self.plan.source)
        return {c: Codec.FBZC if c in ks and ks[c].codec is Codec.FBZC else Codec.RAW for c in columns}

    def _tensor_args(self) -> tuple[tuple[str, int, list[tuple[str, str, list[int], bool, str, bool]]], _LaneKw]:
        """TensorLane / TensorPlanner arguments of this pipeline."""
        p = self.plan
        kw: _LaneKw = dict(seed=p.seed, start_step=self._start_step, dp_size=p.world_size, dp_rank=p.rank,
                           shuffle=p.shuffle.value, device=self._device, max_batches_out=self._max_batches_out, io_limit=max(self._io_limit, 32),
                  endpoint=p.source.endpoint, region=p.source.region)
        kw.update(self._spec_kw())
        codecs = self._tensor_codecs(t[0] for t in self._tensors)
        gpu = {n: self._gpu_decompress(dec, "Pipeline.tensor(decompress=)") for n, _, _, _, dec in self._tensors
               if codecs[n] is Codec.FBZC}
        kw.update(threads=self._worker_threads(), nvcomp_lib=_nvcomp_path() if any(gpu.values()) else None)
        return (p.source.uri, p.local_batch_size,
                [(n, d.value, s, r, codecs[n].value, gpu.get(n, False)) for n, d, s, r, _ in self._tensors]), kw

    def _gpu_decompress(self, decompress: Decompress, what: str) -> bool:
        """Whether a compressed column decompresses on the GPU, from its `decompress` option."""
        if decompress is Decompress.CPU:
            return False
        if self._device is None:
            if decompress is Decompress.GPU:
                raise RuntimeError(f"forebay: {what} GPU needs a CUDA device, and this pipeline runs on the CPU "
                                   "(to_numpy(), to_torch('cpu'), or no to_*() call): use forebay.Decompress.CPU / "
                                   "AUTO or pick a GPU with to_torch('cuda')")
            return False
        if _nvcomp_path() is None:
            if decompress is Decompress.GPU:
                raise ImportError(f"{what} forebay.Decompress.GPU needs nvCOMP: pip install nvidia-libnvcomp-cu13 "
                                  "(CUDA 13) or nvidia-libnvcomp-cu12")
            return False
        return True

    def _audio_args(self) -> tuple[tuple[str, int], _LaneKw]:
        """AudioLane / AudioPlanner arguments of this pipeline."""
        p, au = self.plan, self._audio
        assert au is not None
        kw: _LaneKw = dict(
            rate=au.rate, channels=au.channels, max_seconds=au.max_seconds,
            window=au.window, bucket_edges=None if au.buckets is None else list(au.buckets), blob=au.blob,
            seed=p.seed, start_step=self._start_step, dp_size=p.world_size, dp_rank=p.rank, shuffle=p.shuffle.value,
            threads=self._worker_threads(), lookahead=self._lookahead, device=self._device,
            max_batches_out=self._max_batches_out, io_limit=self._io_limit, endpoint=p.source.endpoint,
            region=p.source.region)
        if au.budget is not None:
            b = au.budget
            kw["budget"] = (float(b.seconds), [float(x) for x in (b.bucket_seconds or ())],
                            None if b.quadratic is None else float(b.quadratic), bool(b.flush_epochs),
                            bool(b.padded))
        kw.update(self._spec_kw())
        if self._tuning is not None:
            kw.update(self._tuning.lane_kw("audio"))
        return (p.source.uri, p.local_batch_size), kw

    def _video_args(self) -> tuple[tuple[str, int, int], _LaneKw]:
        """VideoLane / VideoPlanner arguments of this pipeline."""
        vd, p = self._video, self.plan
        assert vd is not None
        vd = self._resolved_video(vd)  # (a pipeline iterated without a to_*() call: its stored size, checked here)
        decode, sessions, cpu_threads = self._video_decode(vd)
        kw: _LaneKw = dict(
            stride=vd.stride, fps=vd.fps, size=vd.size, seed=p.seed,
            offsets=None if vd.offsets is None else list(vd.offsets), spread=vd.spread, whole=vd.whole,
            start_step=self._start_step, dp_size=p.world_size, dp_rank=p.rank, shuffle=p.shuffle.value, sessions=sessions,
            device=self._device,
            max_batches_out=self._max_batches_out, io_limit=self._io_limit, endpoint=p.source.endpoint,
            # The video lane counts lookahead in items (clips in flight), the others in batches.
            # Hybrid: CPU workers only take clips whose batch is far enough ahead (their decode is
            # slower), so keep >= 16 batches in flight.
            lookahead=max(32, (max(self._lookahead, 16) if decode is VideoDecode.HYBRID else self._lookahead) * p.local_batch_size),
            region=p.source.region, manifest=vd.manifest, audio_rate=vd.audio_rate,
            audio_channels=vd.audio_channels, audio_seconds=vd.audio_seconds, feats=self._feats_arg(vd),
            start_position=self._start_position, source=p.source.kind.value, align=vd.align.value, short=vd.short.value,
            segments=p.units._args() if isinstance(p.units, Segments) else None,
            table=self._unit_table(),
            weights=None if p.weights is None or isinstance(p.weights, Term) else [float(w) for w in p.weights],
            buckets=None if vd.buckets is None else list(vd.buckets),
            sample_buckets=None if vd.sample_buckets is None else list(vd.sample_buckets),
            cpu_decoders=cpu_threads,
            crops=(self._unit_boxes() if vd.crop is VideoCrop.UNITS else
                   None if vd.crop is None else [tuple(map(float, b)) for b in vd.crop]),
            crops_per_unit=vd.crop is VideoCrop.UNITS, crop_jitter=vd.crop_jitter, fit=vd.fit.value, pad=vd.pad, blob=vd.column,
            unit_clamp=(list(map(tuple, p.units.clamp)) if isinstance(p.units, UnitTable) and p.units.clamp is not None
                        else None))
        spec = self._spec_kw()
        if "weights" in spec:
            spec["weights"] = [float(x) for x in spec["weights"]]
        kw.update(spec)
        if self._tuning is not None:
            kw.update(self._tuning.lane_kw("video"))
        return (p.source.uri, p.local_batch_size, vd.frames), kw

    def _feats_arg(self, vd: _Video) -> list[tuple[str, float | None, int, str, list[int]]]:
        """The video lane's tensor columns: (column, rate or None, rows per clip, dtype, row shape)."""
        out: list[tuple[str, float | None, int, str, list[int]]] = []
        codecs = self._tensor_codecs(f[0] for f in vd.feats)
        for name, rate, seconds, dtype, shape in vd.feats:
            if codecs[name] is not Codec.RAW:
                raise ValueError(f"Pipeline.tensor after .video(): column {name!r} is stored compressed "
                                 f"({codecs[name].value}); tensors attached to video clips must be stored raw "
                                 "(forebay.writer.Tensor(codec=forebay.Codec.RAW))")
            if rate is None:  # (the whole item: its first dimension is its rows)
                out.append((name, None, shape[0], dtype.value, list(shape[1:]) or [1]))
                continue
            secs = seconds if seconds is not None else vd.frames / float(vd.fps or 1.0)
            out.append((name, rate, max(1, round(secs * rate)), dtype.value, list(shape) or [1]))
        return out

    def _video_decode(self, vd: _Video) -> tuple[VideoDecode, int, int]:
        """Return (decoder, NVDEC sessions, CPU decode threads) of a video lane.

        `vd.decode` with AUTO resolved for the pipeline's device (HYBRID on a CUDA device, CPU on the CPU); the
        sessions and CPU decoders from `Tuning.video` (`sessions`, default one per NVDEC engine and at least 3; `cpu_decoders`), the decoders
        defaulting to 0 with NVDEC, on the CPU to the pipeline's worker threads (the decode threads
        also convert and resize there: K400 320p -> 16 x 224^2 on 12 threads, 6 / 12 decoders = 325 / 495
        clips/s), else half the cores (on a GPU device the CPU decoders share the cores with the GPU lanes'
        work)."""
        decode = vd.decode
        if decode is VideoDecode.AUTO:
            decode = VideoDecode.CPU if self._device is None else VideoDecode.HYBRID
        tv = self._tuning.video if self._tuning is not None else None
        sessions = tv.sessions if tv is not None and tv.sessions is not None else self._default_sessions()
        if decode is VideoDecode.NVDEC:
            threads = 0
        elif tv is not None and tv.cpu_decoders is not None:
            threads = tv.cpu_decoders
        else:
            threads = self._worker_threads() if self._device is None else max(1, self._process_cores() // 2)
        return decode, 0 if decode is VideoDecode.CPU else sessions, threads

    def _default_sessions(self) -> int:
        """Return the NVDEC sessions per video lane: one per engine of the device, and at least 3.

        One engine is busy at 3; an A100's five engines measured 181 / 249 / 277 clips/s at 3 / 5 / 8 sessions."""
        if self._device is None:
            return 3
        from forebay.capabilities import device_nvdec_engines

        return max(3, device_nvdec_engines(self._device))

    def _unit_table(self) -> tuple[list[int], list[float], list[float]] | None:
        """(video rows, starts, ends) of an explicit or annotation unit table, else None."""
        u = self.plan.units
        if isinstance(u, UnitTable):
            return list(u.video), list(u.start), list(u.end)
        ua = self.unit_attributes()
        if ua is None:
            return None
        return ua.row.tolist(), ua.start.tolist(), ua.end.tolist()

    def _unit_boxes(self) -> list[tuple[float, float, float, float]]:
        u = self.plan.units
        if not isinstance(u, UnitTable) or u.box is None:
            raise ValueError("crop=forebay.VideoCrop.UNITS needs a UnitTable with box=")
        return list(u.box)

    def _image_pool_kw(self) -> _LaneKw:
        """The image lane's GPU decoded pool size (window plans only).

        `Tuning.image.gpu_pool_mb`, and each row's (width, height) from the dataset's attributes when it has
        them: the pool then evicts by next use, and plan_view models its hits (none without them)."""
        if self.plan.window is None:
            return {}
        mb = (self._tuning.image.gpu_pool_mb or 0) if self._tuning is not None else 0
        if not mb:
            return {}
        kw = {"gpu_pool_mb": int(mb)}
        if self._image is not None and not self._image.clips:
            if "_pool_sizes" not in self._state:
                try:
                    a = self.attributes()
                    names = _forebay.size_columns(self._image.column, list(a.keys()))
                    self._state["_pool_sizes"] = None if names is None else [
                        (int(x), int(y)) for x, y in zip(a[names[0]], a[names[1]])]
                except ValueError:
                    self._state["_pool_sizes"] = None
            if self._state["_pool_sizes"] is not None:
                kw["pool_sizes"] = self._state["_pool_sizes"]
        return kw

    def _item_crops(self, lane: _forebay.ImageLane, img: Array, rows: I64, draws: I64,
                    lib: Library, drawn: NDArray, flipped: bytes) -> tuple[Array, Array | None]:
        """The (crop, flip) of an image batch's items as their decodes drew them.

        crop [B, 4] source x, y, w, h; flip [B], for map stages moving annotations with the image
        (forebay.geometric.crop_points, Pipeline.transform's targets). The lane reports them, replayed from each
        image's size as its decode read it (`drawn`, `flipped`); for images it did not read, an annotation set that
        defines `width` and `height` replays the draws from those; otherwise NaN crops and no flips."""
        import numpy as np

        if flipped and not np.isnan(drawn).any():
            return lib.host(drawn.copy()), lib.host(np.frombuffer(flipped, np.uint8).astype(bool))
        if "_wh" not in self._state:
            from forebay.annotations import set_sizes

            assert self._image is not None  # (an image lane's crops)
            self._state["_wh"] = None if self.plan.source.kind is SourceKind.PACK else set_sizes(self.plan.source,
                                                                                               self._image.column)
        wh = self._state["_wh"]
        if wh is not None:
            cb, fl = lane.item_crops((int(img.shape[-2]), int(img.shape[-1])), wh[0][rows], wh[1][rows], draws)
            return (lib.host(np.frombuffer(cb, np.float32).reshape(-1, 4).copy()),
                    lib.host(np.frombuffer(fl, np.uint8).astype(bool)))
        if flipped:
            return lib.host(drawn.copy()), lib.host(np.frombuffer(flipped, np.uint8).astype(bool))
        return lib.host(np.full((len(rows), 4), np.nan, np.float32)), None

    def _stage_pool(self) -> CpuPool:
        """The worker pool of this CPU pipeline's built-in stages: `Tuning.stages.threads` threads, else the cores.

        One per pipeline (made on first use), so the knob holds and pipelines in one process do not share
        workers."""
        n = (self._process_cores() if self._tuning is None or self._tuning.stages.threads is None
             else int(self._tuning.stages.threads))
        pool = self._state.get("_stage_pool")
        if pool is None or pool.threads != max(1, n):
            pool = self._state["_stage_pool"] = _forebay.CpuPool(n)
        return pool

    def _process_cores(self) -> int:
        """This process's share of the machine's cores.

        `forebay.host.cores()`, divided among the data-parallel processes that share the machine.

        A data-parallel plan (`rank` size > 1) on a GPU counts one process per visible GPU, up to the world
        size (torchrun: every rank sees every GPU of its node). Cores stated with `forebay.host.limits(cores=)`
        are already the process's share and are not divided."""
        from forebay.host import cores, stated_cores

        n, size = cores(), self.plan.world_size
        if size > 1 and stated_cores() is None and (self._device is not None or self._devices):
            gpus = getattr(_forebay, "cuda_device_count", lambda: 0)()
            if gpus > 1:
                n = max(1, n // min(size, gpus))
        return n

    def _worker_threads(self) -> int:
        """The decode / worker threads of one lane.

        The set threads (to_torch(threads=), a Tuning), else this process's share of the cores
        (`_process_cores`). (A100 box, 16 cores, rn18 input: threads 6 / 12 / 16 = 11.1k / 22.2k / 25.2k img/s
        from a primed dataset, 10.7k / 18.6k / 17.6k as-is.)"""
        return self._process_cores() if self._threads is None else self._threads

    def _lane_threads(self, lanes: int) -> int:
        """Decode threads per image lane when `lanes` run at once.

        The pipeline's threads, at most
        the cores shared among the lanes, at least 2 (7 AV2 cameras x 6 threads = 42 on 12 cores
        ran no faster than 2 each)."""
        if lanes <= 1:
            return self._worker_threads()

        return max(2, min(self._worker_threads(), self._process_cores() // lanes))

    def _image_args(self, gpu: bool = True) -> tuple[tuple[str, int], _LaneKw]:
        """ImageLane / ImagePlanner arguments of this pipeline."""
        im, p = self._image, self.plan
        assert im is not None
        im = self._resolved(im)  # (a pipeline iterated without a to_*() call: its stored size, checked here)
        kw: _LaneKw = dict(
            size=im.size, seed=p.seed, start_step=self._start_step,
            dp_size=p.world_size, dp_rank=p.rank, shuffle=p.shuffle.value,
            scale=im.scale, ratio=im.ratio, flip=im.flip, dct_scaling=im.dct_scaling, threads=self._worker_threads(),
            lookahead=self._lookahead, device=self._device, max_batches_out=self._max_batches_out,
            io_limit=self._io_limit, endpoint=p.source.endpoint, region=p.source.region, kind=p.source.kind.value,
            resize=self._resize(im).value,
            start_position=self._start_position,
            clip_frames=im.clips.frames if im.clips else 0,
            clip_units=im.clips._units_wire() if im.clips else None,
            clip_jitter=im.clips.jitter if im.clips else (0.0, 0.0),
            clip_extra=im.clips.extra._wire() if im.clips and im.clips.extra else None,
            staging_mb=(self._tuning.image.staging_mb or 0) if self._tuning is not None else 0,
            clip_extra_rows=list(im.clips.units.extra_row) if im.clips and im.clips.units.extra_row else None,
            format=im.format.value, blob=im.column, **(_decompress_args(im, self._device is not None) if gpu else {}),
            pixels=self._pixels_wire(im),
            **({"jpeg_decode": im.jpeg.value, "jpeg_share": im.jpeg_share, "nvjpeg_lib": _nvjpeg_path()}
               if gpu and im.jpeg is not Jpeg.CPU else {}),
            **({"jpeg2000": im.jpeg2000.value, "nvjpeg2k_lib": _nvidia_lib("nvjpeg2k")}
               if gpu and im.jpeg2000 is not Jpeg2000.CPU else {}),
            **({"tiff": im.tiff.value, "nvtiff_lib": _nvidia_lib("nvtiff")} if gpu and im.tiff is not Tiff.CPU else {}))
        spec = self._spec_kw()
        if spec.get("weights") is not None and im.clips:
            raise ValueError("where= / weights over rows do not apply to clip units yet")
        kw.update(spec)
        return (p.source.uri, p.local_batch_size), kw

    def _resize(self, im: _Image) -> ResizeOn:
        """Where this pipeline's image lane resizes: `im.resize`, AUTO resolved for the pipeline's device."""
        if im.resize is not ResizeOn.AUTO:
            return im.resize
        return ResizeOn.CPU if self._device is None else ResizeOn.GPU

    def _check_cpu_image(self, im: _Image) -> None:
        """A CPU image lane: the GPU-only options raise (named), never fall back."""
        x = im.clips.extra if im.clips else None
        fbzc = im.format is ImageFormat.FBZC or (x is not None and x.codec is Codec.FBZC)
        mb = (self._tuning.image.gpu_pool_mb or 0) if self._tuning is not None and self.plan.window is not None else 0
        gpu_only = [(im.resize is ResizeOn.GPU, "resize_on=forebay.ResizeOn.GPU"), (im.jpeg is not Jpeg.CPU, f"jpeg={im.jpeg!r}"),
                    (fbzc and im.decompress is Decompress.GPU, "decompress=forebay.Decompress.GPU"),
                    (mb > 0, f"a GPU decoded pool (gpu_pool_mb={mb})")]
        for on, what in gpu_only:
            if on:
                raise RuntimeError(f"forebay: Pipeline.image({what}) needs a CUDA device, and this pipeline runs on the "
                                   "CPU (to_numpy(), to_torch('cpu'), or no to_*() call): drop the option or pick a GPU "
                                   "with to_torch('cuda')")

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
            b = np.asarray(self.attributes()[im.bucket_of], np.int64)
        else:
            attrs = self.attributes()
            names = _forebay.size_columns(im.column, list(attrs.keys()))
            if names is None:
                raise ValueError(f"image buckets: the dataset records no sizes of column {im.column!r} (width / "
                                 "height attributes); pass bucket_of=")
            ar = np.log(np.maximum(np.asarray(attrs[names[0]], float), 1) / np.maximum(np.asarray(attrs[names[1]], float), 1))
            target = np.log(np.asarray([w / h for h, w in im.buckets]))
            b = np.abs(ar[:, None] - target[None, :]).argmin(1)
        if (b < 0).any() or (b >= len(im.buckets)).any():
            raise ValueError("image buckets: bucket_of has indices outside buckets")
        self._state["_buckets"] = b
        return b

    def _spec_kw(self) -> _LaneKw:
        """Lane arguments for the plan's sampling spec (weights, window plan, rule)."""
        p = self.plan
        weights, rule, policy, groups = self._spec()
        kw: _LaneKw = {}
        if self._tuning is not None:
            kw["tuning"] = self._tuning.as_kw()
        if self._window_lens is not None and (p.window is not None or rule is not None):
            kw["window_lens"] = list(self._window_lens)
        if weights is not None:
            kw["weights"] = weights
        if p.last is not Last.WRAP:
            self._check_last(weights)
            kw["last"] = p.last.value
        if p.draws is not Draws.PER_USE:
            kw["draws"] = p.draws.value
        if p.order is not None:
            kw["order"] = self._order_source()
        if p.window is not None or rule is not None:
            # (a rule / bucket plan without a window of its own: StorageWindow()'s pool. Its arena holds four
            # pools resident - 1.1 GiB for kohya's buckets - but smaller pools carried more leftovers
            # than kohya (64 MiB: 78 vs 46, 128 MiB: 54); a stream bucket plan would need none.)
            w = p.window or StorageWindow()
            # A pool larger than the data holds nothing more (the arena keeps four resident: a
            # 1 GiB pool over MSD spleen's 150 MB held 4.5 GiB): at most the data plus a block.
            total = self._data_bytes()
            pool_mb = w.pool_mb if total is None else max(1, min(w.pool_mb, -(-total // (1 << 20)) + w.block_mb))
            kw.update(window_reuse=w.reuse, window_pool_mb=pool_mb, window_block_mb=w.block_mb, rule=rule or "none",
                      rule_policy=policy, groups=groups)
        return kw

    def _order_units(self) -> tuple[int, Attributes | UnitAttributes]:
        """(units the order indexes, their attributes) of a plan with `order=`."""
        from forebay.spec import UnitAttributes

        p = self.plan
        vd, au, im = self._video, self._audio, self._image
        if ((im is not None and (im.buckets or im.clips)) or (vd is not None and (vd.buckets or vd.sample_buckets))
                or (au is not None and (au.buckets or au.budget is not None))):
            raise ValueError("Plan(order=) does not apply to bucketed batches or image clips (they reorder units)")
        attrs = self.attributes()
        if isinstance(p.units, UnitTable):
            v = np.asarray(p.units.video, np.int64)
            ua = UnitAttributes(values={k: np.asarray(attrs[k])[v] for k in attrs.keys()}, kinds=dict(attrs.kinds),
                                names=dict(attrs.names), row=v, start=np.asarray(p.units.start, float),
                                end=np.asarray(p.units.end, float), stored={k: c[v] for k, c in attrs.stored.items()})
            return len(v), ua
        units = self.unit_attributes()
        if units is not None:
            return units.rows, units
        return attrs.rows, attrs

    def _order_source(self) -> _forebay.EpochOrders:
        """The lanes' view of `Plan.order` (one per pipeline): validated epoch orders, epoch 0 computed now.

        The wrapper never raises inside a lane: a failing or invalid epoch is recorded and raised on the
        consumer's thread at the next batch (`_epoch_post`), and the lane gets a valid stand-in meanwhile."""
        if "_order" in self._state:
            src: _forebay.EpochOrders = self._state["_order"]
            return src
        p = self.plan
        o = p.order
        assert o is not None
        n, attrs = self._order_units()
        kmap = {k: i for i, k in enumerate(row_keys(p.source))} if o.keys else None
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
                        raise KeyError(f"Order.from_keys: epoch {e}: {len(missing)} keys name no row "
                                       f"(first: {missing[0]!r}); forebay.row_keys(dataset) lists them")
                    v = [kmap[k] for k in v]
                a = np.asarray(v)
                if a.ndim != 1 or not len(a) or not (np.issubdtype(a.dtype, np.integer)):
                    raise ValueError(f"forebay.Order: epoch {e} must be a non-empty 1-D sequence of integers "
                                     f"(got {a.dtype} {a.shape})")
                if a.min() < 0 or a.max() >= n:
                    raise ValueError(f"forebay.Order: epoch {e} has unit {int(a.min() if a.min() < 0 else a.max())}; "
                                     f"the plan has {n} (0 .. {n - 1})")
                return a.astype("<u8").tobytes()
            except BaseException as ex:  # noqa: BLE001 (re-raised on the consumer's thread; a Ctrl-C too: an
                # exception reaching the lane would poison its locks)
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

        Bucketed batches (a bucket's items wait for the bucket to fill, across epochs), or `Last.DROP` with an
        epoch smaller than one batch."""
        p = self.plan
        vd, au, im = self._video, self._audio, self._image
        bucketed = ((im is not None and im.buckets) or (vd is not None and (vd.buckets or vd.sample_buckets))
                    or (au is not None and (au.buckets or au.budget is not None)))
        if bucketed:
            raise ValueError(f"Plan(last={p.last}) does not apply to bucketed batches (a bucket's items wait for "
                             "the bucket to fill, across epochs); for audio budgets use Budget(flush_epochs=True)")
        if p.last is Last.DROP and p.window is None:
            uses = float(np.sum(weights)) if weights is not None else None
            if uses is not None and uses < p.global_batch_size:
                raise ValueError(f"Plan(last=forebay.Last.DROP): an epoch of {uses:.0f} uses holds no whole batch of "
                                 f"{p.global_batch_size}")

    def _data_bytes(self) -> int | None:
        """The dataset's stored bytes (its manifest's blob lengths; None when not local / unknown).

        Cached per source."""
        import os

        uri = getattr(self.plan.source, "uri", None)
        if not uri or "://" in uri and not uri.startswith("file://"):
            return None
        k = uri
        if k not in _DATA_BYTES:
            man = os.path.join(uri.removeprefix("file://"), "_forebay")
            total = None
            if os.path.isdir(man):
                try:
                    from forebay.tools._manifest import blob_bytes

                    total = blob_bytes(man, None)  # (the lengths alone, not the manifest's whole table)
                except Exception:  # noqa: BLE001 (a manifest without blob lengths: no clamp)
                    total = None
            _DATA_BYTES[k] = total
        return _DATA_BYTES[k]

    def _planner(self) -> _Planner:
        """The lane planner of this pipeline (no IO beyond the manifest / indexes)."""
        if self._python is not None:
            from forebay.python_stage import row_source

            return row_source(self)
        if self._patches is not None:
            patch_args, patch_kw = self._patch_args()
            return _forebay.PatchPlanner(*patch_args, **patch_kw)
        if self._tensors:
            tensor_args, tensor_kw = self._tensor_args()
            return _forebay.TensorPlanner(*tensor_args, **tensor_kw)
        if self._tokens is not None:
            token_args, token_kw = self._token_args()
            token_kw.pop("device", None)
            return _forebay.TokenPlanner(*token_args, **token_kw)
        if self._video is not None:
            video_args, video_kw = self._video_args()
            return _forebay.VideoPlanner(*video_args, **video_kw)
        if self._audio is not None:
            audio_args, audio_kw = self._audio_args()
            return _forebay.AudioPlanner(*audio_args, **audio_kw)
        if self._image is None:
            raise ValueError("needs .image(...), .audio(...), .video(...), .tensor(...), .tokens(...) or .patches(...)")
        image_args, image_kw = self._image_args(gpu=False)
        image_kw.update(self._image_pool_kw())
        return _forebay.ImagePlanner(*image_args, **image_kw)

    def epoch_bounds(self, epoch: int = 0) -> tuple[int, int]:
        """Return the global steps of `epoch` as `(first, end)`, with `end` excluded.

        With `Plan(last=forebay.Last.WRAP)`, the default, an epoch whose samples are not a multiple of the global batch
        ends in a step that also carries the next epoch's first samples. That step belongs to the epoch of its first
        sample. With `DROP` or `PARTIAL`, every step holds samples from one epoch only.

        Args:
            epoch: The zero-based epoch number.

        Returns:
            `(first, end)`."""
        if "_planner" not in self._state:
            self._state["_planner"] = self._planner()
        pl = self._state["_planner"]
        return pl.epoch_first_step(epoch), pl.epoch_first_step(epoch + 1)

    def _epoch_uses(self, planner: _Planner) -> int:
        """Uses in epoch 0.

        The rows for a plain plan; steps x global batch once weights / window
        plans set the epoch's size (absolute repeats such as RepeatFactor make it larger)."""
        p = self.plan
        if p.window is None and p.weights is None and p.where is None and p.epoch_size is None and p.order is None:
            return int(planner.len)
        try:
            return int((planner.epoch_first_step(1) - planner.epoch_first_step(0)) * p.global_batch_size)
        except Exception:  # noqa: BLE001 (planners without epoch steps)
            return int(planner.len)

    def steps_per_epoch(self, epoch: int = 0) -> int:
        """Return the number of steps of `epoch` (window plans and weights can make epochs differ).

        Args:
            epoch: The epoch."""
        a, b = self.epoch_bounds(epoch)
        return b - a

    def epoch(self, epoch: int) -> _Gen:
        """Yield the batches for one epoch in plan order.

        Step numbers count from the beginning of the plan. If epoch 0 contains ten steps,
        the first step yielded by `epoch(1)` is 10. Each call starts its own iterator, and
        the pipeline reports its progress: `state_dict()` saved with the model after a batch
        resumes after that batch, and `stats()` and `explain()` report the most recent epoch.
        After `load_state_dict`, the epoch that holds the saved step continues from it, so an
        epoch loop restarted from a checkpoint repeats no samples.

        Args:
            epoch: Zero-based epoch number.

        Yields:
            A `(step, batch)` pair for each step in the epoch."""
        a, b = self.epoch_bounds(epoch)
        sub = replace(self)
        for k in ("_planner", "_order", "_order_errors"):
            if k in self._state:
                sub._state[k] = self._state[k]
        resume = self._resume_step  # (load_state_dict's step: the epoch that holds it continues from it)
        if resume is not None and a <= resume < b:
            start = resume
            object.__setattr__(self, "_resume_step", None)
            it = sub.steps()  # (the saved step and stream position, also at the epoch's first step)
        elif self._state.get("step") == a and self._state.get("position") is not None:
            # The epoch right after the one this pipeline last ran: its stream position, which skipped unreadable
            # items move past step x batch, as continuous iteration and a restored checkpoint have it.
            start = a
            object.__setattr__(sub, "_start_step", a)
            object.__setattr__(sub, "_start_position", int(self._state["position"]))
            it = sub.steps()
        else:
            start = a
            it = sub.steps(start_step=a)
        try:
            for _ in range(b - start):
                item = next(it)
                # The pipeline reports this iterator's progress, so its state_dict() resumes after this batch, and
                # names the data and plan the iterator opened (a dataset indexed again since must not resume it).
                self._state["step"] = sub._state.get("step", item[0] + 1)
                if "_data" in sub._state:
                    self._state["_data"] = sub._state["_data"]
                    fps = sub._state.get("_plan_fingerprints", {})
                    if id(self.plan) in fps:
                        self._state.setdefault("_plan_fingerprints", {})[id(self.plan)] = fps[id(self.plan)]
                if "position" in sub._state:
                    self._state["position"] = sub._state["position"]
                else:
                    self._state.pop("position", None)
                yield item
        finally:
            it.close()
            if "stats" in sub._state:  # (stats() and explain() report this epoch's run)
                self._state["stats"] = sub._state["stats"]

    def token_budget(self, tokens: int, epochs: int | None = None) -> TokenBudget:
        """Return what a token pipeline delivers over a budget of `tokens` training tokens, before training starts.

        The budget is in input tokens over all ranks, `seq_len` per sample, and it is a target to reach: its steps
        are the fewest, counted from step 0 across epoch boundaries, whose delivered samples hold at least `tokens`.
        Each step delivers `global_batch_size * seq_len` tokens, except that under `Last.PARTIAL` an epoch's last
        step delivers only the epoch's remaining samples. For each source of a `Mixture`, the result gives its samples and
        tokens in those steps, its share, and its passes over its own data: a small source weighted up repeats, and
        a large one may not finish one pass. With `.tokens(loss_mask=True)` it also gives each source's supervised
        targets, the ones its loss mask counts, since two sources of equal share can carry very different amounts of
        loss. Counting them reads the loss masks once (one byte per id); otherwise nothing is read beyond the
        manifest and the document index.

        Args:
            tokens: The training budget in tokens.
            epochs: The epochs the run iterates (`pipe.epoch(0)` to `pipe.epoch(epochs - 1)`), or `None` for
                `pipe.steps()`, without end. When those epochs end before the budget, the result holds all their
                steps and its `shortfall` the tokens they lack.

        Returns:
            A `forebay.token_budget.TokenBudget`; `print(budget.text())` shows it.

        Raises:
            ValueError: The pipeline has no `.tokens` lane, or `tokens` or `epochs` is not positive."""
        from forebay.token_budget import token_budget

        return token_budget(self, tokens, epochs)

    def _token_source_names(self) -> list[str]:
        """The name of each source of a token pipeline, by the lane's source code (`batch["source"]`)."""
        from forebay.spec import _groups

        p = self.plan
        if p.weights is None:
            return ["all"]
        mix = cast(Mixture, p.weights)
        g, _, names = _groups(self.attributes(), mix.attr)
        uniq = np.unique(np.asarray(g))
        return [str(names[int(u)]) if names else str(u) for u in uniq]

    def resources(self) -> Resources:
        """Return what this pipeline will hold while it trains, before it starts.

        Every allocation of every lane (read arenas, staging regions, output batches, decoded and window pools,
        the cache), where it lives (host, pinned host, GPU, disk), whether it is taken up front or grows to its
        size, and the setting that sizes it. The lanes report the sizes they allocate, from the configuration and
        the manifest: nothing is read beyond the manifest. The report compares the totals with what the machine
        has free, and says what to change when a place is short. For a remote dataset it models the cache: the
        share of each later epoch a cache serves, or the cache to add when there is none. Call it on the pipeline
        as it will run (with its output call, `to_torch("cuda")`), since the device changes the sizes.

        Returns:
            A `forebay.resources.Resources`; `print(rep.text())` shows it."""
        from forebay.resources import resources

        return resources(self)

    def plan_view(self, steps: int = 200, start: int | None = None, shuffle: ShuffleSpec | None = None,
                  resolve: bool = False, media_sample: int = 32, columns: Sequence[str] = ()) -> PlanView:
        """Show what this pipeline will read at each step, without reading data or using a GPU.

        The returned [`PlanView`][forebay.plan_view.PlanView] has a table with one row per sample and one with one
        row per step, which you can summarise with `summary()`, extrapolate with `estimate()` or query with SQL.
        What each sample row records depends on the lane:

        - **Image**: the row, its label, its bytes and the GET requests after the lane merges adjacent reads.
        - **Tensor**: the row, its label (from a `label` column, else -1), its bytes and the GET requests.
        - **Audio**: each clip with its duration and bucket, the padding in each batch, and the GET requests.
        - **Video**: each clip's video, unit, bucket and draw, with the video's duration and size.

        For video, `resolve=True` adds each clip's start, span, decoded frames, GET requests and bytes. These come
        from the videos' media indexes, which are small reads and the same ones the lane makes. The decoded frame
        count is exact for the `media_sample` clips whose media is also read, because the lane skips pictures that
        nothing references and that it does not show, and only the bytes reveal which those are. For the other
        clips, the count is scaled from that sample.

        Args:
            steps: The number of steps to plan.
            start: The first step. `None` starts at the resume point.
            shuffle: A shuffle to plan with instead of the plan's own, for comparing plans.
            resolve: For video, read the media indexes to add per-clip starts, spans, decoded frames, GET
                requests and bytes.
            media_sample: For video with `resolve`, the number of clips whose media is read to count decoded
                frames exactly.
            columns: Attributes to join into the samples table by row. Categories appear as codes; their names
                are in `view.names`.

        Returns:
            The plan view.

        Raises:
            ValueError: A name in `columns` is not an attribute."""
        view = self._plan_view(steps, start, shuffle, resolve, media_sample)
        if self.plan.last is Last.PARTIAL and "slot" in view.samples and len(view.samples["slot"]):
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
            units = self.unit_attributes()
            attrs: Attributes | UnitAttributes = units or self.attributes()
            rows = view.samples["unit"] if units is not None else view.samples["row"]
            names: dict[str, Sequence[int | str]] = {}
            for c in columns:
                if c not in attrs:
                    raise ValueError(f"columns: unknown attribute {c!r} (have {sorted(attrs.keys())})")
                if attrs.kinds[c] is _options.AttrKind.TAGS:
                    view.samples[c] = np.asarray([",".join(map(str, attrs[c][r].tolist())) for r in rows])
                else:
                    view.samples[c] = attrs[c][rows]
                if c in attrs.names:
                    names[c] = attrs.names[c]
            view.names = {**view.names, **names}
        view.intended = self._label_distribution  # (asked for by summary(): the labels the plan uses)
        return view

    def _plan_view(self, steps: int = 200, start: int | None = None, shuffle: ShuffleSpec | None = None,
                   resolve: bool = False, media_sample: int = 32) -> PlanView:
        """What this pipeline will read, step by step, without a GPU.

        A PlanView of per-sample and
        per-step columns, summary(), estimate() and SQL (see forebay.plan_view). `shuffle`
        overrides the plan's, to compare plans.
        - image: rows, labels, bytes, GET requests as the lane merges them (no IO).
        - tensor: rows, labels (a `label` column, else -1), bytes, GETs (no IO).
        - audio: clips, durations, buckets, padding per batch, GETs (no IO).
        - video: clips (video, unit, bucket, clip draw, video duration and size; no IO). With
          resolve=True also each clip's start, span, frames decoded, GETs and bytes, from the
          videos' media indexes (small reads; the lane reads the same ones). Frames decoded are
          exact for `media_sample` clips whose media is read (the lane skips non-reference
          pictures it does not show, which only the bytes tell) and scaled from them for the rest."""
        from forebay.plan_view import PlanView

        wire = None if shuffle is None else shuffle_of(shuffle, "plan_view(shuffle=)").value
        shuf = self.plan.shuffle if shuffle is None else shuffle_of(shuffle, "plan_view(shuffle=)")
        common = _ViewCommon(source=self.plan.source.uri, batch=self.plan.local_batch_size,
                             ceiling=self._state.get("ceiling"))
        if self._python is not None:
            from forebay.python_stage import plan_view_python

            return plan_view_python(self, steps, start)
        if self._patches is not None:
            patch_args, patch_kw = self._patch_args()
            patch_planner = _forebay.PatchPlanner(*patch_args, **patch_kw)
            patch_samples, steps_t = patch_planner.tables(steps, start=start or 0)
            columns: dict[str, Sequence[Any] | NDArray] = dict(patch_samples)
            for k in ("centre", "start"):
                a = np.asarray(columns.pop(k), np.int64).reshape(-1, 3)
                for i, ax in enumerate("dhw"):
                    columns[f"{k}_{ax}"] = a[:, i]
            return PlanView(columns, steps_t, kind=_options.Lane.PATCHES, shuffle=shuf,
                            epoch_samples=patch_planner.epoch_patches, **common)
        if self._more_images or (self._tensors and self._image is not None):  # (as _iterate: several lanes)
            return self._plan_view_lanes(steps, start, shuffle)
        if self._tensors:
            tensor_args, tensor_kw = self._tensor_args()
            tensor_planner = _forebay.TensorPlanner(*tensor_args, **tensor_kw)
            samples, steps_t = tensor_planner.tables(steps, start=start, shuffle=wire)
            return PlanView(samples, steps_t, kind=_options.Lane.TENSOR, shuffle=shuf,
                            epoch_samples=self._epoch_uses(tensor_planner), **common)
        if self._tokens is not None:
            if shuffle is not None:
                raise ValueError("plan_view(shuffle=) on a token pipeline: set the plan's shuffle instead")
            token_args, token_kw = self._token_args()
            token_kw.pop("device", None)
            token_planner = _forebay.TokenPlanner(*token_args, **token_kw)
            samples, steps_t = token_planner.tables(steps, start=start)
            return PlanView(samples, steps_t, kind=_options.Lane.TOKENS, shuffle=shuf,
                            epoch_samples=int(token_planner.len), **common)
        if self._video is not None:
            video_args, video_kw = self._video_args()
            video_planner = _forebay.VideoPlanner(*video_args, **video_kw)
            samples, steps_t = video_planner.tables(steps, start=start, resolve=resolve, shuffle=wire,
                                                    media_sample=media_sample)
            return PlanView(samples, steps_t, kind=_options.Lane.VIDEO, shuffle=shuf,
                            epoch_samples=self._epoch_uses(video_planner), resolved=resolve, **common)
        if self._audio is not None:
            audio_args, audio_kw = self._audio_args()
            audio_planner = _forebay.AudioPlanner(*audio_args, **audio_kw)
            samples, steps_t = audio_planner.tables(steps, start=start, shuffle=wire)
            return PlanView(samples, steps_t, kind=_options.Lane.AUDIO, shuffle=shuf,
                            epoch_samples=self._epoch_uses(audio_planner), **common)
        if self._image is None:
            raise ValueError("plan_view needs .image(...), .audio(...), .video(...), .tensor(...) or .tokens(...)")
        image_args, image_kw = self._image_args(gpu=False)
        image_kw.update(self._image_pool_kw())
        image_planner = _forebay.ImagePlanner(*image_args, **image_kw)
        samples, steps_t = image_planner.tables(steps, start=start, shuffle=wire)
        return PlanView(samples, steps_t, kind=_options.Lane.IMAGE, shuffle=shuf,
                        epoch_samples=self._epoch_uses(image_planner), **common)

    def ceiling(self, step: Callable[[Batch], object] | None = None, steps: int = 50, warmup: int = 5,
                batches: int = 1) -> Ceiling:
        """Measure the fastest a training step can run with this pipeline's batches, with reading and decoding removed.

        The method reads `batches` real batches once, then calls `step(batch)`, your training step, on them over and
        over, applying the map stages each time, so nothing is read or decoded during the measurement. With
        `step=None`, it measures the delivery rate of the cached batches alone. `explain()` and `plan_view()` then
        report how far the loader is from this ceiling; making the loader faster than the ceiling gains nothing. The
        pipeline's position is unchanged.

        Args:
            step: Your training step, called with each batch. `None` calls nothing.
            steps: The timed steps.
            warmup: The untimed steps run first.
            batches: The real batches read once and cycled.

        Returns:
            A `Ceiling` dict, with the keys `step_ms`, `samples_per_s`, `batch`, `with_step` and `maps`."""
        import time

        from forebay.plan_view import Ceiling

        lib = self._lib

        saved = dict(step=self._state.get("step"), position=self._state.get("position"))
        maps = self._maps
        object.__setattr__(self, "_maps", ())
        try:
            gen = iter(self)
            # Own copies: the lane's pooled buffers go when the reader stops.
            raw = [{k: lib.copy(v) if lib.is_array(v) else v for k, v in next(gen)[1].items()}
                   for _ in range(batches)]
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

        pool = self._stage_pool() if self._device is None else None  # (the CPU: this pipeline's stage pool)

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
        res = Ceiling(step_ms=1e3 * dt, samples_per_s=n / dt, batch=n, with_step=step is not None, maps=len(maps))
        self._state["ceiling"] = res
        return res

    def _iter_image(self, lanes: list[_Lane], joined: bool = False) -> _Gen:
        """The image lane's batches.

        `joined`: beside other lanes resolved here, each failed example is zeroed and reported (`_zeroed`, with the
        `_payload` keys) for `_whole_examples`."""
        lane, batch_of = self._image_lane(lanes, joined)
        while True:
            step, batch, end_position = batch_of(lane.next())
            self._propose(step + 1, end_position)
            yield step, batch

    def _image_lane(self, lanes: list[_Lane], joined: bool = False, feed: _forebay.JoinFeed | None = None
                    ) -> tuple[Any, Callable[[Any], tuple[int, Batch, int]]]:
        """The image lane (appended to `lanes`) and the function that turns its `next()` into a step's batch.

        The function returns the step, its batch and the stream position after it. `joined`: the batches carry
        `_zeroed` and `_payload` for `_whole_examples`. `feed`: the lane takes its groups from a native join's shared
        feed and reports its failures to that join (an unreadable item keeps its slot)."""
        lib = self._lib
        if self._image is None:
            raise ValueError("call .image(...) first")
        im = self._resolved(self._image)
        if self._device is None:
            self._check_cpu_image(im)
        args, kw = self._image_args()
        kw.update(self._image_pool_kw())
        if im.crop is Crop.SHORT_EDGE:
            assert im.crop_resize is not None  # (set from short_edge=)
            a = self.attributes()
            names = _forebay.size_columns(im.column, list(a.keys()))
            if names is None:
                raise ValueError(f"Pipeline.image: forebay.ResizeShortestEdge needs each image's size, and the dataset "
                                 f"records no sizes of column {im.column!r} (width, height)")
            se_w, se_h = np.asarray(a[names[0]]), np.asarray(a[names[1]])
            kw.update(crop_mode="short_edge", short_edge=(list(im.crop_resize[:-2]), im.crop_resize[-2], im.crop_resize[-1]),
                      item_sizes=[(int(x), int(y)) for x, y in zip(se_w, se_h)])
        elif im.crop is not Crop.RANDOM_RESIZED:
            kw.update(crop_mode=im.crop.value, crop_resize=None if im.crop_resize is None else list(im.crop_resize),
                      letterbox=im.letterbox)
        if im.interpolation is not Interpolation.BILINEAR:
            kw["interpolation"] = im.interpolation.value
        if im.buckets:
            kw.update(buckets=list(im.buckets), sample_buckets=self._image_buckets().tolist())
        lane_fields = _lane_fields(self)
        lane = _forebay.ImageLane(*args, **kw, fields=lane_fields, failed_step=self._failed_step.value,
                                  report_failures=joined or feed is not None, feed=feed)
        lanes.append(lane)
        x = im.clips.extra if im.clips is not None else None

        def batch_of(got: Any) -> tuple[int, Batch, int]:
            step, images, label_b, pos_b, (row_b, failures, skipped, end_position, crop_b, flip_b, extra, unit_b,
                                           epoch_b, valid, label_t), field_ts, size_b, (_, zeroed) = got
            img = lib.wrap(images)
            labels = np.frombuffer(label_b, np.int64)
            rows: NDArray = np.frombuffer(row_b, np.int64)
            positions: I64 = np.frombuffer(pos_b, np.int64)
            units = np.frombuffer(unit_b, np.int64)
            flips: Array | None = None
            drawn = np.frombuffer(crop_b, np.float32).reshape(-1, 4)
            # (the draw keys, one per position: a clip's frames share their clip's)
            epochs = np.frombuffer(epoch_b, np.int64)
            draws = _draws_of(self.plan.draws, self.plan.seed, units if im.clips else rows, epochs, positions)
            if im.clips:
                t = im.clips.frames
                img = lib.bytes_as(img, "uint8", (t, *img.shape[1:]))  # (any library's arrays, forebay's tensors)
                rows = rows.reshape(-1, t)
                crops = lib.host(drawn.copy()).reshape(-1, t, 4)  # (a copy: writable for the array library)
                units = units.reshape(-1, t)[:, 0]  # (one unit per clip)
                # (one position, epoch and draw key per clip, as its label: the lane reports them per frame)
                positions, epochs, draws = (np.ascontiguousarray(a.reshape(-1, t)[:, 0])
                                            for a in (positions, epochs, draws))
            else:
                crops, flips = self._item_crops(lane, img, rows, draws, lib, drawn, flip_b)
            xt: Array | None = None
            if extra is not None:
                assert x is not None  # (extra: the clips' extra column was asked for)
                xt = lib.bytes_as(lib.wrap(extra), x.dtype.value, x.shape)
            batch: Batch = {
                **({x.blob: xt} if x is not None and extra is not None else {}),
                ImageKey.CROP.value: crops,
                im.column: img,
                ImageKey.LABEL.value: lib.wrap(label_t) if label_t is not None else lib.device(labels, "int64"),
                Meta.POSITION.value: positions,
                Meta.ROW.value: rows,
                **({ImageKey.UNIT.value: units} if im.clips else {}),
                **({ImageKey.FLIP.value: flips} if flips is not None else {}),
                Meta.FAILURES.value: failures,
                Meta.SKIPPED.value: skipped,
                Meta.EPOCH.value: epochs,  # (one per position, as `position`)
                Meta.DRAW.value: draws,
                "_valid": valid,
                # (for the join of several lanes: this lane's failed examples, zeroed)
                **({"_zeroed": zeroed, "_payload": (im.column, *((x.blob,) if x is not None and extra is not None
                                                                   else ()))} if joined else {}),
            }
            if lane_fields:
                batch.update({n: lib.wrap(t) for n, t in field_ts})  # (clips: [B, T], one value per frame)
            if im.buckets:
                batch[ImageKey.BUCKET.value] = int(self._image_buckets()[int(rows[0])])
            if im.crop is Crop.SHORT_EDGE:  # (the lane's draws: each item's resized (h, w))
                batch[ImageKey.IMAGE_SIZE.value] = lib.host(np.frombuffer(size_b, np.int64).reshape(-1, 2))
            return step, batch, end_position

        return lane, batch_of



#: The identity of a join's example in each lane's own report: the keys every lane of the join must agree on.
_JOIN_IDENTITY = (Meta.ROW.value, Meta.POSITION.value, Meta.EPOCH.value, Meta.DRAW.value)
#: The same for cameras, whose example is a clip: its unit as well.
_CAMERA_IDENTITY = ("unit", *_JOIN_IDENTITY)


def _check_join(names: Sequence[str], outs: list[_Step], identity: tuple[str, ...], what: str) -> None:
    """Raise unless every lane of a join reports the same step and the same examples, slot by slot.

    It runs on the lanes' own reports, before `_whole_examples` resolves failures: a replacement copies a healthy
    slot into the failed one in every lane, which can make lanes that read different examples look aligned. Each
    lane's step, real items (`_valid`, where both report it), skipped reads, and the `identity` keys it reports (rows, positions, epochs,
    draw keys; a camera's unit) are compared with the first lane's. A lane that skipped an unreadable item moved its
    later slots on to the following positions while the others kept theirs, so any difference raises.

    Raises:
        RuntimeError: The lanes disagree; the message names the lane and, for a skipped read, the row."""
    step, first = outs[0]
    if not isinstance(first, dict):
        return
    skipped0 = _count(first.get(Meta.SKIPPED.value))
    for name, (s, b) in zip(names[1:], outs[1:]):
        if not isinstance(b, dict):
            continue
        bad = None
        if s != step:
            bad = f"it delivered step {s}"
        elif None not in (b.get("_valid"), first.get("_valid")) and b["_valid"] != first["_valid"]:
            bad = f"it holds {b.get('_valid')} real items and the {names[0]} lane {first.get('_valid')}"
        else:
            for k in identity:
                if k in b and k in first and not np.array_equal(b[k], first[k]):
                    bad = f"its {k}s differ"
                    break
        skipped = _count(b.get(Meta.SKIPPED.value))
        if bad is None and skipped == skipped0:
            continue
        msg = f"forebay: {what} disagree at step {step} ({name}): {bad or 'their skipped reads differ'}"
        if skipped != skipped0:
            # (the lane that skipped more, and the other: the first slot whose positions differ names the row)
            (skipper, sb), (other, ob) = sorted(((names[0], first), (name, b)),
                                                key=lambda nb: -_count(nb[1].get(Meta.SKIPPED.value)))
            rows_o = np.asarray(ob.get(Meta.ROW.value, ()))
            pos_o, pos_s = np.asarray(ob.get(Meta.POSITION.value, ())), np.asarray(sb.get(Meta.POSITION.value, ()))
            n = min(len(pos_o), len(pos_s))
            at = np.flatnonzero(pos_o[:n] != pos_s[:n])
            row = f" (row {int(rows_o.reshape(len(pos_o), -1)[at[0], 0])} in the {other} lane)" \
                if len(at) and rows_o.size else ""
            msg += (f"; the {skipper} lane skipped {max(skipped, skipped0) - min(skipped, skipped0)} unreadable "
                    f"item(s){row}, which moves its later examples on, and the {other} lane did not")
        raise RuntimeError(msg + "; several lanes need every item readable (a failed decode is replaced in every "
                           "lane, a failed read is not)")


def _whole_examples(outs: list[_Step], failed_step: FailedStep,
                    lib: Library) -> tuple[list[_Step], list[tuple[int, int]]]:
    """The lanes' batches of one step with every failed example resolved, whole, in every lane.

    Also returns the replacements, as (slot, source slot) pairs.

    Beside other lanes, a lane zeroes its failed examples and reports them (`_zeroed`: slots, and `_payload`: the
    keys of its payload). A slot any lane failed takes, in every lane, the example the engine's policy picks from
    the slots no lane failed (`_forebay.substitutes`), so slot i of every output is one example. A step with no
    such slot follows `failed_step`: it raises, or every lane's payload of the failed slots is zeroed and the slots
    keep their planned identity. Each failed example counts once in `failures`."""
    zeroed = [b.pop("_zeroed", None) if isinstance(b, dict) else None for _, b in outs]
    payload = [b.pop("_payload", ()) if isinstance(b, dict) else () for _, b in outs]
    failed = sorted({s for z in zeroed if z for s in z})
    if not failed:
        return outs, []
    step, first = outs[0]
    assert isinstance(first, dict)
    n = len(first["row"])
    valid = n if first.get("_valid") is None else int(first["_valid"])
    src, zero = _forebay.substitutes([i in set(failed) for i in range(n)], valid, step, failed_step.value)
    idx = None if src is None else np.asarray(src, np.int64)
    joined: list[_Step] = []
    for (s, b), z, keys in zip(outs, zeroed, payload):
        assert isinstance(b, dict)
        nb: Batch = {}
        for k, v in b.items():
            shape = getattr(v, "shape", None)
            per_slot = shape is not None and len(shape) and shape[0] == n
            if idx is not None and per_slot:
                v = v[idx]
            elif zero and per_slot and k in keys:
                if isinstance(v, np.ndarray):  # (host metadata, as ragged lengths, whatever the library)
                    v = v.copy()
                    v[zero] = 0
                else:
                    v = lib.zero_slots(v, zero)
            nb[k] = v
        if z is not None:  # (a lane that reports its failures counted them: the join counts them once)
            nb[Meta.FAILURES.value] = 0
        joined.append((s, nb))
    b0 = joined[0][1]
    assert isinstance(b0, dict)
    b0[Meta.FAILURES.value] = _count(b0.get(Meta.FAILURES.value)) + sum(1 for i in failed if i < valid)
    if src is None:
        return joined, []
    return joined, [(i, int(j)) for i, j in enumerate(src) if i != j and i < valid]


class Epochs:
    """A pipeline as an iterable of epochs: each pass yields one epoch's batches, as a trainer's data loader.

    It is generic: no trainer is imported, and the interface is the one trainers take from a torch `DataLoader`.

    - `iter(epochs)` yields the batch dicts of the current epoch, then moves to the next (with `advance=False`, as
      for an evaluation set, every pass is the same epoch).
    - `len(epochs)` is the current epoch's steps. After `load_state_dict` it is the whole epoch's
      (`forebay.EpochLength.WHOLE`, as a torch `DataLoader`'s length, for trainers that count the steps they already
      ran, such as PyTorch Lightning) or the steps left from the saved one (`LEFT`, for trainers that run `len()`
      more steps, such as the Transformers `Trainer`).
    - `set_epoch(e)` chooses the epoch, as trainers call it on a `DistributedSampler`.
    - `state_dict()` / `load_state_dict()` hold the epoch and the pipeline's position, so a checkpoint resumes at
      the saved step with the same samples and augmentations. A checkpoint saved after an epoch's last batch
      resumes at the next epoch.

    The epoch's policy is the pipeline's: `Plan(last=forebay.Last.PARTIAL)` delivers an evaluation epoch's last
    short batch, and `to_torch(max_failures=0)` raises on a failed read. `repr()` shows both.

    Args:
        pipe: The pipeline, with its output call.
        epoch: The first epoch.
        advance: Whether a full pass moves to the next epoch.
        length: What `len()` counts after `load_state_dict`: the whole epoch, or the steps left.
    """

    def __init__(self, pipe: Pipeline, epoch: int = 0, advance: bool = True,
                 length: EpochLength = EpochLength.WHOLE) -> None:
        check_option(length, (EpochLength,), "Epochs(length=)")
        self.pipe, self.epoch, self.advance, self.length = pipe, epoch, advance, length
        self._resume: int | None = None

    def set_epoch(self, epoch: int) -> None:
        """Choose the epoch the next pass yields.

        Args:
            epoch: The epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        first, end = self.pipe.epoch_bounds(self.epoch)
        if self.length is EpochLength.WHOLE:
            return end - first
        at = self._resume if self._resume is not None and first <= self._resume < end else first
        return end - at

    def __iter__(self) -> Iterator[Batch]:
        for _, batch in self.pipe.epoch(self.epoch):
            yield batch
        self._resume = None
        if self.advance:
            self.epoch += 1

    def state_dict(self) -> dict[str, Any]:
        """Return the epoch and the pipeline's position, for a checkpoint."""
        return {"epoch": self.epoch, "pipe": self.pipe.state_dict()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Continue from a checkpoint's `state_dict()`: its epoch, at its step.

        Args:
            state: What `state_dict()` returned."""
        self.pipe.load_state_dict(state["pipe"])
        self.epoch, self._resume = int(state["epoch"]), int(state["pipe"]["step"])
        # (saved after an epoch's last batch: the next epoch starts at the saved step)
        while self.advance and self._resume >= self.pipe.epoch_bounds(self.epoch)[1]:
            self.epoch += 1

    def __repr__(self) -> str:
        p = self.pipe
        return (f"forebay.Epochs(epoch={self.epoch}, steps={len(self)}, last={p.plan.last!r}, "
                f"max_failures={p._max_failures}, advance={self.advance})")


# (the public constructor, for inspect.signature and help(): the dataclass's other fields are builder state)
setattr(Pipeline, "__signature__", _inspect.Signature(
    [_inspect.Parameter("plan", _inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation="Plan")]))

_TRACING = [False]
#: Stored bytes per source uri (None: not local / unknown).
_DATA_BYTES: dict[str, int | None] = {}


def row_keys(x: Pipeline | Dataset | Pack) -> list[str]:
    """Return each row's key: its `source` (the path or URL it was indexed from), else its `id`.

    The keys annotations join on, and what [`Order.from_keys`][forebay.Order.from_keys] maps to rows.

    Args:
        x: A Pipeline, Dataset or Pack.

    Returns:
        One key per row, in row order.

    Raises:
        ValueError: The manifest has neither a `source` nor an `id` column."""
    from forebay.tools.union import _read_manifest

    src = x.plan.source if isinstance(x, Pipeline) else x
    rows, _, _ = _read_manifest(src.uri, getattr(src, "endpoint", None))
    for c in ("source", "id"):
        if c in rows:
            return [str(k) for k in rows[c]]
    raise ValueError(f"{src.uri}: the manifest has no source or id column (have {list(rows)})")


def source_rows(x: Pipeline | Dataset | Pack) -> I64:
    """Map each row to its row in the original dataset.

    For side tables (boxes, landmarks, units) keyed by the original row: the identity for a dataset as
    ingested, the primed dataset's permutation for a primed dataset (`forebay.prime` records `source_row`). In a map stage:
    `table[source_rows(pipe)[batch["row"]]]`.

    Args:
        x: A Pipeline, Dataset or Pack.

    Returns:
        `int64 [rows]`."""
    import numpy as np

    from forebay.annotations import attributes

    src = x.plan.source if isinstance(x, Pipeline) else x
    a = attributes(src)
    if "source_row" in a:
        return np.asarray(a["source_row"]).astype(np.int64)
    return np.arange(a.rows, dtype=np.int64)



def debug(log: bool | None = None, verify: bool | None = None, no_skip: bool | None = None) -> None:
    """Set process-wide debug switches.

    Args:
        log: `True`: print why each item was skipped or failed.
        verify: `True`: check every video clip's frames against a separate decode (slow; tests).
        no_skip: `True`: feed every packet (no non-reference picture skipping)."""
    _forebay.set_debug(log, verify, no_skip)


@contextlib.contextmanager
def trace(path: str | os.PathLike[str], max_events: int = 2_000_000) -> Generator[None]:
    """Record what the pipelines do inside the `with` block, as a Chrome trace.

    The trace is written to `path` as Chrome trace JSON, which ui.perfetto.dev opens. It shows each item's decode
    and extra spans on the decode threads, the lanes' waits and uploads, and, on the thread that iterates the
    pipeline, `python.wait`, time blocked on the loader, against `python.step`, your training step between batches.
    Under Nsight Systems, the same spans appear as NVTX ranges in the domain "forebay", without this call.

    ```python
    with forebay.trace("run.json"):
        for step, batch in pipe: ...
    ```

    Args:
        path: The output file.
        max_events: The most spans to record. Spans beyond it are dropped, with a warning."""
    _forebay.trace_start(max_events)
    _TRACING[0] = True
    try:
        yield
    finally:
        _TRACING[0] = False
        _, dropped = _forebay.trace_dump(str(path))
        if dropped:
            import warnings

            warnings.warn(f"forebay.trace: {dropped} spans over max_events={max_events} were dropped",
                          stacklevel=3)


_NVTX: list[bool] = []


@contextlib.contextmanager
def _nvtx_active(name: str) -> Generator[None]:
    _forebay.nvtx_push(name)
    try:
        yield
    finally:
        _forebay.nvtx_pop()


def _nvtx_range(name: str) -> contextlib.AbstractContextManager[object]:
    """An NVTX range (domain "forebay", beside the engine's) under Nsight Systems, else a no-op context.

    No array library needed."""
    if not _NVTX:
        _NVTX.append(bool(getattr(_forebay, "nvtx_enabled", lambda: False)()))
    return _nvtx_active(name) if _NVTX[0] else contextlib.nullcontext()

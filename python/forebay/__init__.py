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
#: A geometric op (.transform), and the ops .transform takes in total (in this order: geometric,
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
    """Return this process's data-parallel size and rank, from a torch `DeviceMesh`.

    ```python
    mesh = init_device_mesh("cuda", (2, 4), mesh_dim_names=("dp", "tp"))
    size, rank = forebay.data_parallel(mesh, ["dp"])
    plan = forebay.Plan(ds, global_batch_size=256, world_size=size, rank=rank)
    ```

    Processes that differ only along the other dimensions, such as tensor parallelism, get the same data.

    Args:
        mesh: The device mesh.
        data: The names of the dimensions that split the data.

    Returns:
        `(world_size, rank)`."""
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
    """Point to a dataset: a local directory, or a prefix in an object store.

    ```python
    ds = forebay.Dataset("data/train")
    ds = forebay.Dataset("s3://bucket/train", region="eu-central-1")
    ```

    A dataset is a directory with a manifest, which records where each sample is stored and its attributes. Make
    one from existing files with [`forebay.index`](../guides/ingest.md), or write new data with
    `forebay.writer`.

    Args:
        uri: A local directory, or `s3://bucket/prefix`.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        region: The S3 region.
        kind: `SourceKind.MANIFEST` opens a dataset with a manifest. `SourceKind.FOLDER` opens a plain directory
            of videos, labelled by their subdirectory. Each video is indexed on first use, which downloads the
            whole file if it is on S3, and the index is kept in `~/.cache/forebay/index`.

    Raises:
        TypeError: `kind` is not a `SourceKind`.
        ValueError: `uri` is not a local path, `s3://` or `http(s)://`, or `kind` is not supported here.
        FileNotFoundError: The local directory does not exist."""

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
    """Point to an image pack: many images in one file, with an index.

    Write one with [`forebay.writer.build_pack`][forebay.writer.build_pack], and use it in place of a
    [`Dataset`][forebay.Dataset].

    Args:
        uri: A local directory, or `s3://bucket/prefix`, that holds `images.pack` and `images.idx`.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        region: The S3 region.
        kind: Always `SourceKind.PACK`.

    Raises:
        ValueError: `uri` is not a local path, `s3://` or `http(s)://`.
        FileNotFoundError: The local path does not exist."""

    uri: str
    endpoint: str | None = None
    region: str = "us-east-1"
    kind: SourceKind = SourceKind.PACK

    def __post_init__(self) -> None:
        object.__setattr__(self, "uri", location(self.uri))
        _check_local(self.uri, "Pack")


@dataclass(frozen=True)
class Segments:
    """Divide every video into segments of equal length, and sample the segments.

    Long videos then contribute more clips per epoch than short ones.

    ```python
    plan = forebay.Plan(ds, global_batch_size=8, units=forebay.Segments(len=2.0))
    ```

    Args:
        len: The length of a segment, in seconds.
        stride: The time between the starts of two segments, in seconds. `None` places them back to back.
        min_tail: The shortest remainder, in seconds, that gets a segment of its own. That segment ends at the
            video's end and overlaps the one before it. `None` means half of `len`."""

    len: float
    stride: float | None = None
    min_tail: float | None = None

    def _args(self) -> tuple[float, float, float]:
        return (self.len, self.stride or self.len, self.len / 2 if self.min_tail is None else self.min_tail)


@dataclass(frozen=True)
class UnitTable:
    """List the parts of videos to sample, such as scenes, events or face tracks.

    Each unit is a video's row with a start and an end in seconds. The plan samples units instead of whole videos.

    ```python
    # Two scenes of video 0 and one of video 1.
    units = forebay.UnitTable(
        video=[0, 0, 1], start=[0.0, 3.0, 1.0], end=[2.5, 6.0, 4.0]
    )
    plan = forebay.Plan(ds, global_batch_size=8, units=units)
    ```

    Args:
        video: The dataset row of each unit's video.
        start: The start of each unit, in seconds.
        end: The end of each unit, in seconds.
        box: A crop box `(x0, y0, x1, y1)` for each unit, in source pixels. Use them with
            `.video(crop=forebay.VideoCrop.UNITS)`.
        clamp: A span `(lo, hi)` for each unit, in seconds, that `.video(offsets=)` may read. Frames outside it
            repeat the nearest frame inside, and are marked with -1 in `batch["frame"]`. Use it when one video
            file holds several episodes."""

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
    """Give the exact order of each epoch's samples yourself.

    Pass it as `Plan(order=)`, in place of a shuffle and weights. The order is a sequence of dataset rows, or a
    function that returns one for each epoch:

    ```python
    # A curriculum: start with the easiest 30% of rows, and add 10% each epoch.
    def curriculum(epoch, rng, attrs):
        difficulty = attrs["difficulty"]
        limit = np.quantile(difficulty, min(1.0, 0.3 + 0.1 * epoch))
        return rng.permutation(np.flatnonzero(difficulty <= limit))

    plan = forebay.Plan(ds, global_batch_size=256, order=forebay.Order(curriculum))
    ```

    Rows may repeat or be left out. With `Plan(units=)`, the entries are unit numbers instead of rows.

    The function must depend only on its arguments, because every rank calls it, and a resumed run calls it again.
    `rng` is a NumPy generator seeded from the plan's seed and the epoch. `attrs` holds the attributes of the
    dataset's rows, or of the units.

    Args:
        source: The sequence for every epoch, or a function `source(epoch, rng, attrs)` that returns one.
        keys: Whether the entries are row keys, such as file paths, instead of row numbers. See
            [`row_keys`][forebay.row_keys]."""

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
    """Choose which samples each training step gets, and in what order.

    A plan is a pure function of its arguments: the same dataset, seed and settings give the same samples
    at every step, on any machine. Every data-parallel rank builds the same plan with its own `rank` and
    reads its slice of each global batch.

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
    [Shuffling and IO cost](../concepts/shuffle.md) for `shuffle` and `window`, and
    [Sampling and balance](../concepts/sampling.md) for weights, rules and filters.

    Args:
        source: The dataset or image pack to sample.
        global_batch_size: The batch size over all ranks. Each rank gets `global_batch_size // world_size`
            samples per step, so it must be divisible by `world_size`.
        seed: The seed for the sample order and for every random crop, flip and augmentation.
        shuffle: How each epoch is ordered. `Shuffle.GLOBAL` draws a new permutation every epoch, and
            `Shuffle.NONE` keeps the storage order. [`Runs`][forebay.Runs] and [`Blocks`][forebay.Blocks]
            keep neighbouring rows together, which makes reads fewer and larger.
        world_size: The number of data-parallel ranks. [`data_parallel`][forebay.data_parallel] reads it from
            a torch `DeviceMesh`.
        rank: This process's data-parallel rank, from 0 to `world_size - 1`.
        units: What one sample of a video dataset is. By default it is a whole video, from which a clip is
            drawn. Use `Segments` or `UnitTable` to divide videos, or `Intervals` and `TimeWindows` to sample
            annotated spans. A unit inherits its video's attributes.
        weights: How often each row is used per epoch: one number per row, or a term such as
            [`Balance`][forebay.Balance] or [`Mixture`][forebay.Mixture]. Multiply terms to combine them.
            Fractions are allowed. Each unit of a video has its
            video's weight.
        window: Read blocks of neighbouring rows into a pool and compose batches from the pool. See
            [`StorageWindow`][forebay.StorageWindow].
        rule: A constraint on each batch of a window plan, such as [`Distinct`][forebay.Distinct] subjects or
            a [`Homogeneous`][forebay.Homogeneous] shape.
        where: A filter over the dataset's columns and annotations, such as
            `"split == 'train' and quality > 0.3"`.
        rows: The rows to sample from, as row numbers or an Arrow table with a `_row` column. The plan still
            decides their order, and a repeated number selects its row once. Combines with `where`.
        epoch_size: The number of samples in an epoch. Weights are scaled to add up to it. By default, the
            selected rows and their weights decide.
        last: What to do when an epoch does not fill its last batch. `Last.WRAP` borrows from the next epoch,
            `DROP` skips the batch, and `PARTIAL` delivers a smaller one.
        order: Each epoch's exact sequence, as an [`Order`][forebay.Order]. It replaces `shuffle`, `weights`,
            `where`, `rows`, `epoch_size`, `window`, `rule` and `Segments`.
        draws: Which uses of a row are augmented alike. `Draws.PER_USE` augments every use differently.
            `PER_EPOCH` repeats the same crop and augmentation for a row's uses within an epoch, and
            `PER_ROW` repeats them in every epoch.

    Raises:
        TypeError: An option has the wrong type, or a torch `DataLoader` keyword such as `batch_size` was
            passed. The message names the forebay equivalent.
        ValueError: A size is not positive, the rank is out of range, or `order` is combined with another
            sampling option."""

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
    """Read large blocks of neighbouring rows into memory, and compose batches from them.

    Use a window plan when many small reads limit training, as on an object store or a hard disk. Each window
    holds about `pool_mb` of data, read in blocks of about `block_mb`. Batches mix the rows of one window, so
    a larger pool mixes better and uses more host memory.

    ```python
    plan = forebay.Plan(
        ds,
        global_batch_size=256,
        seed=0,
        window=forebay.StorageWindow(reuse=1, pool_mb=256, block_mb=8),
    )
    ```

    With weights above 1, `reuse` lets one read serve several uses of a row, each with its own augmentation.
    The lane keeps about four windows in host memory; [`memory_mb`][forebay.StorageWindow.memory_mb] gives
    the exact size. [`Pipeline.tradeoffs`][forebay.Pipeline.tradeoffs] compares window sizes before you train.

    Args:
        reuse: The most times one read can serve a row.
        pool_mb: The size of one window, in MB of stored (compressed) data.
        block_mb: The size of each block of neighbouring rows, in MB."""

    reuse: int = 4
    pool_mb: int = 256
    block_mb: int = 16
    #: The columns whose stored bytes size the windows, set by `_sized_by` (private until the API switch). `None`
    #: sizes them by the columns the pipeline reads; `()` infers them from the dataset (its only blob column).
    _columns: tuple[str, ...] | None = field(default=None, repr=False)

    def _sized_by(self, *columns: str) -> StorageWindow:
        """This window plan, its windows sized by the stored bytes of `columns` whatever the pipeline reads.

        With no column, the dataset's only blob column sizes them, and a dataset of several raises: the plan's
        grouping then never depends on which sources a pipeline binds."""
        return replace(self, _columns=tuple(columns))

    def _columns_of(self, dataset: Dataset | Pack) -> tuple[str, ...] | None:
        """The columns that size the windows over `dataset`, or `None`: the columns the pipeline reads.

        Raises:
            ValueError: The plan names no column and the dataset has several, or names a column the dataset does
                not store."""
        if self._columns is None:
            return None
        if not isinstance(dataset, Dataset):
            raise ValueError("StorageWindow: windows sized by columns need a forebay.Dataset (a manifest)")
        from forebay.tools.union import _read_manifest

        _, _, meta = _read_manifest(dataset.uri, getattr(dataset, "endpoint", None))
        blobs = [c for c in meta["blob_columns"] if not c.endswith("_index")]
        if not self._columns:
            if len(blobs) != 1:
                raise ValueError(f"StorageWindow: the dataset stores the columns {blobs}, so the plan must name the "
                                 "ones that size its windows")
            return tuple(blobs)
        missing = [c for c in self._columns if c not in meta["blob_columns"]]
        if missing:
            raise ValueError(f"StorageWindow: no stored column {missing} to size windows by (stored: {blobs})")
        return self._columns

    @property
    def memory_mb(self) -> int:
        """The host memory that the window reader holds, in MB of stored (compressed) data.

        This is `4 * (pool_mb + block_mb) + 2 * block_mb`, and at least 256."""
        return max(256, 4 * (self.pool_mb + self.block_mb) + 2 * self.block_mb)


@dataclass(frozen=True)
class Pixels:
    """Choose the channels and data type of decoded images, for `Pipeline.image(pixels=)`.

    Images arrive as 8-bit RGB by default. Use `Pixels` to keep the values of 16-bit, floating-point or
    multi-band images stored as TIFF, PNG or JPEG 2000.

    ```python
    # 16-bit satellite tiles, with as many bands as the files store.
    pixels = forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)
    pipe = forebay.Pipeline(plan).image(pixels=pixels)
    ```

    Converting between types follows these rules:

    | stored | `UINT8` | `UINT16` | `FLOAT32` |
    |---|---|---|---|
    | 8-bit | unchanged | multiplied by 257 | 0 to 255 |
    | 16-bit | the high byte | unchanged | 0 to 65535 |
    | float | rounded and clamped | rounded and clamped | unchanged |

    Args:
        channels: The number of channels. `None` uses the number stored in the first image, and an image with
            a different number then fails to decode. Grey images are repeated to fill three channels, and an
            alpha channel is added or dropped as needed. An image is never converted to grey, and extra bands
            are never dropped: such images fail to decode.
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
    """Fill each audio batch up to a number of seconds, instead of a fixed number of clips.

    Clips are grouped by duration, and each batch takes as many clips from one group as fit the budget. Short
    clips therefore make large batches, and long clips make small ones, as with Lhotse's
    `DynamicBucketingSampler`.

    ```python
    pipe = forebay.Pipeline(plan).audio(
        buckets=[2, 4, 6], budget=forebay.Budget(seconds=12)
    )
    ```

    The batch size differs between steps and between ranks, and never exceeds `Plan.local_batch_size`. Because
    that limit depends on the number of ranks, a checkpoint resumes only on the world size it was saved on.

    Args:
        seconds: The budget of one batch, in seconds of audio.
        quadratic: Charge long clips more: with `quadratic=q`, a clip of `d` seconds counts as `d + d**2 / q`.
            This suits models whose cost grows with the square of the length, such as attention.
        bucket_seconds: A separate budget for each duration bucket, used instead of `seconds`.
        flush_epochs: Deliver the clips left over at the end of an epoch as smaller batches, instead of
            carrying them into the next epoch. A rank with no clips left gets an empty batch, so all ranks
            take the same number of steps.
        padded: Count the padding. `True` charges a batch its number of clips times its longest clip, as
            Lhotse's `TimeConstraint` does. `False` charges the sum of the clips' durations."""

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
    """Build batches from a plan: read and decode columns, transform them, and deliver them to a library.

    ```python
    pipe = (
        forebay.Pipeline(plan)
        .image()  # read and decode
        .transform(forebay.RandomResizedCrop(224), forebay.HFlip())  # transform
        .to_torch("cuda:0")  # deliver
    )
    for step, batch in pipe.epoch(0):
        images, labels = batch["image"], batch["label"]
    ```

    Each method returns a new pipeline and leaves the original unchanged. Nothing is read until you iterate.
    `for step, batch in pipe` continues across epochs without end; [`epoch`][forebay.Pipeline.epoch] yields
    one epoch.

    Args:
        plan: The samples of each step, and this rank's share of them."""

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
    #: Multi-lane pipelines on window plans: every lane cuts window blocks by the rows' total stored bytes over
    #: these columns (all the lanes' columns, unless the plan names its own), so all plan the same windows.
    _window_columns: tuple[str, ...] | None = None
    #: The window plan the lanes and planners of a pipeline share (`_shared_window_plan`): set on the one-lane
    #: pipelines of a pipeline of several, and on the copies that iterate from a step.
    _window_plan: _forebay.WindowPlan | None = None
    #: The token plan the planners and lane of a token pipeline share (`_shared_token_plan`): set on the copies that
    #: iterate from a step.
    _token_plan: _forebay.TokenPlan | None = None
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
        """Read and decode a column of images.

        Adds `batch[column]`, a uint8 RGB array of shape `(B, 3, H, W)`.

        ```python
        pipe = (
            forebay.Pipeline(plan)
            .image()
            .transform(
                forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()
            )
        )
        ```

        Images keep their stored size unless a [`transform`][forebay.Pipeline.transform] chain starts with a
        sizing transform such as `forebay.Resize` or `forebay.RandomResizedCrop`, which runs inside the decoder.
        Without one, all images must be stored at the same size.

        Call `image` again with another `column` to read pairs, such as an image and its mask. The
        [Images guide](../guides/images.md) covers decoders, aspect-ratio buckets, pairs and 16-bit images.

        Args:
            column: The image column to read, which is also its key in the batch.
            format: `ImageFormat.AUTO` detects the format of each image. Use `FBZC` for images that forebay
                stored in its own lossless format.
            decompress: Where FBZC images are decompressed. `AUTO` uses the GPU when nvCOMP is installed.
            jpeg: The JPEG decoder. `Jpeg.CPU` uses the decode threads, `GPU` uses nvJPEG, and `HARDWARE` sends
                a share of each batch to the GPU's JPEG engine. JPEGs that nvJPEG cannot decode go to the CPU.
            jpeg_share: With `Jpeg.HARDWARE`, the fraction of images sent to the JPEG engine. Decoders round
                differently, so changing it can change pixels slightly.
            resize_on: Where images are resized. `ResizeOn.AUTO` uses the output device. `CPU` resizes before
                the upload, and `GPU` needs a CUDA output.
            dct_scaling: Let the CPU JPEG decoder shrink large images while decoding, which is faster.
            clips: Read consecutive rows as clips of shape `(B, T, 3, H, W)`. See [`Clips`][forebay.Clips].
            buckets: A list of `(height, width)` shapes. Each batch uses one of them, so images of different
                aspect ratios need less cropping. Start the transform chain with `forebay.Resize(None, fit=...)`
                to choose how images fit; without it they are stretched.
            bucket_of: The bucket index of each row, or the name of a column that holds it. By default, forebay
                picks the bucket with the nearest aspect ratio.
            pixels: Keep other channels or data types than 8-bit RGB. See [`Pixels`][forebay.Pixels] for what is
                supported.
            jpeg2000: The JPEG 2000 decoder. `Jpeg2000.GPU` uses nvJPEG2000 and needs a CUDA output.
            tiff: The TIFF decoder. `Tiff.GPU` uses nvTIFF and needs a CUDA output.

        Returns:
            A pipeline that also delivers the images.

        Raises:
            TypeError: An option has the wrong type.
            ValueError: `jpeg_share` is outside `[0, 1]`, a GPU decoder is combined with `ResizeOn.CPU`, or
                `pixels` is combined with nvJPEG, FBZC or clips."""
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
        """Read and decode clips from a column of videos.

        Adds `batch["video"]`, a uint8 RGB array of shape `(B, T, 3, H, W)`.

        ```python
        # 16 frames at 8 fps from a random point in each video, resized to 224 x 224.
        pipe = (
            forebay.Pipeline(plan)
            .video(frames=16, fps=8)
            .transform(forebay.Resize((224, 224)))
        )
        ```

        By default, a clip is `frames` consecutive source frames from a random start. Choose other frames with one
        of `stride`, `fps`, `offsets`, `spread` or `whole`. Frames keep their stored size unless a
        [`transform`][forebay.Pipeline.transform] chain starts with `forebay.Resize`. Without it, all videos must
        be stored at the same size.

        Call `video` again with another `column` to read a second camera. Both cameras use the same clips. The
        [Video guide](../guides/video.md) shows each way to sample frames.

        Args:
            frames: The number of frames per clip.
            stride: Take every `stride`-th source frame.
            fps: Take frames at this rate, whatever the video's own rate. Cannot be combined with `stride`.
            align: Where clips start. `Align.RANDOM` allows any frame. `KEYFRAME` starts on keyframes, which
                decodes faster but gives fewer distinct clips.
            short: What to do with a video shorter than the clip. `Short.PAD` repeats the last frame, and `SKIP`
                takes the next sample instead.
            buckets: A list of `(H, W)` or `(T, H, W)` shapes. Each batch uses one of them. Start the transform
                chain with `forebay.Resize(None, fit=...)` to choose how frames fit; without it they are
                stretched.
            bucket_of: The bucket index of each video. By default, forebay picks the nearest aspect ratio.
            manifest: Read this manifest (a `_forebay` directory or one version's file) instead of the dataset's
                current version.
            decode: The decoder. `VideoDecode.AUTO` uses the GPU's decoder and CPU threads together on a CUDA
                output, and CPU threads otherwise. `NVDEC`, `CPU` and `HYBRID` choose explicitly.
            crop: A box `(x0, y0, x1, y1)` per video, in source pixels, to crop before resizing. Use
                `VideoCrop.UNITS` to take the boxes from the plan's unit table. `batch["crop"]` reports the
                boxes used, as `(x, y, width, height)`.
            crop_jitter: `(size, shift)`: how much to vary the crop boxes at random, as fractions of the box.
            offsets: Take one frame at each of these times, in seconds from a random anchor. Give one per output
                frame. A time outside the video repeats the nearest frame.
            spread: Spread the frames evenly over this many seconds.
            whole: Read from the start of the video or unit, up to `frames` frames.
            column: The video column to read. The default column, `media`, is delivered as `batch["video"]`.

        Returns:
            A pipeline that also delivers the clips. `batch["frame"]` holds each frame's source frame number, or
            -1 where a frame was repeated as padding.

        Raises:
            ValueError: Both `stride` and `fps` are given, or `buckets` is used with several cameras."""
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
        """Read audio, resampled and padded into a batch of waveforms.

        Adds `batch["audio"]`, a float32 array. Its shape depends on where the audio comes from:

        | source | shape | which part |
        |---|---|---|
        | a column of audio files | `(B, S)`, or `(B, 2, S)` in stereo | the clip, or a random window of it |
        | the sound of `.video()` clips | `(B, C, S)`, also in mono | the span of each video clip |

        ```python
        pipe = forebay.Pipeline(plan).audio(rate=16000, max_seconds=20.0)
        for step, batch in pipe.epoch(0):
            waveform, length = batch["audio"], batch["length"]      # (B, S), (B,)
        ```

        For a column of audio files, each batch is padded to its longest clip, and `batch["length"]` gives the
        number of valid samples in each. See the [Audio guide](../guides/audio.md).

        Args:
            rate: The output sample rate, in Hz.
            mono: Mix down to one channel. `False` delivers stereo.
            seconds: The length to read. For audio files, this takes a window at a random start and pads shorter
                clips. After `.video()`, it defaults to the clip's duration when that is the same for every clip,
                as with `fps` or `spread`; otherwise you must give it.
            max_seconds: Cut audio files to at most this length.
            buckets: Duration boundaries, in seconds. Batches then hold clips of similar length, which reduces
                padding. Needs a `duration` column.
            column: The audio column to read. Ignored after `.video()`.
            budget: Fill batches by total duration instead of number of clips. See [`Budget`][forebay.Budget].

        Returns:
            A pipeline that also delivers the audio."""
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
        """Cut random 3D patches from a dataset of volumes, for segmentation training.

        Adds `batch["image"]`, the patches `(B, C, D, H, W)`, and `batch["label"]`, their uint8 label maps
        `(B, 1, D, H, W)`. `batch["class"]`, `batch["centre"]` and `batch["start"]` describe each patch.

        ```python
        # Four 96^3 patches per CT volume, half of them centred on foreground.
        pipe = forebay.Pipeline(plan).patches(
            size=96, samples=4, pos=1, neg=1, intensity=(-57, 164, 0, 1)
        )
        ```

        The sampling follows MONAI's `RandCropByPosNegLabel`. Each patch is centred on a foreground voxel (any
        label above 0) with odds `pos : neg`, and on a background voxel otherwise, then shifted to fit inside the
        volume. Write the dataset with [`forebay.tools.ingest_volumes`](../guides/ingest.md#volumes).

        To read each volume once for all of its patches, use `Plan(window=forebay.StorageWindow(reuse=samples))`.

        Args:
            size: The patch size `(D, H, W)`, or one integer for a cube.
            samples: The patches per volume in each epoch, before the plan's weights.
            pos: The odds of a patch centred on foreground.
            neg: The odds of a patch centred on background.
            ratios: The odds of each class at the patch's centre, instead of `pos` and `neg`. The first is
                background, as in MONAI's `RandCropByLabelClasses`.
            pad_value: The value that pads a volume smaller than `size`, in stored units.
            intensity: `(a_min, a_max, b_min, b_max)`: scale the image from the first range to the second, as
                float32. Values outside are clipped unless you add a fifth value, `False`. By default the stored
                values are delivered unchanged.
            decompress: Where volumes are decompressed. `AUTO` uses the GPU when nvCOMP is installed and the
                volumes were written with frames of at most 16 KiB. `CPU` and `GPU` choose explicitly.

        Returns:
            A pipeline that delivers the patches.

        Raises:
            ValueError: `size` is not an integer or three of them, or `intensity` does not have 4 or 5 values."""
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
        """Call your own Python function on each sample.

        Use this for a format or a transform that forebay does not have. forebay still plans the steps, reads the
        columns ahead of time and collates the results. Your function runs on threads that share Python's GIL, so
        a built-in lane is faster where one exists.

        ```python
        def load(sample):
            image = decode(sample["image"])  # the column's bytes
            # this sample's own random draws
            rng = forebay.random.Random(sample["draw"])
            return {"image": augment(image, rng), "row": sample["row"]}


        pipe = forebay.Pipeline(plan).python(load, columns=["image"], device="cuda:0")
        ```

        `sample` is a dict. It holds the bytes of each requested column, any
        [`fields`][forebay.Pipeline.fields], and the sample's `row`, `position`, `epoch` and `draw`.
        `sample["read"](rows, columns)` reads other rows.

        Use `worker_init` for objects that are expensive to build or not safe to share between threads. Each
        thread calls it once, and passes what it returns to `fn` as a second argument:

        ```python
        def make_aug(worker):
            return A.Compose([A.RandomResizedCrop((224, 224)), A.HorizontalFlip()])


        def load(sample, aug):
            aug.set_random_seed(forebay.random.Random(sample["draw"]).seed())
            return {"image": aug(image=decode(sample["image"]))["image"]}


        pipe = forebay.Pipeline(plan).python(
            load, worker_init=make_aug, columns=["image"]
        )
        ```

        See [Bring your own loader](../guides/custom-loaders.md). `forebay.tuning.Python` sets the number of
        threads.

        Args:
            fn: Your function, called as `fn(sample)`, or `fn(sample, state)` with `worker_init`.
            columns: The columns whose bytes to read. `None` reads all of them.
            collate: A function that turns the list of a batch's results into the batch. `None` stacks arrays
                key by key.
            device: Where to move each batch, such as `"cuda:0"`. `None` leaves it in host memory.
            on_error: What to do when `fn` raises. `OnError.RAISE` stops the run. `REPLACE` puts another sample
                of the batch in its place and counts it in `batch["failures"]`.
            blobs: `Blobs.VIEW` passes read-only views of the bytes, which `np.frombuffer` and `cv2.imdecode`
                accept. `BYTES` passes copies as `bytes`, for libraries that need them.
            worker_init: Called once per thread with a [`Worker`][forebay.python_stage.Worker], which holds the
                thread's number and the count of threads.

        Returns:
            A pipeline that delivers what `fn` returns."""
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
        """Deliver columns as undecoded bytes.

        Adds `batch[column]`, a list of `bytes` with one entry per sample. Use it for data that you decode a whole
        batch at a time.

        ```python
        pipe = (
            forebay.Pipeline(plan)
            .image()
            .raw_bytes("annotation")
            .map(parse_annotations)
        )
        ```

        Args:
            columns: The columns to read.

        Returns:
            A pipeline that also delivers the bytes.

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
        """Read windows of a chunked array, such as a Zarr store of weather data. Unstable until forebay 0.1.

        Adds one entry named after the array, of shape `(B, *window)`.

        ```python
        indexed = forebay.index.zarr(
            "data/t2m-windows",
            "data/era5.zarr",
            "t2m",
            forebay.Window(dims={"time": 24, "lat": 64, "lon": 64}),
        )
        pipe = forebay.Pipeline(
            forebay.Plan(indexed.dataset, global_batch_size=16, seed=0)
        ).windows()
        for step, batch in pipe.to_torch("cuda").epoch(0):
            x = batch["t2m"]  # (16, 24, 64, 64) float32
        ```

        Each chunk is read and decoded once per step, however many windows overlap it. To keep decoded chunks for
        later steps, set `forebay.tuning.Pools(decoded_pool_mb=)`. Chunks missing from the store hold the array's
        fill value. If a chunk cannot be read, the windows that need it are replaced by others of the batch.

        This lane can be combined only with [`fields`][forebay.Pipeline.fields], which also gives each window's
        origin under its dimensions' names. See [Chunked arrays](../guides/arrays.md).

        Returns:
            A pipeline that delivers the windows.

        Raises:
            ValueError: The dataset was not made by `forebay.index.zarr`, or the pipeline has another lane."""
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
        """Decode a column with a decoder written in Rust. Unstable until forebay 0.1.

        The decoder declares its outputs, and each becomes an entry of the batch.

        ```python
        pipe = (
            forebay.Pipeline(plan)
            .lane(forebay.Decoder("pointcloud", column="cloud"))
            .fields("label")
        )
        for step, batch in pipe.epoch(0):
            points = batch["points"]  # all samples' points, end to end
            # sample i is points[offsets[i]:offsets[i + 1]]
            offsets = batch[forebay.keys.offsets_of("points")]
        ```

        `forebay.Decoder.available()` lists the decoders in this build, and
        [Writing a lane](../guides/extension-lanes.md) shows how to add one. The decoder also gets its column's
        [`Kind`][forebay.kinds.Kind] from the dataset's manifest. A sample that fails to decode is replaced by
        another of its batch. This lane can be combined only with [`fields`][forebay.Pipeline.fields].

        Args:
            decoder: The decoder, with its column and options.

        Returns:
            A pipeline that delivers the decoder's outputs.

        Raises:
            ValueError: The build has no such decoder (the message lists those it has), the decoder refuses its
                options or its column's kind, or the pipeline has a `.python` stage."""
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
        """Read fixed-length windows of token ids, for training a language model.

        Adds `batch["tokens"]`, an int64 array of shape `(B, seq_len + 1)`. The extra token makes the inputs and
        the next-token targets two views of the same array:

        ```python
        indexed = forebay.index.tokens("data/corpus", "data/tokens/*.bin")
        plan = forebay.Plan(
            indexed.dataset,
            global_batch_size=32,
            seed=0,
            shuffle=forebay.Blocks(256, 64),
        )
        pipe = forebay.Pipeline(plan).tokens(seq_len=1024).to_torch("cuda")
        for step, batch in pipe:
            inputs, targets = batch["tokens"][:, :-1], batch["tokens"][:, 1:]
        ```

        The files of a corpus form one long stream, cut every `seq_len` tokens, so a window can span two
        documents. With `packing`, each sample holds whole documents instead. To blend several corpora, pass a
        [`Mixture`][forebay.Mixture] as the plan's `weights`.

        The [Language models guide](../guides/language-models.md) covers indexing, shuffling, blending,
        fine-tuning and packing.

        Args:
            seq_len: The tokens per training sequence. Each window holds one more, for the last target.
            column: The column of token ids.
            documents: Also deliver where documents start and end, for attention that stays within a document.
                See [`Documents`][forebay.Documents].
            fim: Rewrite some documents for fill-in-the-middle training. See [`FIM`][forebay.FIM].
            loss_mask: Also deliver `batch["loss_mask"]`, float32 `(B, seq_len)`: 1 where a target counts in the
                loss and 0 where it does not. The masks come from the dataset, for example from
                `forebay.index.tokenize(prompt=)`. Rows without a mask count every token, and padding never
                counts.
            packing: Fill each sample with whole documents and pad the rest. See
                [`DocumentPacking`][forebay.DocumentPacking].
            dtype: The type of the ids: `DType.INT64`, which PyTorch expects, or `INT32`, which takes half the
                memory and is JAX's default.
            document_order: `DocumentOrder.SHUFFLED` shuffles the documents each epoch before cutting windows, as
                Megatron-LM does, at the cost of one read per document. `STORAGE` keeps them as stored.

        Returns:
            A pipeline that delivers the windows. Each batch also says where a window came from: `source`,
            `window` (its index in that source) and `source_epoch`.

        Raises:
            ValueError: `seq_len` is not positive, `dtype` is not one of the two above, or two options conflict:
                `fim` with `loss_mask` or `packing`, `packing` with `DocumentOrder.SHUFFLED`, or `documents` and
                `fim` with different `eos` ids."""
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
        """Read a column of stored tensors, such as embeddings or latents.

        Adds `batch[column]`, of shape `(B, *shape)`. Call it once per column.

        ```python
        pipe = forebay.Pipeline(plan).tensor(
            "latent", dtype=forebay.DType.FLOAT32, shape=(4, 64, 64)
        )
        ```

        For tensors with a different number of rows per sample, set `ragged=True` and give the largest row count
        in `shape`. Shorter tensors are padded with zeros, and `batch[column + "_len"]` holds their lengths.

        After [`video`][forebay.Pipeline.video], the tensor goes with the clip. Without `rate` it is the
        video's whole tensor, such as a caption embedding. With `rate` it is the part of a time series that covers
        the clip, such as audio features:

        ```python
        pipe = (
            forebay.Pipeline(plan)
            .video(frames=16, fps=8)
            .tensor("caption", shape=(77, 768))  # one per video
            # (B, 100, 1024): 2 s at 50 rows per second
            .tensor("wav2vec", shape=(1024,), rate=50)
        )
        ```

        See [Tensor columns](../guides/tensors.md).

        Args:
            column: The column to read, which is also its key in the batch.
            dtype: The type the tensors are stored in.
            shape: The shape of one sample's tensor. With `rate`, the shape of one row of the time series.
            ragged: Whether samples have different numbers of rows. The first entry of `shape` is then the most
                rows delivered.
            rate: Rows per second of the time series, after `.video()`. Rows past the end of the series are zero.
            seconds: The duration to read with `rate`. Defaults to `frames / fps`. Required when the video is
                sampled with `stride`.
            decompress: Where to decompress a column stored with `Codec.FBZC`. `AUTO` uses the GPU when nvCOMP is
                installed. Uncompressed columns ignore it.

        Returns:
            A pipeline that also delivers the column.

        Raises:
            ValueError: A column is given twice after `.video()`, `shape` is missing, or `rate` and `seconds` do
                not define a window."""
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
            device: A device string, index or `torch.device`. With a list of CUDA devices, each step yields a list
                with one batch per device. With `n` devices, device `i` takes data-parallel rank `rank * n + i`.
            max_failures: Raise once more than this many samples could not be read. `None` sets no limit.
            max_failure_rate: Raise once more than this fraction of samples could not be read. Checked after the
                first 1,000 samples.
            failed_step: What to do with a step in which every sample failed. `FailedStep.RAISE`, the default, stops
                the run. `DELIVER` delivers the step with the samples' data set to zero.
            tuning: Settings for threads, prefetching and IO, as a [`Tuning`][forebay.Tuning].
                [`forebay.tune`][forebay.tune] measures good values. `None` keeps the current ones.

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

        ```python
        for step, batch in pipe.to_jax().epoch(0):
            # a jitted function
            state, loss = train_step(state, batch["image"], batch["label"])
        ```

        The arrays are passed to JAX without a copy. Metadata such as `batch["row"]` stays on the host as NumPy
        arrays. PyTorch is not needed. [`map`][forebay.Pipeline.map] functions run when the batch is delivered,
        not ahead of time.

        Args:
            device: The index of the GPU in `jax.devices("gpu")`.
            max_failures: Raise once more than this many samples could not be read. `None` sets no limit.
            max_failure_rate: Raise once more than this fraction could not be read, after the first 1,000 samples.
            failed_step: What to do with a step in which every sample failed, as in
                [`to_torch`][forebay.Pipeline.to_torch].
            tuning: Settings for threads, prefetching and IO. `None` keeps the current ones.

        Returns:
            A pipeline that delivers JAX arrays."""
        p = self.to_torch(device, max_failures=max_failures, max_failure_rate=max_failure_rate,
                          failed_step=failed_step, tuning=tuning)
        return replace(p, _library="jax")._finalized()

    def to_dlpack(self, device: int | None = 0, max_failures: int | None = None,
                  max_failure_rate: float | None = None, failed_step: FailedStep | None = None,
                  tuning: Tuning | None = None) -> Pipeline:
        """Deliver batches as forebay's own tensors, for any library that reads DLPack or a raw pointer.

        ```python
        for step, batch in pipe.to_dlpack(0).epoch(0):
            x = cupy.from_dlpack(batch["image"])                    # through DLPack

        for step, batch in pipe.to_dlpack(0).epoch(0):
            with batch["image"].export(stream) as view:             # as a raw pointer
                launch(view.ptr, view.shape, view.dtype)
        ```

        Each array is a [`GpuTensor`][forebay._forebay.GpuTensor], or a `HostTensor` with `device=None`. A
        `GpuTensor` can be handed over only once, in one of the two ways above. In both, the consumer's CUDA
        stream waits for the batch, and forebay reuses the memory only after the work queued on that stream.

        With `export`, run all work on the memory on the stream you passed, and stop using the pointer when the
        `with` block ends. [Raw pointers and streams](../guides/dlpack.md) explains the rules.

        View a `HostTensor` in place with `np.asarray(t)`.

        Args:
            device: The CUDA device index. `None` runs the pipeline on the CPU.
            max_failures: Raise once more than this many samples could not be read. `None` sets no limit.
            max_failure_rate: Raise once more than this fraction could not be read, after the first 1,000 samples.
            failed_step: What to do with a step in which every sample failed, as in
                [`to_torch`][forebay.Pipeline.to_torch].
            tuning: Settings for threads, prefetching and IO. `None` keeps the current ones.

        Returns:
            A pipeline that delivers forebay tensors."""
        p = self.to_torch("cpu" if device is None else device, max_failures=max_failures,
                          max_failure_rate=max_failure_rate, failed_step=failed_step, tuning=tuning)
        return replace(p, _library="dlpack")._finalized()

    def to_numpy(self, device: int | None = None, max_failures: int | None = None,
                 max_failure_rate: float | None = None, failed_step: FailedStep | None = None,
                 tuning: Tuning | None = None) -> Pipeline:
        """Deliver batches as NumPy arrays in host memory.

        ```python
        for step, batch in pipe.to_numpy().epoch(0):
            print(batch["image"].shape)
        ```

        By default the whole pipeline runs on the CPU. Pass a GPU index to decode and transform on that GPU and copy
        the results back, for example to inspect what training would see.

        Args:
            device: The CUDA device to run on. `None` runs on the CPU.
            max_failures: Raise once more than this many samples could not be read. `None` sets no limit.
            max_failure_rate: Raise once more than this fraction could not be read, after the first 1,000 samples.
            failed_step: What to do with a step in which every sample failed, as in
                [`to_torch`][forebay.Pipeline.to_torch].
            tuning: Settings for threads, prefetching and IO. `None` keeps the current ones.

        Returns:
            A pipeline that delivers NumPy arrays.

        Raises:
            RuntimeError: The pipeline runs on the CPU but uses a GPU-only feature, such as NVDEC or a Triton kernel.
            TypeError: An array is bfloat16, which NumPy does not have."""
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
        """Apply runtime settings without choosing an output.

        Use this for a pipeline that has no `to_*` call. The `to_*` methods take `tuning=` themselves.

        Args:
            tuning: The [`Tuning`][forebay.Tuning] to apply. `None` restores the defaults.

        Returns:
            A pipeline with the settings."""
        overrides: dict[str, Any] = tuning.pipeline_overrides() if tuning is not None else {}  # (replace's kwargs)
        return replace(self, _tuning=tuning, **overrides)

    def fields(self, *names: str) -> Pipeline:
        """Add columns of the dataset, or of its annotations, to each batch.

        Each becomes an array with one value per sample, on the output device.

        ```python
        pipe = forebay.Pipeline(plan).image().fields("quality", "camera")
        for step, batch in pipe.epoch(0):
            quality, camera = batch["quality"], batch["camera"]
        ```

        What arrives depends on the column:

        | column | in the batch | missing values |
        |---|---|---|
        | integer, bool | the stored type (see below) | 0, and True in `batch[name + "_is_null"]` |
        | floating point | the stored type | NaN |
        | string | int64 codes, numbering the sorted values | -1 |
        | list of numbers | all samples' lists, end to end | an empty list |

        int8, uint32 and uint64 columns are widened to int16, int64 and int64, and numbers from annotations are
        float64. To turn a code back into its string, use
        `forebay.attributes(ds).names[name][code]`. Sample `i` of a list column is
        `batch[name][offsets[i]:offsets[i + 1]]`, where `offsets = batch[forebay.keys.offsets_of(name)]`, and
        `batch[forebay.keys.length_of(name)]` holds the lengths.

        A pipeline can consist of fields alone, for tabular data: `forebay.Pipeline(plan).fields("price", "label")`.

        Args:
            *names: The columns to add.

        Returns:
            A pipeline that also delivers the columns.

        Raises:
            ValueError: A column does not exist, or holds several tags per sample. Raised when iteration starts."""
        from forebay.python_stage import FieldsOf, _Python

        p = replace(self, _fields=self._fields + tuple(names))
        if names and not p._has_lane() and p._python is None:
            p = replace(p, _python=_Python(FieldsOf(), ()))
        return p

    def attributes(self) -> Attributes:
        """Return the dataset's columns and annotations, one value per row.

        This is [`forebay.attributes`][forebay.attributes] for the pipeline's dataset.

        Returns:
            The attributes. Index them by name for a NumPy array."""
        from forebay.annotations import attributes

        return attributes(self.plan.source)

    def unit_attributes(self) -> UnitAttributes | None:
        """Return the attributes of each unit, when the plan samples annotated spans.

        Each unit also has its video's `row` and its `start` and `end` in seconds.

        Returns:
            The attributes, or `None` unless the plan's `units` are `Intervals` or `TimeWindows`."""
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
        """Resize, crop, flip and augment images or video, then convert them to floating point.

        The transforms match torchvision's, and their random draws come from the plan's seed, so a resumed run
        repeats them exactly.

        ```python
        train = forebay.Pipeline(plan).image().transform(
            forebay.RandomResizedCrop(224),
            forebay.HFlip(),
            forebay.ColorJitter(0.4, 0.4, 0.4),
            forebay.Normalize(MEAN, STD),
        )
        ```

        List the transforms in this order, with at most one of each kind:

        | stage | transforms |
        |---|---|
        | sizing | `Resize`, `CenterCrop`, `RandomResizedCrop`, `ResizeShortestEdge` |
        | geometric | `RandomScaleCrop`, `HFlip`, `VFlip`, `RandomAffine`; or `RandAugment` instead |
        | colour | `ColorJitter`, `RandomGrayscale`, `RandomGamma` |
        | blur and noise | `GaussianBlur` or `BoxBlur`, then `RandomNoise` |
        | normalisation | `Normalize` |
        | erasing | `RandomErasing`, `Occlude` |

        Sizing transforms, and an `HFlip` right after them, run inside the decoder. The rest run on the whole
        batch. The result is float32 in `[0, 1]` before `Normalize`, except that a chain of only sizing and
        geometric transforms keeps uint8 images as uint8.

        Masks, boxes, points and optical flow follow the image's crop, flip and other geometric changes. forebay
        finds them from the dataset's column kinds, or you can name them:

        ```python
        pipe = (
            forebay.Pipeline(plan)
            .image()
            .tensor("boxes", dtype=forebay.DType.FLOAT32, shape=(1, 4))
            .transform(
                forebay.RandomResizedCrop(224),
                forebay.HFlip(),
                targets={"boxes": forebay.Role.BOXES},
            )
        )
        ```

        Read such columns before the chain that sizes the images. The [Transforms guide](../guides/augment.md)
        shows the effect of each transform and how targets follow.

        Args:
            *ops: The transforms, in the order above.
            columns: The columns to transform. The default is `"image"`, or `"video"` after `.video()`. All frames
                of a clip get the same draw.
            targets: The role of each column that follows the geometry, as `{column: forebay.Role}`. `None` uses
                the dataset's column kinds.
            dtype: The output type, such as `torch.bfloat16`. With no transforms, this only converts the images,
                to `[0, 1]`.

        Returns:
            A pipeline with the transforms.

        Raises:
            TypeError: An argument is not a transform.
            ValueError: The transforms are out of order or repeated, an image column is sized twice, a transform's
                options are invalid, or a target cannot follow the sizing transforms."""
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
        """Add values from rows around each sample, such as a robot's recent states and next actions.

        ```python
        # States at the previous and current rows, and the next 16 actions.
        pipe = (
            forebay.Pipeline(plan)
            .video(offsets=[-0.1, 0.0])
            .offsets(states, deltas=[-1, 0], groups=episode, out="state")
            .offsets(actions, deltas=range(16), groups=episode, out="action")
        )
        ```

        `batch[out]` has shape `(B, len(deltas), ...)`. A delta that leaves the sample's group, such as its
        episode, repeats the group's first or last row and is marked in `batch[out + "_is_pad"]`. This reproduces
        LeRobot's `delta_timestamps`.

        Args:
            values: An array with one entry per row or unit, matching `key`.
            deltas: The rows to take, relative to the sample's.
            groups: The group of each row. Rows of a group must be contiguous. `None` treats all rows as one group.
            key: What `values` is indexed by: `"unit"` for a plan over video units, otherwise `"row"`.
            out: The key of the result in the batch.

        Returns:
            A pipeline with the stage."""
        from forebay.offsets import Offsets

        return replace(self, _maps=self._maps + (Offsets(values, deltas, groups, key, out),))

    def mosaic(self, m: Mosaic) -> Pipeline:
        """Combine four images into one, as YOLO's Mosaic and RandomPerspective do.

        Resize the images with `ResizeShortestEdge` first, so that their long side is `imgsz`:

        ```python
        m = forebay.Mosaic(imgsz=640)
        pipe = (
            forebay.Pipeline(plan)
            .image()
            .transform(forebay.ResizeShortestEdge(640, max_size=640, divisibility=640))
            .map(attach_boxes)  # adds batch["boxes"] and batch["cls"]
            .mosaic(m)
        )
        ```

        Each image is combined with three others of its batch, and the boxes move with the pixels. See
        [`Mosaic`][forebay.Mosaic] for the settings.

        Args:
            m: The mosaic settings.

        Returns:
            A pipeline with the stage."""
        m = frozen(m)
        from forebay.mosaic import MosaicStage

        return replace(self, _maps=self._maps + (MosaicStage(m),))

    def kernel(self, *kernels: Kernel) -> Pipeline:
        """Run your own Triton kernels on each batch.

        A [`Kernel`][forebay.kernel.Kernel] declares which columns a kernel reads and writes. forebay compiles it
        once per GPU, and launches it for each batch without Python code in between. Its outputs are added to the
        batch. Kernels can take the plan's seed and the samples' draw keys, for reproducible random numbers.

        [Custom kernels and .map](../guides/kernels.md) has complete examples, and compares this with
        [`map`][forebay.Pipeline.map]. Needs a CUDA output.

        Args:
            *kernels: The kernels, in order.

        Returns:
            A pipeline with the stage."""
        from forebay.kernel import KernelStage

        return replace(self, _maps=self._maps + (KernelStage(kernels, self.plan.seed),))

    def heatmaps(self, hm: Heatmaps) -> Pipeline:
        """Draw landmark points as Gaussian heatmaps, the training targets of many landmark detectors.

        ```python
        pipe = (
            forebay.Pipeline(plan)
            .image()
            .tensor("points", dtype=forebay.DType.FLOAT32, shape=(98, 2))
            .transform(
                forebay.RandomResizedCrop(256), targets={"points": forebay.Role.POINTS}
            )
            .heatmaps(forebay.Heatmaps(sigma=1.5, stride=4, column="points"))
        )
        ```

        Adds `batch["heatmap"]`, one map per point: float32 `(B, K, H / stride, W / stride)`. Video clips have `T`
        after `B`. Add this stage after the transforms that move the points. See [`Heatmaps`][forebay.Heatmaps] for
        the settings.

        Args:
            hm: The heatmap settings.

        Returns:
            A pipeline with the stage."""
        hm = frozen(hm)
        from forebay.heatmap import HeatmapStage

        return replace(self, _maps=self._maps + (HeatmapStage(hm),))

    def mixup(self, mx: Mixup) -> Pipeline:
        """Blend pairs of images and their labels with Mixup or CutMix, as timm does.

        ```python
        pipe = (
            forebay.Pipeline(plan)
            .image()
            .transform(forebay.RandomResizedCrop(224), forebay.Normalize())
            .mixup(forebay.Mixup(num_classes=1000, mixup_alpha=0.8, cutmix_alpha=1.0))
        )
        for step, batch in pipe.epoch(0):
            loss = soft_cross_entropy(model(batch["image"]), batch["target"])
        ```

        Adds `batch["target"]`, the soft labels `(B, num_classes)`. Add this stage after `transform`. See
        [`Mixup`][forebay.Mixup] for the settings.

        Args:
            mx: The Mixup settings.

        Returns:
            A pipeline with the stage."""
        mx = frozen(mx)
        from forebay.mixup import MixupStage

        return replace(self, _maps=self._maps + (MixupStage(mx),))

    def text(self, column: str, *ops: _text.Choice | _text.Longest | _text.TagShuffle | _text.TagDropout | _text.CaptionDropout,
             tokenizer: Callable[[Sequence[str]], Array] | _text.Tokenizer | None = None, out: str | None = None) -> Pipeline:
        """Add a column of text, optionally augmented and tokenized.

        ```python
        tokenizer = forebay.text.Tokenizer("bert-base-cased", max_length=77)
        pipe = (
            forebay.Pipeline(plan)
            .image()
            .text("caption", forebay.text.CaptionDropout(0.1), tokenizer=tokenizer)
        )
        for step, batch in pipe.epoch(0):
            captions, ids = batch["caption"], batch["caption_tokens"]
        ```

        `batch[column]` is a list of strings, after the text ops. The tokenizer's output goes under `out`.

        A `forebay.text.Tokenizer` runs in Rust without holding Python's GIL. A tokenizer written in Python can
        slow training down; run it in several processes with
        `forebay.Tuning(text={"caption_tokens": forebay.tuning.Text(workers=4)})`. See the
        [Text guide](../guides/text.md).

        Args:
            column: The text column to read.
            *ops: Text ops from `forebay.text`, such as `TagShuffle` or `CaptionDropout`, applied in order.
            tokenizer: A `forebay.text.Tokenizer`, or a function from a list of strings to an array. `None` adds
                no tokens.
            out: The key of the tokens in the batch. The default is `f"{column}_tokens"`.

        Returns:
            A pipeline with the stage."""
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
        """Call your own function on each batch.

        The function receives the batch dict, and returns it with entries added or changed.

        ```python
        def add_mean(batch):
            batch["mean"] = batch["image"].float().mean(dim=(1, 2, 3))
            return batch

        pipe = forebay.Pipeline(plan).image().map(add_mean).to_torch("cuda:0")
        ```

        Several calls run in order. The function must not remove or replace entries that forebay writes, such as
        `row`; write results under new keys.

        On a PyTorch CUDA pipeline, the function runs ahead of time on a separate CUDA stream, so its GPU work
        overlaps the training step. To benefit, it should only queue GPU work. Calls that wait for the GPU, such
        as `.item()` and `.cpu()`, hold up the loop.

        Args:
            fn: The function, from batch to batch.
            overlap: `False` runs the function on your own stream, when the batch is delivered.

        Returns:
            A pipeline with the stage."""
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
        """Return what is needed to resume after the last delivered batch.

        Save it with the model:

        ```python
        torch.save({"model": model.state_dict(), "data": pipe.state_dict()}, path)
        ```

        It holds the next step, this rank's position in the sample stream, and a fingerprint of the plan.
        [`load_state_dict`][forebay.Pipeline.load_state_dict] explains when a state can be loaded.

        Returns:
            The state, as a [`ResumeState`][forebay.ResumeState]. It has no fingerprint when the plan's order is a
            Python function."""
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
        """Resume from a saved state, at the batch after the last one delivered.

        ```python
        checkpoint = torch.load(path)
        pipe.load_state_dict(checkpoint["data"])
        for epoch in range(start_epoch, epochs):
            for step, batch in pipe.epoch(epoch):  # the first epoch continues mid-way
                train(batch)
        ```

        The state can be loaded on a different number of GPUs, except for an audio [`Budget`][forebay.Budget],
        whose batches depend on that number. It can be loaded with any [`Tuning`][forebay.Tuning], and after the
        dataset was copied or moved. The plan, the dataset's rows and the settings that decide which samples share
        a batch must be the same. See [Exact resume](../concepts/model.md#exact-resume).

        Args:
            state: A state from [`state_dict`][forebay.Pipeline.state_dict].

        Raises:
            ValueError: The state belongs to another plan or dataset (the message lists the differences), comes from
                an incompatible forebay version, or was saved on another world size under a `Budget`."""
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
        """Find where a dataset row is delivered.

        Together with [`item_at`][forebay.Pipeline.item_at], this shows how training will see a sample, before it
        gets there:

        ```python
        position = pipe.positions_of(row=5, epochs=[89])[0]
        sample = pipe.item_at(position)  # cropped and augmented as in epoch 89
        ```

        A position is a sample's index in the plan's whole stream, over all epochs and ranks. It is the value in
        `batch["position"]`. In most plans its step is `position // plan.global_batch_size`. Nothing is read, and
        most plans find the answer without stepping through earlier epochs.

        Args:
            row: The dataset row. For video it names the video, and for patches the volume.
            epochs: The epochs to search, such as `[89]` or `range(3)`.

        Returns:
            The positions, in order. Empty if the plan never uses the row.

        Raises:
            TypeError: `epochs` is a single number."""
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
        """Return one batch exactly as training will receive it.

        Use it to look at the batch behind a loss spike, from the step in your log:

        ```python
        batch = pipe.batch_at(41_200)
        ```

        Call it on the pipeline you train with, since CPU and GPU decoders can differ slightly. On several ranks, it
        returns this rank's part. The pipeline's own position does not change. For many steps, iterate
        [`steps`][forebay.Pipeline.steps] instead, since each call starts the pipeline anew.

        The result is exact as long as no read failed earlier in the run. Otherwise, pass `start_position`.

        Args:
            step: The step.
            start_position: The stream position at which the run started this step, from
                `state_dict()["position"]` saved just before it. Needed only after failed reads.

        Returns:
            The batch, on the same device as in training."""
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
                      _resume_step=None, _window_plan=self._shared_window_plan(),
                      _token_plan=self._shared_token_plan() if self._tokens is not None else None)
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
        """Return one sample exactly as training will receive it, augmentation included.

        Use it to check an augmentation on a particular image, or to look at a sample named in a log. For many
        samples, iterate [`steps`][forebay.Pipeline.steps] instead, since each call starts the pipeline anew.

        The result is exact as long as no read failed earlier in the run. A failed read moves all later samples on
        by one. To reproduce a run after that, pass the step and position of a state saved shortly before:

        ```python
        sample = pipe.item_at(
            position, start_step=state["step"], start_position=state["position"]
        )
        ```

        Args:
            position: The sample's position, as in `batch["position"]`.
            start_step: The `step` of a saved state, at or before the sample's step.
            start_position: The `position` of the same state.

        Returns:
            The sample's entries of its batch, with `step` added.

        Raises:
            ValueError: Another rank delivers this position, `start_position` is given without `start_step`, or
                failed reads moved the sample out of its batch."""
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
        """Iterate over steps without end, continuing from one epoch into the next.

        `for step, batch in pipe` does the same. Use it when the training loop counts steps rather than epochs:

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
            A generator of `(step, batch)` pairs. Closing it releases the pipeline's threads and buffers."""
        if start_step is None:
            return self.__iter__()
        return self._iter_from(start_step, None, progress=True)

    def stats(self) -> PipelineStats:
        """Return counters for the batches delivered so far.

        They include the steps and samples delivered, the rate, how long the loop waited for batches, and a summary
        of IO. Batches that raised before they reached the loop are not counted.
        [`explain`][forebay.Pipeline.explain] interprets these numbers.

        Returns:
            The counters. Empty before the first batch."""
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
        """Show the keys, types, shapes and devices of this pipeline's batches.

        ```python
        print(pipe.batch_schema())
        ```

        It builds the next batch to find out, so your own [`map`][forebay.Pipeline.map] functions are included. The
        pipeline's position does not change.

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
        if isinstance(b, list):  # (several devices: the first device's batch)
            b = b[0]
        if not isinstance(b, dict):
            return BatchSchema({"batch": describe(b)}, step)
        return BatchSchema({k: describe(v) for k, v in b.items()}, step)

    def explain(self, print_report: bool = True) -> Report:
        """Report whether training waited for data, and what to change if it did.

        Call it after a few hundred steps of real training:

        ```python
        for step, batch in pipe.epoch(0):
            train(batch)
        report = pipe.explain()
        ```

        [Explain and check](../concepts/explain.md) shows a report and how to read it.

        Args:
            print_report: Print the report.

        Returns:
            The report. Its `findings` list what to change, with the largest estimated gain first.

        Raises:
            RuntimeError: The pipeline has not delivered any batches."""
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
        """Look for mistakes in the plan and pipeline, before training.

        ```python
        pipe.check()  # prints a report; raises on an error
        ```

        It reports, for example, batch rules that the data cannot satisfy, oversampling that repeats reads, high
        request counts, and documents that packing cuts off before any token that counts in the loss. Each issue
        comes with a suggested fix. See [Explain and check](../concepts/explain.md).

        Args:
            plan: Also plan some steps and check what they contain. `False` checks only the settings.
            steps: The number of steps to plan.
            print_report: Print the report.
            raise_on: Raise for issues of this severity or worse. `None` never raises.

        Returns:
            The issues, most severe first.

        Raises:
            forebay.check.CheckFailed: An issue is at least as severe as `raise_on`."""
        from forebay.check import check

        return check(self, plan=plan, steps=steps, print_report=print_report, raise_on=raise_on)

    def diversity(self, windows: int = 8, steps: int = 50, epochs: int = 2, by: str | None = None) -> Across:
        """Measure how well a plan mixes its batches, without reading data.

        A plan can mix well at the start and badly later on, or on another rank. This samples several stretches of the
        first epochs, across all ranks, and compares their batches with independent random sampling.

        ```python
        pipe.diversity(by="camera")
        ```

        Args:
            windows: The number of stretches to plan.
            steps: The steps in each stretch.
            epochs: The number of epochs to spread them over.
            by: The column whose groups should mix, such as a camera or a source. The default is the column of the
                plan's batch rule, or else the label.

        Returns:
            For each stretch, its diversity (1 means as mixed as independent random sampling) and the groups it
            missed. Also the lowest and median diversity, and how far apart repeats of a row are.

        Raises:
            ValueError: `by` is not a column that groups rows."""
        from forebay.tools.plan_metrics import diversity_across

        return diversity_across(self, windows, steps, epochs, by)

    def tradeoffs(self, candidates: list[Candidate] | None = None, steps: int = 300, print_report: bool = True,
                  **estimate_kw: Unpack[EstimateKw]) -> Tradeoffs:
        """Compare ways to shuffle: what each costs in reads, and how well it mixes batches.

        ```python
        pipe.tradeoffs()  # prints a table; nothing is read
        ```

        For each candidate, the table gives the estimated samples/s and what limits it, requests and MB per sample,
        the cost of an epoch's requests, and the diversity of the batches. Candidates that no other beats on every
        count are marked. See [Shuffling and IO cost](../concepts/shuffle.md).

        Args:
            candidates: The plans to compare, each a dict of `Plan` arguments to change. `None` compares the shuffle
                modes and several window sizes.
            steps: The number of steps to plan for each.
            print_report: Print the table.
            **estimate_kw: Measurements of your setup, passed to
                [`PlanView.estimate`][forebay.plan_view.PlanView.estimate], such as `step_ms=` or
                `decode_ms_per_sample=`.

        Returns:
            The table."""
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
        if len(self._devices) <= 1:
            self._shared_window_plan()  # (built before the lanes open, so every lane reads it)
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

    def _several_lanes(self) -> bool:
        """Whether the pipeline runs several lanes over one plan (image columns beside each other or tensors)."""
        return bool(self._more_images) or (bool(self._tensors) and self._image is not None)

    def _image_or_tensor_lanes(self) -> bool:
        """Whether every lane is an image or a tensor lane (the lanes that read a shared window plan)."""
        return ((self._image is not None or bool(self._tensors)) and self._video is None and self._audio is None
                and self._patches is None and self._python is None and self._tokens is None)

    def _sized_columns(self) -> tuple[str, ...] | None:
        """The columns whose stored bytes size the window plan's blocks.

        The plan's own, else (several lanes) every lane's; `None` leaves each lane its own column's bytes."""
        named = self.plan.window._columns_of(self.plan.source) if self.plan.window is not None else None
        if named is None:
            return self._window_columns
        if not self._image_or_tensor_lanes():
            raise ValueError("StorageWindow: windows sized by named columns plan image and tensor lanes only")
        return named

    def _shared_window_plan(self) -> _forebay.WindowPlan | None:
        """The window plan every planner and lane of this pipeline reads, built once.

        `None`: no window plan, or lanes that build their own. The pipeline's planner builds it (`_planner`);
        previews, epoch bounds, every lane of a join and the copies that iterate from a step then all compose the
        same batches from this one plan."""
        if self._window_plan is not None:
            return self._window_plan
        if (self.plan.window is None and self.plan.rule is None) or not self._image_or_tensor_lanes():
            return None
        if "_window_plan" not in self._state:
            if "_planner" not in self._state:
                self._state["_planner"] = self._planner()
            self._state.setdefault("_window_plan", None)
        shared: _forebay.WindowPlan | None = self._state["_window_plan"]
        return shared

    def _shared_token_plan(self) -> _forebay.TokenPlan:
        """The token plan every planner and the lane of this token pipeline read, computed once.

        Its windows or its packed bins: a corpus is packed once, whatever previews, counts or delivers its
        samples."""
        if self._token_plan is not None:
            return self._token_plan
        if "_token_plan" not in self._state:
            if "_planner" not in self._state:
                self._state["_planner"] = self._planner()
            self._state["_token_plan"] = cast(_forebay.TokenPlanner, self._state["_planner"]).token_plan
        shared: _forebay.TokenPlan = self._state["_token_plan"]
        return shared

    def _known_window_plan(self) -> _forebay.WindowPlan | None:
        """The shared window plan once built (`_shared_window_plan`), without building it."""
        known: _forebay.WindowPlan | None = self._window_plan or self._state.get("_window_plan")
        return known

    def _lane_subs(self) -> list[tuple[str, Self]]:
        """The one-lane pipelines a pipeline of several lanes runs, as `(name, pipeline)`.

        Each image column, then the tensors (`"tensors"`). Execution and `plan_view` both use them, so a preview reads what the lanes read. Every lane plans the same
        rows, by the bytes of all their columns when a window or rule groups the reads (or the columns the plan
        names), and reads the one window plan the pipeline shares; the first delivers the fields, except list
        fields, which the join gathers by its delivered rows."""
        p = self.plan
        specs = ([self._image] if self._image is not None else []) + list(self._more_images)
        wc = (tuple([m.column for m in specs] + [t[0] for t in self._tensors])
              if (p.window is not None or p.rule is not None) else None)
        shared = self._known_window_plan()
        lists = _list_fields(self)
        own = tuple(n for n in self._fields if n not in lists)
        subs = [(m.column, replace(self, _image=m, _more_images=(), _tensors=(), _bytes=(), _fields=own if i == 0 else (),
                                   _maps=(), _window_columns=wc, _window_plan=shared)) for i, m in enumerate(specs)]
        if self._tensors:
            subs.append(("tensors", replace(self, _image=None, _more_images=(), _fields=(), _maps=(),
                                            _window_columns=wc, _window_plan=shared, _bytes=())))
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
        lane = _forebay.TokenLane(*args, **kw, plan=self._shared_token_plan())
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
            sized = self._sized_columns()
            if sized is not None:
                kw["window_columns"] = list(sized)
            shared = self._known_window_plan() if self._image_or_tensor_lanes() else None
            if shared is not None:
                kw["window_plan"] = shared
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
        """The lane planner of this pipeline (no IO beyond the manifest / indexes).

        A pipeline of several lanes plans with its first lane's planner, as every lane plans the same rows. A
        window plan the planner builds becomes the one the pipeline shares (`_shared_window_plan`)."""
        planner = self._lane_subs()[0][1]._planner() if self._several_lanes() else self._one_planner()
        if (self.plan.window is not None or self.plan.rule is not None) and "_window_plan" not in self._state:
            self._state["_window_plan"] = getattr(planner, "window_plan", None)
        return planner

    def _one_planner(self) -> _Planner:
        """The planner of this pipeline's one lane."""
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
            known = self._token_plan or self._state.get("_token_plan")
            return _forebay.TokenPlanner(*token_args, **token_kw, plan=known)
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
        """Return the first step of an epoch, and the first step after it.

        By default (`Last.WRAP`), an epoch's last step can also hold the first samples of the next epoch. That step
        counts towards the epoch of its first sample.

        Args:
            epoch: The epoch, counted from 0.

        Returns:
            `(first, end)`, where `end` is not part of the epoch."""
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

    def _steps(self, epoch: int = 0) -> int:
        """The steps of training epoch `epoch`, exact (private until the Plan owns its units).

        Budgets, window plans and packing vary them from epoch to epoch."""
        return self.steps_per_epoch(epoch)

    def _samples(self, epoch: int = 0) -> int:
        """The samples of training epoch `epoch` over every rank, exact (private until the Plan owns its units).

        Its real samples: a `Last.PARTIAL` end's padding, a `Last.DROP` end's dropped samples and a budget plan's
        filler batches left out. Read from the plan alone."""
        if "_planner" not in self._state:
            self._state["_planner"] = self._planner()
        return int(self._state["_planner"].epoch_samples(epoch))

    def steps_per_epoch(self, epoch: int = 0) -> int:
        """Return the number of steps in an epoch.

        Window plans and fractional weights can give epochs of different lengths.

        Args:
            epoch: The epoch, counted from 0."""
        a, b = self.epoch_bounds(epoch)
        return b - a

    def epoch(self, epoch: int) -> _Gen:
        """Iterate over the batches of one epoch.

        ```python
        for epoch in range(90):
            for step, batch in pipe.epoch(epoch):
                train(batch)
        ```

        Step numbers continue across epochs: if epoch 0 has ten steps, epoch 1 starts at step 10. After
        [`load_state_dict`][forebay.Pipeline.load_state_dict], the epoch that holds the saved step continues from
        it, so a restarted loop repeats no samples.

        Args:
            epoch: The epoch, counted from 0.

        Yields:
            A `(step, batch)` pair for each step."""
        a, b = self.epoch_bounds(epoch)
        sub = replace(self)
        for k in ("_planner", "_window_plan", "_token_plan", "_order", "_order_errors"):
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
        """Work out what a language-model run will see in a given number of training tokens.

        ```python
        budget = pipe.token_budget(10_000_000_000)
        print(budget.text())
        ```

        For each source of a [`Mixture`][forebay.Mixture], the report gives its samples, its share, and how many
        times the run passes over it. This shows whether a small source repeats too often, or a large one is never
        finished. With `loss_mask=True`, it also counts the tokens that contribute to the loss.

        Args:
            tokens: The budget in input tokens over all ranks, `seq_len` per sample. The report covers the fewest
                steps that reach it.
            epochs: The number of epochs the run will iterate. If they end before the budget, the report's
                `shortfall` says by how much. `None` means the run does not stop at an epoch.

        Returns:
            The report.

        Raises:
            ValueError: The pipeline does not read tokens, or an argument is not positive."""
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
        """List the memory and disk space this pipeline will use, before it runs.

        ```python
        print(pipe.to_torch("cuda").resources().text())
        ```

        Each entry names what is allocated, where (host, pinned host, GPU or disk), how much, and the setting that
        changes it. The report compares the totals with what the machine has free, and suggests what to reduce. For a
        remote dataset it also estimates the effect of a local cache. Call it after `to_torch` or another output
        method, since the device changes the sizes.

        Returns:
            The report, as a [`Resources`][forebay.resources.Resources]."""
        from forebay.resources import resources

        return resources(self)

    def plan_view(self, steps: int = 200, start: int | None = None, shuffle: ShuffleSpec | None = None,
                  resolve: bool = False, media_sample: int = 32, columns: Sequence[str] = ()) -> PlanView:
        """Plan some steps and return what each would read, without reading data or using a GPU.

        ```python
        view = pipe.plan_view(steps=500)
        print(view.summary())
        view.sql(
            "SELECT label, COUNT(*) AS n FROM samples GROUP BY label ORDER BY n DESC"
        )
        ```

        The [`PlanView`][forebay.plan_view.PlanView] has two tables: one row per sample, with its dataset row and
        label, and one row per step, with its reads and bytes. See [Querying the plan](../guides/plan-view.md).

        Args:
            steps: The number of steps to plan.
            start: The first step. `None` starts where the pipeline would.
            shuffle: Plan with another shuffle, for comparison.
            resolve: For video, also find each clip's start time, decoded frames, requests and bytes. This reads the
                videos' indexes, which are small.
            media_sample: With `resolve`, the number of clips whose frames are counted exactly, by reading them. The
                counts of the others are estimated from these.
            columns: Columns of the dataset to add to the samples table. Text columns appear as codes, and
                `view.names` holds their values.

        Returns:
            The view.

        Raises:
            ValueError: A name in `columns` does not exist."""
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

    def _packed_view(self, steps: int = 200, start: int | None = None) -> dict[str, NDArray]:
        """Each sample of this rank's steps `[start, start + steps)` as the token plan packs it.

        Private until the Plan owns its units. Per sample: `step`, `slot`, `position`, `epoch` (the training
        epoch), `source`, `source_epoch` (the epoch of the source's documents it packs: a training epoch can reach
        into the next one), `bin` (its number in that source epoch) and `real` (not a `Last.PARTIAL` epoch end's
        padding); its documents as values plus offsets (`documents`, `document_offsets`), with each document's
        tokens in its source's stream (`document_first`, `document_end`). It reads the pipeline's one token plan:
        nothing is packed again.

        Raises:
            ValueError: The pipeline does not pack documents."""
        if self._tokens is None or self._tokens.packing is None:
            raise ValueError("_packed_view: a pipeline of packed documents (Pipeline.tokens(packing=))")
        self._shared_token_plan()
        if "_planner" not in self._state:
            self._state["_planner"] = self._planner()
        planner = cast(_forebay.TokenPlanner, self._state["_planner"])
        cols = planner.bins(steps, self._start_step if start is None else start)
        return {k: np.asarray(v, bool if k == "real" else np.int64) for k, v in cols.items()}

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

        self._shared_window_plan()  # (the preview composes the batches the lanes will: one window plan)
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
            token_planner = _forebay.TokenPlanner(*token_args, **token_kw, plan=self._shared_token_plan())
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
        """Measure how fast training would run if data loading took no time.

        It reads a few batches, then runs your training step on them repeatedly. No change to the loader can make
        training faster than this.

        ```python
        ceiling = pipe.ceiling(lambda batch: train_step(batch["image"], batch["label"]))
        print(ceiling["samples_per_s"])
        ```

        Later calls to [`explain`][forebay.Pipeline.explain] and [`plan_view`][forebay.Pipeline.plan_view] compare the
        loader with this limit. The pipeline's position does not change.

        Args:
            step: Your training step, called with each batch. `None` measures the delivery of the batches alone.
            steps: The number of timed steps.
            warmup: The number of untimed steps before them.
            batches: The number of different batches to read and reuse.

        Returns:
            A dict with `step_ms`, `samples_per_s`, `batch`, `with_step` and `maps`."""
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
    """Wrap a pipeline as a data loader that yields one epoch per pass, for trainers.

    Lightning, the Transformers `Trainer` and similar libraries expect an object like a torch `DataLoader`.

    ```python
    loader = forebay.Epochs(train_pipe.to_torch(device))
    val_loader = forebay.Epochs(val_pipe.to_torch(device), advance=False)
    trainer.fit(model, loader, val_loader)
    ```

    - Iterating yields the batches of the current epoch, then moves on to the next.
    - `len(loader)` is the number of steps in the current epoch.
    - `set_epoch(e)` selects an epoch.
    - `state_dict()` and `load_state_dict()` save and restore the position, also in the middle of an epoch.

    [Training frameworks](../guides/trainers.md) has a tested example for each trainer.

    Args:
        pipe: The pipeline, with its output chosen.
        epoch: The first epoch.
        advance: Whether each pass moves to the next epoch. Use `False` for evaluation.
        length: What `len()` returns after resuming in the middle of an epoch. `EpochLength.WHOLE` counts the
            whole epoch, as Lightning expects. `LEFT` counts the steps that remain, as the Transformers `Trainer`
            expects."""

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
    """Map the rows of a primed dataset to the rows of the original.

    Use it when a table of your own, such as boxes or landmarks, is in the order of the original dataset:

    ```python
    source = forebay.source_rows(pipe)

    def attach_boxes(batch):
        batch["boxes"] = boxes[source[batch["row"]]]
        return batch
    ```

    For a dataset that was not primed, each row maps to itself.

    Args:
        x: A pipeline, dataset or pack.

    Returns:
        An int64 array with the original row of each row."""
    import numpy as np

    from forebay.annotations import attributes

    src = x.plan.source if isinstance(x, Pipeline) else x
    a = attributes(src)
    if "source_row" in a:
        return np.asarray(a["source_row"]).astype(np.int64)
    return np.arange(a.rows, dtype=np.int64)



def debug(log: bool | None = None, verify: bool | None = None, no_skip: bool | None = None) -> None:
    """Turn on debugging aids for all pipelines of this process.

    Arguments that you leave out keep their current setting.

    Args:
        log: Print why each failed or skipped sample could not be read.
        verify: Check every video clip against a second, independent decode. This is slow.
        no_skip: Decode video pictures that could be skipped because no other picture needs them."""
    _forebay.set_debug(log, verify, no_skip)


@contextlib.contextmanager
def trace(path: str | os.PathLike[str], max_events: int = 2_000_000) -> Generator[None]:
    """Record a timeline of the pipelines that run inside the `with` block.

    ```python
    with forebay.trace("run.json"):
        for step, batch in pipe.epoch(0):
            train(batch)
    ```

    Open the file at [ui.perfetto.dev](https://ui.perfetto.dev). It shows the work of the decode threads and the
    uploads. On your own thread, `python.wait` is time spent waiting for data, and `python.step` is your training
    step. Nsight Systems shows the same events without this call.

    Args:
        path: The file to write, in Chrome's trace format.
        max_events: The most events to record. Later ones are dropped, with a warning."""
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

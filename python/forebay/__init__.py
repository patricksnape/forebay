"""forebay: fast, framework-agnostic multimodal data loading for GPU training.

    import forebay
    plan = forebay.Plan(forebay.Dataset("s3://bucket/imagenet.lance"), batch=256, seed=0)
    pipe = forebay.Pipeline(plan).image(size=224).to_torch("cuda:0")
    for step, batch in pipe:            # batch["image"]: uint8 [256, 3, 224, 224] on the GPU
        ...
    state = pipe.state_dict()            # {"step": ...}: exact resume with load_state_dict

Batches are made by native threads and handed over whole; the consumer's CUDA stream waits on each
batch's ready event (no host synchronisation). Without a GPU, `.to_numpy()` (also the default when no
`to_*()` is called) or `.to_torch("cpu")` run the lanes on the CPU: host batches, no CUDA touched.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import weakref
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
import dataclasses
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NotRequired, Protocol, TypeAlias, TypedDict, Unpack, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from forebay import _forebay
from forebay._forebay import __version__
from forebay.options import (Align, AttrKind, PrimeOrder, PrimeStore, BlobFilter, Blobs, Blocks, Codec, Coords, Crop,
                             Decompress, Dist, DType, DTypeArg, Encoder, EraseMode, FindingKind, Fit, Gop, ImageFormat,
                             Interpolation, Jpeg, Lane, Last, Match, MixupMode, Multi, OnError, Option, Reads, Resize,
                             Role, RulePolicy, Runs, Severity, Short, Shuffle, SourceKind, VideoCrop, VideoDecode,
                             VideoOutput, X264Preset, ShuffleSpec, check_option, dtype_of, shuffle_of)
from forebay.capabilities import Capabilities, Gpu, capabilities, gpu_available
from forebay.clips import ClipExtra, Clips, ClipUnits
from forebay._paths import location
from forebay._typing import Array, Batch, I64, JSON, NDArray

if TYPE_CHECKING:
    import torch
    from torch.distributed.device_mesh import DeviceMesh

    from forebay._forebay import CpuPool
    from forebay.annotations import Attributes
    from forebay.arrays import Library
    from forebay.check import CheckReport
    from forebay.explain import Report
    from forebay.plan_view import Ceiling, EstimateKw, PlanView
    from forebay.python_stage import Sample, _Python
    from forebay.spec import UnitAttributes
    from forebay.tradeoffs import Candidate, Tradeoffs, TradeoffRow

#: A device as to_torch takes it: a CUDA index, "cuda" / "cuda:N" / "cpu" or a torch.device.
_DeviceArg: TypeAlias = "int | str | torch.device"
#: The keyword arguments of a lane / planner constructor (see forebay._forebay): built up from the plan, the
#: sampling spec and the tuning, each key checked by the constructor (Any: values of ~60 different types).
_LaneKw: TypeAlias = dict[str, Any]
#: What the pipelined helper threads hand over: (item, the pipeline state to restore or "error", ready event).
_Handoff: TypeAlias = "tuple[object, dict[str, Any] | str | None, torch.cuda.Event | None]"
#: A lane planner (_planner): what the plan view and epoch bounds read.
_Planner: TypeAlias = ("_forebay.RowSource | _forebay.PatchPlanner | _forebay.TensorPlanner | _forebay.VideoPlanner | "
                       "_forebay.AudioPlanner | _forebay.ImagePlanner")
#: A geometric op (.geometric / .augment), and the ops .augment takes in total (in this order: geometric,
#: RandAugment, ColorJitter, RandomGrayscale, RandomGamma, GaussianBlur / BoxBlur, RandomNoise, Normalize,
#: RandomErasing, Occlude).
_GeometricOp: TypeAlias = "RandomScaleCrop | HFlip | VFlip | RandomAffine"
_AugmentOp: TypeAlias = ("RandomScaleCrop | HFlip | VFlip | RandomAffine | RandAugment | ColorJitter | RandomGrayscale | "
                         "RandomGamma | GaussianBlur | BoxBlur | RandomNoise | Normalize | RandomErasing | Occlude")
#: What iterating a pipeline yields: (step, batch). The batch is a Batch, a list of Batches with several devices
#: (to_torch(device=[...])), or what `.python(collate=)` returns (Any: user code).
_Step: TypeAlias = tuple[int, Any]
#: A running pipeline's batches (a generator: closed to release the lanes).
_Gen: TypeAlias = Generator[_Step, None, None]


def VideoDecoder(codec: Codec = Codec.H264, output: VideoOutput = VideoOutput.RGB,
                 size: tuple[int, int] | None = None, device: int = 0) -> _forebay.VideoDecoder:
    """Decode an elementary stream on the GPU with NVDEC.

    Feed it with `feed(bytes)` and `finish()`, which return frames; each frame is consumed once, zero-copy,
    with the array library's `from_dlpack`. The GPU kernels are compiled for this GPU first, as when a
    pipeline is built.

    Args:
        codec: `forebay.Codec.H264` or `forebay.Codec.HEVC`.
        output: `forebay.VideoOutput.RGB` (`H, W, 3`), `RGB_PLANAR` (`3, H, W`) or `NV12`.
        size: `(width, height)` to resize to; `None`: the stream's own size.
        device: CUDA device index.

    Returns:
        The decoder."""
    from forebay.kernels import ensure_compiled

    ensure_compiled(device)
    codec = Codec.of_any(codec, "VideoDecoder(codec=)", (Codec.H264, Codec.HEVC))
    output = VideoOutput.of(output, "VideoDecoder(output=)")
    return _forebay.VideoDecoder(codec.value, output.value, size, device)
from forebay.annotations import Category, Numeric, Tags, annotate, attributes, list_annotations
from forebay import _working  # noqa: E402 (plan working sets)
from forebay import index  # noqa: E402 (forebay.index: indexing data where it is)
from forebay import lance  # noqa: E402 (forebay.lance: Lance datasets indexed in place; pylance on use)
from forebay import writer  # noqa: E402 (forebay.writer: datasets written from values)
from forebay._resume import ResumeState  # noqa: E402
from forebay.priming import Image, prime, prime_for, plan_prime
from forebay.tuning import Tuning, tune
from forebay.gop import Video, choose_gop
from forebay.geometric import HFlip, RandomAffine, RandomScaleCrop, VFlip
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
from forebay.text import CaptionDropout, Choice, Longest, TagDropout, TagShuffle, Tokenizer
from forebay.kinds import Kind, kinds, set_kinds
from forebay.spec import (Balance, Distinct, Homogeneous, Intervals, Mixture, PerBatch, RepeatFactor, Rule, Term, Weight,
                          Windows)

__all__ = ["__version__", "index", "Batch", "ResumeState", "trace", "debug", "Tuning", "tune", "prime", "prime_for", "plan_prime", "Image", "Video", "choose_gop", "Kind", "kinds", "set_kinds", "RandomScaleCrop", "HFlip", "VFlip", "RandomAffine", "Choice", "Longest", "TagShuffle", "TagDropout", "CaptionDropout", "Tokenizer", "ColorJitter", "RandomGrayscale", "RandomGamma", "GaussianBlur", "BoxBlur", "RandomNoise", "Normalize", "RandomErasing", "Occlude", "RandAugment", "Mixup", "Mosaic", "Budget", "short_edge_sizes", "encode_blob", "decode_blob", "Dataset", "Pack", "Plan", "Order", "Window", "capabilities", "gpu_available", "Capabilities", "Gpu", "Pipeline", "source_rows", "row_keys",
           "annotate", "attributes", "list_annotations", "Category", "Numeric", "Tags", "Balance", "Mixture",
           "RepeatFactor", "Weight", "Distinct", "Homogeneous", "PerBatch", "Segments", "UnitTable", "Intervals",
           "Windows", "Clips", "ClipUnits", "ClipExtra", "build_pack",
           "data_parallel", "Rule", "Option", "Shuffle", "Last", "Runs", "Blocks", "RulePolicy", "Multi", "SourceKind", "Crop",
           "Resize", "ImageFormat", "Decompress", "Jpeg", "Interpolation", "Align", "Short", "VideoDecode", "Fit",
           "VideoCrop", "VideoOutput", "OnError", "Blobs", "DType", "Dist", "EraseMode", "MixupMode", "Coords", "Codec",
           "Role", "BlobFilter", "PrimeOrder", "PrimeStore", "Reads", "Gop", "Encoder", "X264Preset", "AttrKind", "Match", "Lane", "FindingKind", "Severity"]


def data_parallel(mesh: DeviceMesh, data: Sequence[str]) -> tuple[int, int]:
    """Return the data-parallel `(size, rank)` of this process in a torch DeviceMesh.

    Both are taken along the named data dimensions: ranks that differ only along other dimensions (tensor,
    pipeline, context) get the same data.

    Args:
        mesh: The `torch.distributed.device_mesh.DeviceMesh`.
        data: Names of the mesh dimensions that shard data.

    Returns:
        `(size, rank)`, to pass as `Plan(rank=)`."""
    size, idx = 1, 0
    coord = mesh.get_coordinate()
    assert coord is not None  # (this rank is in the mesh)
    for i, name in enumerate(mesh.mesh_dim_names or ()):
        if name in data:
            n = mesh.size(i)
            idx, size = idx * n + coord[i], size * n
    return size, idx


def _resolve_fields(pipe: Pipeline) -> dict[str, tuple[NDArray, AttrKind]]:
    """{name: (numpy per-row (per-unit: Intervals / Windows) values, kind)} of the pipeline's fields."""
    attrs = pipe.unit_attributes() or pipe.attributes()
    out: dict[str, tuple[NDArray, AttrKind]] = {}
    for n in pipe._fields:
        if n not in attrs:
            raise ValueError(f"fields: unknown attribute {n!r} (have {sorted(attrs.keys())})")
        if attrs.kinds[n] is AttrKind.TAGS:
            raise ValueError(f"fields: {n!r} is a tags attribute (several values per row); not deliverable yet")
        out[n] = (attrs[n], attrs.kinds[n])
    return out


class PipelineStats(TypedDict, total=False):
    """What the iteration delivered so far, as returned by `Pipeline.stats()` (empty before the first batch).

    Attributes:
        steps: Steps delivered.
        samples: Samples delivered.
        samples_per_s: Delivery rate.
        wait_ms_mean: Mean time the consumer waited for a batch, in ms.
        wait_ms_p99: 99th percentile of that wait, in ms.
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
    """What every lane (and planner-backed row source) offers: its IO summary.

    Counters and facts exist on the
    lanes that keep them (read through _LaneSnapshot)."""

    def io_stats(self) -> str: ...


@runtime_checkable
class _CountingLane(_Lane, Protocol):
    """A lane that keeps counters (every lane but the tensor lane and row sources)."""

    def counters(self) -> dict[str, int]: ...


@runtime_checkable
class _FactsLane(_CountingLane, Protocol):
    """A lane that also reports facts about its data (the video lane)."""

    def facts(self) -> _forebay._VideoFacts: ...


class _Stats(TypedDict):
    """Iteration progress (pipe._state["stats"]): what stats() and explain() read."""

    steps: int
    samples: int
    waits: list[float]
    lanes: list[_Lane]
    t0: float
    last: float
    #: Time and samples at the first batch (planning, lane start-up).
    first: NotRequired[float]
    first_samples: NotRequired[int]
    #: Monotonic ns at the end of the consumer's last step (tracing only).
    step_ns: NotRequired[int]
    #: Failed samples so far (a failure budget is set).
    failures: NotRequired[int]
    #: Per map stage: (host ns, calls).
    map_ns: NotRequired[dict[str, tuple[int, int]]]
    #: Seconds before the first batch (explain's steady-state view).
    startup: NotRequired[float]


class _LaneSnapshot:
    """A finished lane's counters, facts and IO summary (what stats() / explain() read)."""

    _c: dict[str, int]
    _f: _forebay._VideoFacts  # (a video lane's: other lanes keep none)
    _io: str

    def __init__(self, lane: _Lane) -> None:
        if isinstance(lane, _LaneSnapshot):
            self._c, self._f, self._io = lane._c, lane._f, lane._io
            return
        def get(name: str, default: Any) -> Any:  # (a counters / facts / io_stats result)
            return getattr(lane, name)() if hasattr(lane, name) else default

        self._c, self._f, self._io = get("counters", {}), get("facts", {}), get("io_stats", "")

    def counters(self) -> dict[str, int]:
        return dict(self._c)

    def facts(self) -> _forebay._VideoFacts:
        return self._f.copy()

    def io_stats(self) -> str:
        return str(self._io)


def _field_tensors(fields: Mapping[str, tuple[NDArray, AttrKind]], rows: Array, lib: Library) -> Batch:
    """The requested attributes of `rows` as device arrays of the pipeline's library."""
    r = np.asarray(rows.cpu() if hasattr(rows, "cpu") else rows)
    return {n: lib.device(v[r], "float32" if kind is AttrKind.NUMERIC else "int64") for n, (v, kind) in fields.items()}


def _nvcomp_path() -> str | None:
    """The nvCOMP library of the nvidia-libnvcomp wheel, or None if it is not installed."""
    import glob
    import importlib.util
    import os
    import sys

    spec = importlib.util.find_spec("nvidia.libnvcomp")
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
    """The CUDA ordinal of `device` ("cuda:1", "cuda", 1, a torch.device), or None for the CPU (None, "cpu").

    Without
    importing torch (configuring a pipeline does not need it; iterating does)."""
    if device is None or isinstance(device, int):
        return device
    if isinstance(device, str):
        if device == "cpu":
            return None
        if device == "cuda":
            return 0
        if device.startswith("cuda:") and device[5:].isdigit():
            return int(device[5:])
        raise ValueError(f"device: 'cuda', 'cuda:N', 'cpu', an index or a torch.device, got {device!r}")
    if getattr(device, "type", "cuda") == "cpu":  # torch.device
        return None
    return getattr(device, "index", None) or 0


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
        t = _table.read(M.manifest_dir(source.uri.rstrip("/") + "/_forebay", ep) + "/volumes.arrow", ep)
    except FileNotFoundError:
        return 64
    return int(t["frame_kb"][0]) if "frame_kb" in t else 64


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


def build_pack(root: str, out: str, shuffle_seed: int | None = 0) -> int:
    """Pack an ImageFolder tree (one directory per class) into `out`: `images.pack` + `images.idx`.

    Args:
        root: The ImageFolder directory.
        out: Output directory.
        shuffle_seed: Seed of the random order the images are written in; `None`: not shuffled.

    Returns:
        The number of images packed."""
    return _forebay.build_pack(root, out, shuffle_seed)


def _check_local(uri: str, what: str) -> None:
    """Raise FileNotFoundError for a local `uri` that does not exist (remote ones are checked when read)."""
    import os

    if "://" not in uri and not os.path.exists(uri):
        raise FileNotFoundError(f"{what}({uri!r}): no such file or directory")


@dataclass(frozen=True)
class Dataset:
    """A dataset with its forebay manifest (local path or `s3://bucket/prefix`).

    The manifest lives in `_forebay/`. `forebay.index` writes one for data where it is (files, shards, records),
    `forebay.lance.index` for a Lance dataset, and `forebay.writer` and `forebay.prime` write datasets with theirs.

    Images: an image blob column and a `label` column.

    With `kind=forebay.SourceKind.FOLDER`: a plain folder of video files (local or `s3://bucket/prefix/`), no
    ingest step; labels from the first sub-directory. Indexes are built on first touch (ffprobe; S3 objects
    are downloaded whole for it) and cached in `~/.cache/forebay/index`. `pipe.explain()` says what that
    costs and what ingesting would save.

    Args:
        uri: Local path or `s3://bucket/prefix`.
        endpoint: S3 endpoint URL for S3-compatible stores; `None`: AWS.
        region: S3 region.
        kind: `forebay.SourceKind.MANIFEST` or `FOLDER`.

    Raises:
        TypeError: `kind` is not a `SourceKind` of those two (or its string).
        FileNotFoundError: `uri` is a local path that does not exist."""

    uri: str
    endpoint: str | None = None
    region: str = "us-east-1"
    kind: SourceKind = SourceKind.MANIFEST

    def __post_init__(self) -> None:
        SourceKind.of_any(self.kind, "Dataset(kind=)", (SourceKind.MANIFEST, SourceKind.FOLDER))
        object.__setattr__(self, "uri", location(self.uri))
        _check_local(self.uri, "Dataset")

    def manifest_dir(self) -> str:
        """Return the directory of the dataset's current manifest: its newest committed version.

        Each commit writes its manifest into `_forebay/vNNNNNNNN/` and then the root `_forebay/vNNNNNNNN.arrow`
        (only if absent); the newest version is the highest number. Manifests written before versions are in
        `_forebay/` itself. Any Arrow reader opens the tables there (rows.arrow, objects.arrow, ...)."""
        from forebay.tools import _manifest as M

        return M.manifest_dir(self.uri.rstrip("/") + "/_forebay", self.endpoint)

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
    """Explicit units (scenes, events, captions...): video row, start and end seconds per unit.

    Args:
        video: Video row of each unit.
        start: Start of each unit, seconds.
        end: End of each unit, seconds.
        box: Optional crop box per unit (`x0, y0, x1, y1` in source pixels), e.g. a face track's box over the
            unit's span; used by `.video(crop=forebay.VideoCrop.UNITS)`.
        clamp: Optional span `(lo, hi)` per unit, seconds from the video's start: `.video(offsets=)` frames
            outside it repeat its first / last frame and are padded (`batch["frame"]` -1), e.g. a LeRobot
            episode inside a video holding several episodes."""

    video: tuple[int, ...]
    start: tuple[float, ...]
    end: tuple[float, ...]
    box: tuple[tuple[float, float, float, float], ...] | None = None
    clamp: tuple[tuple[float, float], ...] | None = None

    @classmethod
    def chunks(cls, ds: Dataset, frames: int, where: str | None = None) -> UnitTable:
        """Build back-to-back units of `frames` frames covering every frame of every video once.

        For evaluation over whole videos: with `Plan(units=..., shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL)`
        and `.video(frames=frames, whole=True)`, the batches hold every frame of every video exactly once,
        video by video in order; a video's last chunk is shorter, and its missing frames are padding
        (`batch["frame"]` -1). `batch["frame"]` is each frame's index in its video.

        The chunks are cut from each video's frame count and frame rate in the manifest, with boundaries
        half a frame before each chunk's first frame, so timestamps may drift by up to half a frame.

        Args:
            ds: The dataset of videos (indexed with frame counts: `frames` and `fps` columns).
            frames: Frames per chunk.
            where: Videos to cover (a `Plan(where=)` expression over the dataset's attributes); `None`: all.

        Returns:
            The unit table, video by video, chunks in time order.

        Raises:
            ValueError: `frames` is not positive, the manifest has no `frames` / `fps`, or `where` keeps no video."""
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
                  short: int = 224) -> UnitTable:
        """Build test-time multi-view units (mmaction2 `SampleFrames(test_mode)` x `ThreeCrop` / `CenterCrop`).

        Per video: `clips` clips at the centres of equal parts of the frames that leave room for a clip of
        `frames` x `stride` frames, each with `crops` square boxes of the short side (3: first, last, centre
        along the long side, as ThreeCrop after `Resize(-1, short)`; 1: centre). Units run in video order, view
        = `clip * crops + crop`, so `Plan(shuffle=forebay.Shuffle.NONE, batch=k * clips * crops, units=...)` with
        `.video(frames, stride, crop=forebay.VideoCrop.UNITS)` puts each video's views in one batch (`batch["row"]`
        groups them). Clips past a video's end repeat its last frame (mmaction loops).

        Args:
            ds: The dataset (or pack) of videos.
            clips: Clips per video.
            crops: Boxes per clip: 3 (ThreeCrop) or 1 (centre).
            frames: Frames per clip.
            stride: Source-frame stride within a clip.
            short: Short side the boxes are measured at (`Resize(-1, short)`).

        Returns:
            The unit table, with boxes.

        Raises:
            ValueError: `crops` is not 1 or 3."""
        if crops not in (1, 3):
            raise ValueError("multiview: crops 1 (centre) or 3 (ThreeCrop)")
        a = Pipeline(Plan(ds, batch=1)).video().attributes().values
        vid: list[int] = []
        st: list[float] = []
        en: list[float] = []
        box: list[tuple[float, float, float, float]] = []
        ori = frames * stride
        for v, (n, fps, w, h) in enumerate(zip(a["frames"], a["fps"], a["width"], a["height"])):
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
    """`Plan.order`: each epoch's units given explicitly, in delivery order, instead of a shuffle and weights.

    `source` is a fixed sequence (the same every epoch) or a function `source(epoch, rng, attrs)` returning
    the epoch's sequence. Entries are rows (or, on a plan with `units=`, unit ids: indexes into the
    `UnitTable`, or the units of `Intervals` / `Windows`); repeats and omissions are allowed. The rest of
    the plan applies unchanged: steps of `batch` entries, `rank` slices, `last`, resume, `plan_view`.

    The function must depend only on its arguments: every data-parallel rank calls it on its own, a
    resumed run calls it again, and lanes call it ahead of the epoch. `rng` is a NumPy generator seeded by
    `(Plan.seed, epoch)`; `attrs` are the planned units' attributes (`Pipeline.attributes()`, or per unit:
    `Pipeline.unit_attributes()`, and for a `UnitTable` each unit's video's attributes with the table's
    `row` / `start` / `end`).

    Args:
        source: The sequence, or the function giving each epoch's.
        keys: Entries are row keys (the `source` path, or `id`, of each row: [`row_keys`][forebay.row_keys])
            instead of rows; see `from_keys`.

    Examples:
        A curriculum, easy rows first, harder ones added each epoch:

            def curriculum(epoch, rng, attrs):
                d = attrs["difficulty"]
                return rng.permutation(np.flatnonzero(d <= np.quantile(d, min(1, 0.3 + 0.1 * epoch))))

            forebay.Plan(ds, batch=256, order=forebay.Order(curriculum))"""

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


@dataclass(frozen=True)
class Plan:
    """What each step contains: `batch` items per step in a seeded order.

    Args:
        source: The [`Dataset`][forebay.Dataset] or [`Pack`][forebay.Pack].
        batch: The global batch size; each rank reads a contiguous `batch // size` slice of every step.
        seed: Seed of the order and of every draw.
        shuffle: `forebay.Shuffle.GLOBAL` (every item anywhere), `forebay.Shuffle.NONE` (storage order every epoch:
            evaluation), `forebay.Runs(k)` (each batch is `batch / k` runs of `k` adjacent items: one read per
            run, for object stores), or `forebay.Blocks(b, w)` (blocks of `b` items mixed in windows of `w`).
        rank: `(data-parallel size, this rank)`. The sequence of global batches does not depend on size.
        units: What an epoch is made of (video): one unit per video (`None`), `Segments(len)`, a `UnitTable`,
            or units from annotations: `Intervals(set)` or `Windows(seconds, stride, within=set)`. With the
            latter, `where` / `weights` / `rule` / `fields` are over units (a unit has its video's attributes
            plus its interval's columns and `seconds`).
        weights: Expected repeats per epoch of each video (fractional allowed: 0.5 = every other epoch on
            average, 3 = three clips per epoch); every unit of a video gets the video's weight. Images (with
            `window`): expected uses per row. May also be spec terms (`Balance`, `Mixture`, `RepeatFactor`,
            `Weight`; multiply them).
        window: Window plan (images): read blocks of storage-adjacent rows into a resident pool and compose
            batches from it, reusing a read up to `reuse` times (see [`Window`][forebay.Window]). `None`: the
            classic plan.
        rule: Batch rule (window plans): `Distinct()`, `Homogeneous()` or `PerBatch(k=K)` over the rows'
            labels (attr `None`) or over any attribute; its policy (`forebay.RulePolicy`) says what to do with
            uses a window cannot place. `None`: no rule.
        where: Sampling spec over attributes (annotations and the dataset's own columns; see
            `forebay.spec`): rows to keep, e.g. `"split == 'train' and quality > 0.3"`.
        rows: The dataset rows to use, selected elsewhere: row numbers, or a table with a `_row` column (an Arrow
            table or a mapping of columns, as a Trino, Spark or `Dataset.sql` query returns it). Combined with
            `where`. The compiled selection and weights (the plan's working set) are cached per plan and dataset
            version in `~/.cache/forebay/working`, so later runs skip loading the attributes.
        epoch_size: Uses per epoch (with `weights`: their total is scaled to it); `None`: the rows kept, or what
            the weights say.
        last: An epoch's last step when the epoch's uses are not a multiple of `batch`: `forebay.Last.WRAP` (every
            batch full, the step carries on into the next epoch), `forebay.Last.DROP` (skip it) or `forebay.Last.PARTIAL`
            (a smaller last batch: every item exactly once, for evaluation).
        order: Each epoch's units given explicitly ([`forebay.Order`][forebay.Order]), instead of `shuffle` and
            `weights` / `where` / `epoch_size`; not with window plans, rules or `Segments`.

    Raises:
        TypeError: `shuffle`, `rule`, `last` or `order` is not of its type.
        ValueError: `rank` is not `(size, r)` with `0 <= r < size`, `batch` is not positive, `epoch_size`
            is not positive, or `order` is combined with what it replaces."""

    source: Dataset | Pack
    batch: int = 256
    seed: int = 0
    shuffle: "Shuffle | Runs | Blocks" = Shuffle.GLOBAL
    rank: tuple[int, int] = (1, 0)
    units: "Segments | UnitTable | Intervals | Windows | None" = None
    weights: "Sequence[float] | Term | None" = None
    window: "Window | None" = None
    rule: "Rule | None" = None
    where: str | None = None
    rows: Any = None
    epoch_size: float | None = None
    last: Last = Last.WRAP
    order: Order | None = None

    def __post_init__(self) -> None:
        from forebay.spec import Rule

        shuffle_of(self.shuffle)
        check_option(self.rule, (Rule, type(None)), "Plan(rule=)")
        check_option(self.last, (Last,), "Plan(last=)")
        if self.batch < 1:
            raise ValueError(f"Plan(batch={self.batch}): the batch must be positive")
        size, r = self.rank
        if size < 1 or not 0 <= r < size:
            raise ValueError(f"Plan(rank=({size}, {r})): rank r of size must satisfy 0 <= r < size")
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
        """Pickle a plan (format version 1): its fields, the dataset by location (no credentials).

        Raises:
            TypeError: The plan's `Order` is a Python function: forebay does not serialize Python functions."""
        if self.order is not None and callable(self.order.source):
            raise TypeError("forebay does not serialize Python functions: this Plan's Order is a function "
                            f"({getattr(self.order.source, '__qualname__', self.order.source)!r}); build the plan "
                            "again with the function instead of pickling it")
        return {"version": 1, "fields": {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Unpickle a plan written by `__getstate__`.

        Raises:
            ValueError: The pickle is from an unknown format version."""
        if state.get("version") != 1:
            raise ValueError(f"forebay.Plan: unknown pickle format version {state.get('version')!r}")
        for name, value in state["fields"].items():
            object.__setattr__(self, name, value)

    @property
    def local_batch(self) -> int:
        """This rank's batch: `batch // size`.

        Raises:
            ValueError: `batch` is not divisible by the data-parallel size.
        """
        size = self.rank[0]
        if self.batch % size:
            raise ValueError(f"global batch {self.batch} is not divisible by data-parallel size {size}")
        return self.batch // size


_NARROWABLE = tuple(getattr(_forebay, c) for c in ("GpuTensor", "HostTensor") if hasattr(_forebay, c))


def _narrow(b: dict[str, Any], n: int, local: int) -> dict[str, Any]:
    """`b` with every per-item value (leading dimension `local`) cut to its first `n` items (views)."""
    out: dict[str, Any] = {}
    for k, v in b.items():
        if isinstance(v, dict):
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
class Window:
    """Window plan settings: blocks of about `block_mb` of storage-adjacent rows are read whole into a pool.

    A window is up to `pool_mb` of compressed blocks; batches are composed from the rows of the current window,
    and each read can serve a row up to `reuse` times, so oversampling costs reuse instead of reads.
    Deterministic: `plan_view()` shows every batch. The lane holds the previous, current and two prefetching
    windows: its host memory is [`memory_mb`][forebay.Window.memory_mb], about four pools.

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
class _Image:
    size: tuple[int, int] = (224, 224)
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    flip: bool = True
    dct_scaling: bool = True
    resize: Resize = Resize.AUTO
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


@dataclass(frozen=True)
class Budget:
    """Budget batching (Lhotse DynamicBucketingSampler / NeMo) for audio clips.

    Each batch holds as many clips of one duration bucket as fit in `seconds`. Batch sizes vary per step and rank (each rank takes its own batch of a step); deterministic and
    resumable like every plan. At most `Plan.batch` clips per rank. Pass it as `Pipeline.audio(budget=)`.

    Args:
        seconds: The budget per batch: padded (default, Lhotse's TimeConstraint) clips x the longest clip's
            seconds, else the summed seconds.
        quadratic: With `quadratic` q a clip of d seconds counts `d + d^2 / q`.
        bucket_seconds: One budget per bucket instead of `seconds`.
        flush_epochs: An epoch's leftover queues become partial batches (kohya sd-scripts) instead of
            waiting for their bucket to fill.
        padded: `True`: padded cost (clips x longest clip); `False`: the summed seconds."""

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
    size: tuple[int, int] = (224, 224)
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

@dataclass(frozen=True)
class Pipeline:
    """How batches are produced. Build with `.image(...)` and `.to_torch(...)`, then iterate.

    Every builder method returns a new pipeline; iterating yields `(step, batch)`. The lanes are
    [`image`][forebay.Pipeline.image], [`video`][forebay.Pipeline.video], [`audio`][forebay.Pipeline.audio],
    [`patches`][forebay.Pipeline.patches], [`tensor`][forebay.Pipeline.tensor] and
    [`python`][forebay.Pipeline.python]; the stages (run as `.map` stages) are
    [`geometric`][forebay.Pipeline.geometric], [`augment`][forebay.Pipeline.augment],
    [`mosaic`][forebay.Pipeline.mosaic], [`mixup`][forebay.Pipeline.mixup],
    [`kernel`][forebay.Pipeline.kernel], [`heatmaps`][forebay.Pipeline.heatmaps],
    [`text`][forebay.Pipeline.text], [`offsets`][forebay.Pipeline.offsets] and
    [`map`][forebay.Pipeline.map]; the outputs are [`to_torch`][forebay.Pipeline.to_torch],
    [`to_jax`][forebay.Pipeline.to_jax], [`to_dlpack`][forebay.Pipeline.to_dlpack] and
    [`to_numpy`][forebay.Pipeline.to_numpy].

    Args:
        plan: What each step contains."""

    plan: Plan
    _image: _Image | None = None
    _video: _Video | None = None
    #: Further video columns (cameras) over the same plan: .video(column=...) again.
    _more_videos: tuple[_Video, ...] = ()
    _audio: _Audio | None = None
    #: .tensor() columns: (name, dtype, shape, ragged).
    _tensors: tuple[tuple[str, DType, list[int], bool], ...] = ()
    _patches: _Patches | None = None
    _python: _Python | None = None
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
    _prime_plan: tuple[Window | None, TradeoffRow, dict[str, float]] | None = None
    #: Batches gathered and mapped ahead on helper threads (0: inline, on the consumer's thread).
    _prefetch: int | None = None
    #: Resume point (configuration: set by load_state_dict / iter(start_step), kept by derived
    #: pipelines): the first step, and the position in this rank's item stream it starts at (None:
    #: step x batch; differs once unreadable items were skipped).
    _start_step: int = 0
    _start_position: int | None = None
    _devices: tuple[int, ...] = ()
    #: The .map stages (batch -> batch): fn, Augment, Geometric, Text, ...
    _maps: tuple[Callable[[Batch], Batch], ...] = ()
    _fields: tuple[str, ...] = ()
    _map_overlap: bool = True
    _max_failures: int | None = None
    _max_failure_rate: float | None = None
    #: Run-time state: iteration progress (step, position, stats) and caches derived from this
    #: configuration (planner, buckets, units). Not an init field, so every pipeline a builder method
    #: derives (dataclasses.replace) starts with its own: it neither resumes at the parent's progress
    #: nor reuses caches of another configuration.
    #: (Any: stats, the planner, caches of attributes / buckets / units: keys of different types.)
    _state: dict[str, Any] = field(default_factory=dict, init=False, compare=False, repr=False)

    def image(self, size: int | tuple[int, int] = 224, crop: Crop = Crop.RANDOM_RESIZED,
              scale: tuple[float, float] = (0.08, 1.0), ratio: tuple[float, float] = (3 / 4, 4 / 3),
              flip: bool = True, dct_scaling: bool = True,
              resize: Resize = Resize.AUTO, clips: Clips | None = None,
              format: ImageFormat = ImageFormat.AUTO, decompress: Decompress = Decompress.AUTO,
              crop_resize: int | Sequence[int] | None = None,
              letterbox: bool = False, buckets: Sequence[Sequence[int]] | None = None,
              bucket_of: Sequence[int] | NDArray | str | None = None, column: str = "image",
              jpeg: Jpeg = Jpeg.CPU, jpeg_share: float = 0.25, short_edge: int | Sequence[int] | None = None,
              max_size: int = 1333,
              size_divisibility: int = 32, interpolation: Interpolation = Interpolation.BILINEAR) -> Pipeline:
        """Decode images (JPEG / PNG / FBZC) on the CPU or GPU, crop and resize them, and deliver `batch["image"]`.

        Calling `.image()` again with another `column` adds a second image lane over the same plan (e.g. a frame
        pair): each lane decodes its column and the batch holds both.

        Args:
            size: Output size `(H, W)`, or one int for a square. With `crop=forebay.Crop.SHORT_EDGE` the buffers are
                the largest canvas (`max_size` rounded up to `size_divisibility`) and `size` is ignored.
            crop: How each image is cropped (`forebay.Crop`):

                - `SHORT_EDGE`: detection, detectron2 `ResizeShortestEdge(short_edge, max_size, "choice")` +
                  `ImageList` padding: the short side is resized to one of `short_edge` (drawn per image), the
                  long side capped at `max_size`, placed top-left on a batch canvas of the batch's largest
                  resized size rounded up to `size_divisibility` (window plans; other plans use the largest
                  possible canvas), zeros elsewhere, flip with `flip`. `batch["image_size"]` `[B, 2]` is the
                  `(h, w)` of each image. Needs `width` / `height` attributes.
                - `COVER`: scaled to cover the output, centre crop, flip with `flip` (kohya sd-scripts'
                  aspect-bucket resize + trim, per bucket).
                - `RANDOM_RESIZED`: training: `RandomResizedCrop(scale, ratio)` + flip.
                - `CENTER`: evaluation: resize, then a centre crop of `size`; see `crop_resize`.
                - `NONE`: the whole image squashed to `size`; see `letterbox`.
            scale: `RandomResizedCrop` area range, as a fraction of the image.
            ratio: `RandomResizedCrop` aspect-ratio range.
            flip: Random horizontal flip (where the `crop` mode says so).
            dct_scaling: `True`: the CPU JPEG decode uses DCT downscaling when the crop is much larger than the
                output; `False`: always full-resolution decode.
            resize: Where images are resized (`forebay.Resize`): `GPU` (decode threads only decode the crop; a kernel
                resizes on the lane stream), `CPU` (decode threads also resize, flip and lay out; the GPU only
                receives a copy) or `AUTO` (`GPU` on a CUDA device, `CPU` when the pipeline runs on the CPU:
                `to_numpy()`, `to_torch("cpu")`). On the CPU only `CPU` / `AUTO` apply: `GPU` raises there.
            clips: A `forebay.Clips`: video frames stored as JPEG rows in order, read as T-frame clips over
                `forebay.ClipUnits` (first row, rows, box per unit). The plan's items are then units; each becomes T
                consecutive rows at a random start (or fixed windows: `Clips(window_stride=)`), cropped around
                the unit's box (only the box is decoded). `batch["image"]` is `uint8 [B, T, 3, H, W]`;
                `batch["row"]`, `batch["crop"]` are `[B, T(, 4)]`. `Clips(extra=forebay.ClipExtra(blob, dtype, shape,
                codec))` delivers that column of each clip's first row as `batch[blob]` `[B, *shape]` (e.g.
                optical flow with `frames=2`). PNG rows decode whole (lossless sources); size the pinned staging for
                full frames (`forebay.tuning.Image(staging_mb=)`). `None`: plain images.
            format: `forebay.ImageFormat.AUTO` (each image is JPEG or PNG, detected per image) or `FBZC` (every image
                is an FBZC blob written with [`encode_blob`][forebay.encode_blob]: exact like PNG, smaller, and
                decodable on the GPU).
            decompress: Where FBZC images and FBZC clip extras decompress (`forebay.Decompress`): `GPU` (nvCOMP; the
                decode threads only copy compressed chunks, PCIe carries compressed bytes; needs
                `pip install nvidia-libnvcomp-cu13` or `-cu12`), `CPU`, or `AUTO` (GPU when nvCOMP is installed).
            crop_resize: With `crop=forebay.Crop.CENTER`: an int, the short side, aspect kept (torchvision
                `Resize(n)` + `CenterCrop`; default `size * 8 / 7`); or `(h, w)` to squash to first. With
                `forebay.Crop.SHORT_EDGE` it is not used.
            letterbox: `True`: fit inside the output instead of squashing, aspect kept, with black bars (FFmpeg
                `scale force_original_aspect_ratio=decrease` + `pad`, which SPDL's `load_image_batch` uses: its
                ImageNet example is `crop=forebay.Crop.CENTER, crop_resize=(256, 256), letterbox=True`). With
                `buckets` the crop applies per bucket: aspect-preserving padded inputs (detection).
            buckets: Variable-size batches: a list of `(h, w)` output shapes. Each image goes to the bucket
                nearest its aspect ratio (from the dataset's `width` / `height` attributes, or `bucket_of`) and
                every batch is one bucket (a window plan with a strict `Homogeneous` rule); `batch["image"]` is
                `[B, 3, h, w]` of that bucket. The crop applies per bucket.
            bucket_of: A bucket index per row, or an attribute name, in place of the aspect-ratio choice.
            column: The blob column holding the images (batch key = the column name).
            jpeg: JPEG decoder (`forebay.Jpeg`):

                - `CPU`: the decode threads decode only the crop's region, DCT-scaled toward the output size.
                - `GPU`: nvJPEG: the decode threads run the Huffman decode, the GPU the IDCT of the whole image
                  and libjpeg-turbo's chroma upsampling / colour conversion, and the kernel cuts the crop as for
                  PNG. Pixels are within the IDCT's rounding of the CPU decoder's, at most 3 levels. CMYK and
                  images nvJPEG cannot decode fall back to the CPU. Needs libnvjpeg from the CUDA toolkit or
                  `pip install nvidia-nvjpeg-cu13`; needs `resize=forebay.Resize.GPU`.
                - `HARDWARE`: a fixed `jpeg_share` of the items (chosen by a hash of their stream position, so
                  every image always takes the same path and batches are exactly reproducible) is decoded by
                  batched nvJPEG workers (the GPU's hardware JPEG engine on A100 / A30 / H100 / L4-class GPUs,
                  nvJPEG's GPU-hybrid batched decode on others; `explain` says which) as GPU decodes (whole
                  image, the kernel cuts the crop); the rest by the CPU threads as `CPU`. Progressive, 4:1:0 /
                  4:1:1 and 12-bit JPEGs routed to the engine are decoded on the CPU. Speed knobs (`forebay.tune`
                  sweeps them): `forebay.tuning.Image(hw_jpeg_batch=, hw_jpeg_workers=)`. Needs `resize=forebay.Resize.GPU`.
            jpeg_share: With `jpeg=forebay.Jpeg.HARDWARE`: the fraction of items the JPEG engine decodes, in
                `[0, 1]`. Part of the spec (it decides which decoder an image gets, so it changes pixels within
                IDCT rounding / resampling): fixed, not tuned; `explain` reports how busy each side is.
            short_edge: With `crop=forebay.Crop.SHORT_EDGE`: the short side length, or 1-16 lengths one of which is
                drawn per image.
            max_size: With `SHORT_EDGE`: cap of the long side.
            size_divisibility: With `SHORT_EDGE`: the batch canvas is rounded up to a multiple of this.
            interpolation: `forebay.Interpolation.BILINEAR` (forebay's footprint-averaged bilinear), `BICUBIC`
                (PIL / torchvision antialiased bicubic: OpenCLIP's and torchvision's default) or `AREA` (OpenCV's
                INTER_AREA, as forebay.prime downscales).

        Returns:
            The pipeline with the image lane.

        Raises:
            TypeError: `clips` is not a `forebay.Clips`, or an option is a string that is not one of its values.
            ValueError: `jpeg_share` is outside `[0, 1]`; `jpeg` is not `CPU` with `resize=forebay.Resize.CPU`;
                `SHORT_EDGE` without 1-16 `short_edge` values."""
        crop = Crop.of(crop, "Pipeline.image(crop=)")
        resize = Resize.of(resize, "Pipeline.image(resize=)")
        format = ImageFormat.of(format, "Pipeline.image(format=)")
        decompress = Decompress.of(decompress, "Pipeline.image(decompress=)")
        jpeg = Jpeg.of(jpeg, "Pipeline.image(jpeg=)")
        interpolation = Interpolation.of(interpolation, "Pipeline.image(interpolation=)")
        if not 0.0 <= jpeg_share <= 1.0:
            raise ValueError("jpeg_share: a fraction in [0, 1]")
        if jpeg is not Jpeg.CPU and resize is Resize.CPU:
            raise ValueError(f"jpeg={jpeg!r} needs resize=forebay.Resize.GPU")
        if crop is Crop.SHORT_EDGE:
            se = (short_edge,) if isinstance(short_edge, int) else tuple(short_edge or ())
            if not se or len(se) > 16:
                raise ValueError("short_edge: 1-16 short side lengths")
            m = -(-int(max_size) // int(size_divisibility)) * int(size_divisibility)
            size = (m, m)  # the largest canvas (buffers); each batch's canvas is computed per step
            crop_wire: tuple[int, ...] | None = tuple(int(x) for x in se) + (int(max_size), int(size_divisibility))
        elif crop_resize is not None:
            crop_wire = (int(crop_resize),) if isinstance(crop_resize, int) else tuple(int(x) for x in crop_resize)
        else:
            crop_wire = None
        hw = (size, size) if isinstance(size, int) else (size[0], size[1])
        if clips is not None:
            if not isinstance(clips, Clips):
                raise TypeError(f"Pipeline.image(clips=): expected forebay.Clips (got {type(clips).__name__})")
            clips = clips.windowed()
        spec = _Image(hw, (scale[0], scale[1]), (ratio[0], ratio[1]), flip, dct_scaling, resize, clips,
                      format, decompress, crop, crop_wire, bool(letterbox),
                      None if buckets is None else tuple((int(h), int(w)) for h, w in buckets),
                      bucket_of, column, jpeg, interpolation, float(jpeg_share))
        if self._image is not None and self._image.column != column:
            if any(m.column == column for m in self._more_images):
                return replace(self, _more_images=tuple(spec if m.column == column else m for m in self._more_images))
            return replace(self, _more_images=self._more_images + (spec,))
        return replace(self, _image=spec)

    def video(self, frames: int = 16, stride: int | None = None, fps: float | None = None,
              size: int | tuple[int, int] | list[tuple[int, int] | tuple[int, int, int]] = 224,
              align: Align = Align.RANDOM, short: Short = Short.PAD,
              buckets: Sequence[int] | None = None, manifest: str | None = None,
              decode: VideoDecode = VideoDecode.AUTO,
              crop: VideoCrop | Sequence[Sequence[float]] | None = None,
              crop_jitter: tuple[float, float] = (0.0, 0.0), offsets: Sequence[float] | None = None,
              spread: float | None = None, whole: bool = False, fit: Fit = Fit.SQUASH,
              pad: int | float | Sequence[int] | None = None, column: str = "media") -> Pipeline:
        """Decode video clips with NVDEC (or the CPU) and deliver `batch["video"]`.

        Clips of `frames` frames: every `stride`th source frame (default 1), or at `fps` frames per second
        whatever the source rate (`frames=4k+1` for Wan-style VAEs is just `frames=81`), or at `offsets`
        (seconds from an anchor time, LeRobot `delta_timestamps` style: `frames = len(offsets)`; frames past
        either end of the video repeat its first / last frame and have `batch["frame"]` -1), or spread over
        `spread` seconds from the clip start (the window's n source frames picked as `torch.linspace(0, n - 1,
        frames).long()`, the last repeated when `n < frames`: SPDL's video classification sampling), or with
        `whole` every frame of the unit from its start, in display order, up to `frames` (the rest repeat the
        last frame with `batch["frame"]` -1: whole-video decode in a fixed-shape batch). Calling `.video()`
        again with another `column` adds a video lane (another camera) over the same plan: same units, starts
        and draws. Batches: `{"video": uint8 [B, T, 3, H, W], "label", "row", "start", "bucket", ...}`.

        Args:
            frames: Frames per clip.
            stride: Source-frame stride; `None`: 1 (or see `fps`).
            fps: Frames per second to sample at, whatever the source rate. Not with `stride`.
            size: `(H, W)` (an int: square), or a list of `(H, W)` / `(frames, H, W)` shapes: bucketed batching,
                each video goes to the shape nearest its aspect ratio (or `buckets`: one bucket index per video)
                and every batch holds one shape. Frames are resized to it on the GPU (on the CPU path: by the
                decode threads).
            align: `forebay.Align.RANDOM` (start anywhere; decoding starts at the preceding keyframe) or `KEYFRAME`
                (start on a keyframe, uniformly over keyframes that leave room: no wasted decode, starts on the
                GOP grid).
            short: Videos shorter than the clip: padded with their last frame (`forebay.Short.PAD`) or skipped
                (`SKIP`: the batch is filled from the next items).
            buckets: One bucket index per video, with a list `size`.
            manifest: Manifest directory; `None`: `<uri>/_forebay`.
            decode: `forebay.VideoDecode.NVDEC` (GPU decoder engine; sessions: `forebay.tuning.Video(sessions=)`),
                `CPU` (libavcodec / dav1d threads: `forebay.tuning.Video(cpu_decoders=)`), `HYBRID` (both take clips from one queue) or `AUTO` (the default: `HYBRID` on a CUDA
                device, `CPU` when the pipeline runs on the CPU). On a CUDA device colour conversion and resize run
                on the GPU in every mode, so batches are byte-identical whichever decoder made them; on the CPU
                (`to_numpy()`, `to_torch("cpu")`) the decode threads convert and resize too (the GPU's maths: within
                a level of its output), and `NVDEC` / `HYBRID` raise.
            crop: `None` (whole frame), a box `(x0, y0, x1, y1)` per video in source pixels, or
                `forebay.VideoCrop.UNITS` (the `UnitTable`'s boxes): that region, expanded to the output aspect ratio
                and jittered by `crop_jitter` from the planner's keys, is cropped and resized in the
                colour-conversion pass. `batch["crop"]` `[B, 4]` (x, y, w, h) and `batch["frame"]` `[B, T]` (each
                output frame's frame number) map per-frame labels into the output.
            crop_jitter: `(relative size, relative shift)` of the jitter applied to `crop` boxes.
            offsets: Seconds from the anchor time of each frame; `frames = len(offsets)`.
            spread: Seconds from the clip start to spread the frames over.
            whole: Every frame of the unit from its start, up to `frames`.
            fit: How a whole frame maps to `size`: `forebay.Fit.SQUASH` (stretched) or `CONTAIN` (aspect kept,
                centred, the rest padding: letterbox / pillarbox; SPDL's CPU path).
            pad: What samples outside the frame become: `None`: the nearest edge pixel; a grey value or
                `(r, g, b)` (0-255): that colour, for `CONTAIN` (default black) and for crop boxes reaching past
                the frame.
            column: The media column (batch key `video` for the default).

        Returns:
            The pipeline with the video lane.

        Raises:
            ValueError: Both `stride` and `fps`; `pad` out of range; several video columns with `buckets`."""
        fit = Fit.of(fit, "Pipeline.video(fit=)")
        align = Align.of(align, "Pipeline.video(align=)")
        short = Short.of(short, "Pipeline.video(short=)")
        decode = VideoDecode.of(decode, "Pipeline.video(decode=)")
        if crop is not None and not isinstance(crop, (list, tuple)):
            crop = VideoCrop.of(crop, "Pipeline.video(crop=)")
        if pad is None and fit is Fit.CONTAIN:
            pad = 0
        pad_rgb: tuple[int, int, int] | None = None
        if pad is not None:
            padv = (int(pad),) * 3 if isinstance(pad, (int, float)) else tuple(int(x) for x in pad)
            if len(padv) != 3 or not all(0 <= x <= 255 for x in padv):
                raise ValueError("pad: a value 0-255 or (r, g, b)")
            pad_rgb = (padv[0], padv[1], padv[2])
        if stride is not None and fps is not None:
            raise ValueError("give stride or fps, not both")
        shapes: tuple[tuple[int, int, int], ...] | None = None
        if isinstance(size, list):
            shapes = tuple((frames, s[0], s[1]) if len(s) == 2 else (s[0], s[1], s[2]) for s in size)
            hw = (shapes[0][1], shapes[0][2])
        else:
            hw = (size, size) if isinstance(size, int) else (size[0], size[1])
        spec = _Video(frames, stride, fps, hw, manifest,
                      align=align, short=short, decode=decode,
                      crop=crop, crop_jitter=(crop_jitter[0], crop_jitter[1]), fit=fit, pad=pad_rgb,
                      offsets=None if offsets is None else tuple(float(x) for x in offsets),
                      spread=None if spread is None else float(spread), whole=bool(whole),
                      buckets=shapes,
                      sample_buckets=None if buckets is None else tuple(buckets), column=column)
        if self._video is not None and self._video.column != column:
            # Another camera: its own video lane over the same plan (same units, starts and draws).
            if spec.buckets or self._video.buckets:
                raise ValueError("several video columns cannot use buckets")
            others = tuple(m for m in self._more_videos if m.column != column)
            return replace(self, _more_videos=others + (spec,))
        return replace(self, _video=spec)

    def audio(self, rate: int = 16000, mono: bool = True, seconds: float | None = None,
              max_seconds: float = 30.0, buckets: Sequence[float] | None = None, blob: str = "audio",
              budget: "Budget | None" = None) -> Pipeline:
        """Deliver audio: for each video clip after `.video(...)`, or an audio dataset without it.

        After `.video(...)`: audio for each video clip (the clip's window from its start, sample-accurate):
        `batch["audio"]` `float32 [B, C, S]`; `seconds` defaults to `frames / fps`.

        Without `.video`: an audio dataset (one audio file per row in blob column `blob`: FLAC, MP3, Ogg, ...;
        ASR utterances, sound events). Each clip is decoded on the CPU, downmixed (mono) and resampled to
        `rate`, then `batch["audio"]` `float32 [B, T]` (mono) or `[B, 2, T]` holds the clips zero-padded to the
        batch's longest, `batch["length"]` `int64 [B]` their sample counts.

        Args:
            rate: Sample rate in Hz.
            mono: Downmix to one channel; `False`: two.
            seconds: Without video: a random window of exactly that long per clip instead (shorter clips
                padded); `None`: whole clips. After video: the window length, default `frames / fps`.
            max_seconds: Without video: longer clips are cut to this.
            buckets: Without video: duration edges in seconds (needs a `duration` column), e.g. `(4, 8, 12, 16)`:
                every batch holds clips of one duration range, which cuts the padding; resume stays exact.
            blob: Without video: the blob column of the audio files.
            budget: Without video: a [`Budget`][forebay.Budget] for batches of varying size.

        Returns:
            The pipeline with the audio lane (or the audio added to the video lane)."""
        if self._video is not None:
            return replace(self, _video=replace(self._video, audio_rate=rate, audio_channels=1 if mono else 2,
                                                audio_seconds=seconds))
        return replace(self, _audio=_Audio(rate, 1 if mono else 2, max_seconds, seconds,
                                           None if buckets is None else tuple(float(b) for b in buckets), blob,
                                           budget))

    def patches(self, size: int | tuple[int, int, int] = (96, 96, 96), samples: int = 4, pos: float = 1.0,
                neg: float = 1.0, ratios: Sequence[float] | None = None, pad_value: float = 0.0,
                intensity: Sequence[float] | None = None, decompress: Decompress = Decompress.AUTO) -> Pipeline:
        """Sample 3D patches from a volume dataset (`forebay.tools.ingest_volumes`), MONAI `RandCropByPosNegLabel` style.

        Each volume gives `samples` patches per epoch (weights scale that); a patch is centred on a foreground
        voxel (any label > 0) with odds `pos : neg`, else on a background voxel, and shifted to lie inside the
        volume (volumes smaller than `size` are padded with `pad_value`, stored units). Centres are drawn when
        planning: `plan_view()` lists every patch (row, class, centre, start) before a byte is read.

        `batch["image"]`: `[B, C, D, H, W]` in the stored dtype, or float32 scaled by `intensity`;
        `batch["label"]`: `[B, 1, D, H, W]` uint8; `batch["row"]`, `["class"]`, `["centre"]`, `["start"]` per
        patch. With `Plan(window=Window(reuse=samples))` a volume is read whole once and serves all its patches.

        Args:
            size: Patch size `(D, H, W)`, or one int for a cube.
            samples: Patches per volume per epoch.
            pos: Odds of a foreground-centred patch.
            neg: Odds of a background-centred patch.
            ratios: Picks the centre's class instead (`RandCropByLabelClasses`): one weight per class, index 0 =
                background, then label values 1..K.
            pad_value: Fill for volumes smaller than `size`.
            intensity: `(a_min, a_max, b_min, b_max[, clip=True])` as MONAI `ScaleIntensityRange`; the image is
                then float32. `None`: the stored dtype.
            decompress: `forebay.Decompress.CPU` (workers decompress chunks and assemble patches), `GPU` (nvCOMP
                decompresses every chunk of a batch in one call and a gather kernel assembles the patches; the
                workers only copy compressed chunks; needs nvidia-libnvcomp) or `AUTO`: GPU when nvCOMP is
                installed and the volumes were ingested with frames <= 16 KiB (ingest_volumes `frame_kb`,
                recorded in `_forebay/volumes.json`; spleen, 2060S: 8 KiB frames GPU 1,106-1,721 vs CPU ~550
                patches/s at a third of the CPU; 64 KiB frames GPU slower at batch 2). On the CPU (`to_numpy()`,
                no `to_*()` call) `AUTO` is `CPU` and `GPU` raises; the patches are then the batch arrays
                themselves (NumPy, zero-copy).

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
        return replace(self, _patches=_Patches((sz[0], sz[1], sz[2]), int(samples), float(pos), float(neg),
                                               None if ratios is None else tuple(float(r) for r in ratios),
                                               float(pad_value), None if intensity is None else tuple(intensity),
                                               decompress))

    def python(self, fn: Callable[[Sample], Any], columns: Sequence[str] | None = None,
               collate: Callable[[list[Any]], Any] | None = None, device: _DeviceArg | None = None,
               on_error: OnError = OnError.RAISE, blobs: Blobs = Blobs.VIEW) -> Pipeline:
        """Run per-sample Python code on forebay's plan and IO (see `forebay.python_stage`).

        forebay plans every step (shuffle, where / weights / rules, window plans, ranks, resume, `plan_view`),
        reads each planned row's `columns` ahead, and calls `fn(sample)` on a pool of threads
        (`forebay.tuning.Python(threads=, lookahead=)`); results are
        collated in plan order and moved to `device` when given. `sample` has: row, position, epoch, copy, seed
        + rng (deterministic per use), the column bytes, `.fields(...)` attributes, and `read(rows, columns)`
        for extra rows.

        Args:
            fn: Called with each sample.
            columns: Blob columns to read; `None`: all.
            collate: Collates the results of a batch in plan order; `None`: stack arrays per key.
            device: Where to move the collated batch (e.g. `"cuda:0"`); `None`: stays.
            on_error: `forebay.OnError.REPLACE` fills a failing sample with another of its batch (counted in
                `batch["failures"]`, see `to_torch(max_failures=)`); `RAISE` (default) raises.
            blobs: `forebay.Blobs.VIEW` (default) hands `fn` zero-copy read-only views of forebay's read buffers
                (buffer protocol: `np.frombuffer`, `memoryview`, `cv2.imdecode`); `BYTES` copies them into bytes.

        Returns:
            The pipeline with the Python lane."""
        from forebay.python_stage import _Python

        on_error = OnError.of(on_error, "Pipeline.python(on_error=)")
        blobs = Blobs.of(blobs, "Pipeline.python(blobs=)")
        return replace(self, _python=_Python(fn, None if columns is None else tuple(columns), collate,
                                             device, on_error, blobs))

    def _patch_args(self) -> tuple[tuple[str, int, tuple[int, int, int]], _LaneKw]:
        """PatchLane / PatchPlanner arguments of this pipeline."""
        pa, p = self._patches, self.plan
        assert pa is not None
        kw: _LaneKw = dict(samples=pa.samples, pos=pa.pos, neg=pa.neg, ratios=None if pa.ratios is None else list(pa.ratios),
                  pad_value=pa.pad_value, seed=p.seed, start_step=self._start_step, dp_size=p.rank[0],
                  dp_rank=p.rank[1], shuffle=p.shuffle.value, threads=self._worker_threads(), lookahead=self._lookahead,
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
        kw.update(self._spec_kw())
        if self._tuning is not None:
            kw.update(self._tuning.lane_kw("patches"))
        return (p.source.uri, p.local_batch, pa.size), kw

    def _iter_patches(self, lanes: list[_Lane]) -> _Gen:
        lib = self._lib
        pa = self._patches
        assert pa is not None
        args, kw = self._patch_args()
        lane = _forebay.PatchLane(*args, **kw)
        lanes.append(lane)
        while True:
            step, image, label, rows, positions, classes, centres, starts, failures = lane.next()
            img = lib.wrap(image)
            if pa.intensity is not None:
                a0, a1, b0, b1 = (float(x) for x in pa.intensity[:4])
                img = (lib.to_float(img) - a0) * ((b1 - b0) / (a1 - a0)) + b0
                if len(pa.intensity) < 5 or pa.intensity[4]:
                    img = lib.clip(img, min(b0, b1), max(b0, b1))
            batch = {"image": img, "label": lib.wrap(label), "row": rows, "position": positions,
                     "class": lib.host(classes, "int64"), "centre": lib.host(centres), "start": lib.host(starts),
                     "failures": failures}
            self._state["step"] = step + 1
            yield step, batch

    def tensor(self, name: str, dtype: DType = DType.BFLOAT16, shape: Sequence[int] = (),
               ragged: bool = False, rate: float | None = None, seconds: float | None = None) -> Pipeline:
        """Deliver a precomputed tensor column: whole per item, or after `.video(...)` with each clip.

        Raw bytes: a Lance blob, a byte range in any file, a packed TFRecord float list. Batches get
        `{name: [B, *shape] of dtype on the GPU}` (host arrays on the CPU path), streamed in ~1 MiB chunks
        straight into the batch (never staged whole in host memory). Call once per column.

        After `.video(...)`, with `rate`: the column is a time series per video, `[T, *shape]` rows at `rate`
        rows per second (precomputed audio embeddings for speech-driven video, per-frame landmarks or masks).
        Each clip gets the rows of its own time window, as `.audio()` gets its samples: rows
        `[round(start * rate), + round(seconds * rate))`, read with the clip's media. Batches get
        `batch[name]` `[B, F, *shape]` and `batch[name + "_len"]` `int64 [B]`, the rows that lie inside the
        tensor (the rest of the window is zero).

        After `.video(...)` without `rate`: the video's whole tensor (a caption's text embedding), read with the
        clip's media: `batch[name]` `[B, *shape]`. With `ragged`, `shape = (max_rows, *row)` and
        `batch[name + "_len"]` holds each item's rows. Several columns may follow one video.

        Args:
            name: The column (and batch key).
            dtype: Element type (`forebay.DType`), as stored.
            shape: Shape of one item (`[B, *shape]` per batch); after video, of one row.
            ragged: `True`: `shape = (max_len, *row)` and an item may hold up to `max_len` rows (whole rows; e.g.
                boxes, tokens): the rest of its slot is zero and `batch[name + "_len"]` holds each item's row
                count (tf.data `padded_batch`).
            rate: After video: rows per second of the time series.
            seconds: After video: the window length (default `frames / fps`, as for the clip's audio).

        Returns:
            The pipeline with the tensor column.

        Raises:
            ValueError: After video: `rate` is not positive, the window length is unknown (no `fps` and no
                `seconds`), the column is already delivered, or a whole tensor has no shape."""
        dtype = dtype_of(dtype, "Pipeline.tensor(dtype=)")
        if self._video is not None:
            if any(f[0] == name for f in self._video.feats):
                raise ValueError(f"Pipeline.tensor after .video(): {name!r} is already delivered")
            shp = tuple(int(x) for x in shape)
            entry: tuple[str, float | None, float | None, DType, tuple[int, ...]]
            if rate is None:
                if not shp:
                    raise ValueError("Pipeline.tensor after .video() without rate: give the item's shape")
                if seconds is not None:
                    raise ValueError("Pipeline.tensor(seconds=) is for a window (rate=)")
                entry = (name, None, None, dtype, shp)
            else:
                if not rate > 0:
                    raise ValueError("Pipeline.tensor after .video(): rate= must be positive (rows per second)")
                if seconds is None and self._video.fps is None:
                    raise ValueError("Pipeline.tensor after .video(stride=): give seconds= (a clip's span in "
                                     "seconds differs per video)")
                entry = (name, float(rate), seconds, dtype, shp)
            return replace(self, _video=replace(self._video, feats=self._video.feats + (entry,)))
        if rate is not None or seconds is not None:
            raise ValueError("Pipeline.tensor(rate=, seconds=) are for a window per clip: call .video() first")
        return replace(self, _tensors=self._tensors + ((name, dtype, list(shape), bool(ragged)),))

    def to_torch(self, device: _DeviceArg | list[_DeviceArg] | tuple[_DeviceArg, ...] = "cuda",
                 max_failures: int | None = None, max_failure_rate: float | None = None,
                 tuning: Tuning | None = None) -> Pipeline:
        """Set where batches go: torch tensors on CUDA devices, or on the CPU.

        How hard the loader works (decode threads, look-ahead, batches in flight, concurrent reads, prefetch) is a
        [`forebay.Tuning`][forebay.Tuning], set by hand (`tuning=forebay.Tuning(loader=forebay.tuning.Loader(threads=8))`) or measured on this
        machine by `forebay.tune(pipe)`. Knobs it leaves unset keep their defaults: threads = this process's
        share of the cores (`forebay.host.cores()` divided among a data-parallel plan's ranks on this machine and
        among the lanes of a device list), lookahead 4, max_batches_out 4, io_limit 16, prefetch as described in
        `forebay.Tuning`.

        Unreadable / undecodable samples are replaced or skipped (`batch["failures"]`, `batch["skipped"]`);
        `max_failures` (total) or `max_failure_rate` raise once exceeded.

        Args:
            device: A CUDA device (index, `"cuda"`, `"cuda:N"` or a `torch.device`), or a list of them: one
                lane per device in this process, device i being data-parallel rank `rank * n + i`; the batch is
                then a list of per-device batches. `"cpu"` (or `torch.device("cpu")`): the lanes run on the CPU
                and batches are CPU tensors sharing the lanes' memory (no CUDA touched; forebay's GPU stages and
                GPU-only lane options raise `RuntimeError` there).
            max_failures: Raise once this many samples failed in total.
            max_failure_rate: Raise once this share of delivered samples failed (checked once 1,000 are
                delivered).
            tuning: The loader's knobs (`forebay.Tuning`; `forebay.Tuning.load(path)` reads a saved one); `None`
                keeps this pipeline's (from an earlier output or `.tuned()`, or the defaults).

        Returns:
            The pipeline with the output set."""
        tuning = self._tuning if tuning is None else tuning
        knobs: dict[str, Any] = tuning.pipeline_overrides() if tuning is not None else {}  # (replace's kwargs)
        fail: dict[str, Any] = dict(_max_failures=self._max_failures if max_failures is None else max_failures,
                    _max_failure_rate=self._max_failure_rate if max_failure_rate is None else max_failure_rate,
                    _tuning=tuning)
        if isinstance(device, (list, tuple)):
            idx = [_device_index(x) for x in device]
            devs = tuple(d for d in idx if d is not None)
            if len(devs) != len(idx):
                raise ValueError("to_torch(device=[...]): a list of CUDA devices (one CPU pipeline: device='cpu')")
            return replace(self, _devices=devs, _device=devs[0], _library="torch", **knobs, **fail)
        return replace(self, _device=_device_index(device), _library="torch", **knobs, **fail)

    def to_jax(self, device: int = 0, max_failures: int | None = None, max_failure_rate: float | None = None,
               tuning: Tuning | None = None) -> Pipeline:
        """Like [`to_torch`][forebay.Pipeline.to_torch], for JAX.

        Batches are `jax.Array`s on `jax.devices("gpu")[device]` (zero-copy through DLPack), per-sample host
        metadata NumPy arrays; no PyTorch needed. Map stages run inline (JAX orders its own work: no
        side-stream overlap).

        Args:
            device: CUDA device index.
            max_failures: Raise once this many samples failed in total; see `to_torch`.
            max_failure_rate: Raise once this share of delivered samples failed; see `to_torch`.
            tuning: The loader's knobs (`forebay.Tuning`); see `to_torch`.

        Returns:
            The pipeline with the output set."""
        p = self.to_torch(device, max_failures=max_failures, max_failure_rate=max_failure_rate, tuning=tuning)
        return replace(p, _library="jax")

    def to_dlpack(self, device: int | None = 0, max_failures: int | None = None,
                  max_failure_rate: float | None = None, tuning: Tuning | None = None) -> Pipeline:
        """Like [`to_torch`][forebay.Pipeline.to_torch], without an array library.

        Batch arrays are forebay's device tensors on CUDA device `device` (`forebay._forebay.GpuTensor`),
        per-sample metadata NumPy arrays. With `device=None` the lanes run on the CPU and batch arrays
        are host tensors (`forebay._forebay.HostTensor`: `np.asarray(t)` views it in place, and DLPack
        (`torch.from_dlpack(t)`, `np.from_dlpack(t)`) hands it over once; the memory goes back to the lane
        when the consumer is done). Each device tensor is handed over once, either:

        - through DLPack, to any consumer: `cupy.from_dlpack(t)`,
          `tf.experimental.dlpack.from_dlpack(t.__dlpack__(stream=s))`, ...: the consumer's stream waits for the
          tensor (no host sync), and forebay reuses the buffer only after the work the consumer queued before
          freeing it; or
        - as a raw pointer: `with t.export(stream) as v:` (`v.ptr`, `v.shape`, `v.strides` (elements; `None`:
          contiguous), `v.dtype`, `v.nbytes`, and `__cuda_array_interface__` for Numba / CuPy / PyCUDA).
          `stream` (a CUstream handle, 1 = legacy default, 2 = per-thread default) waits for the tensor; queue
          all work on the memory on that stream: on release (the `with` block's end, `v.release()`, or garbage
          collection) the buffer is reused only after the work queued there so far.

        No PyTorch / JAX needed. forebay's stages (`.augment`, `.geometric`, `.mixup`, kernels) run as in
        `to_torch`; Python `.map` stages receive these tensors and run inline.

        Args:
            device: CUDA device index; `None`: the CPU (host tensors, no CUDA touched).
            max_failures: Raise once this many samples failed in total; see `to_torch`.
            max_failure_rate: Raise once this share of delivered samples failed; see `to_torch`.
            tuning: The loader's knobs (`forebay.Tuning`); see `to_torch`.

        Returns:
            The pipeline with the output set."""
        p = self.to_torch("cpu" if device is None else device, max_failures=max_failures,
                          max_failure_rate=max_failure_rate, tuning=tuning)
        return replace(p, _library="dlpack")

    def to_numpy(self, device: int | None = None, max_failures: int | None = None,
                 max_failure_rate: float | None = None, tuning: Tuning | None = None) -> Pipeline:
        """Deliver batches as host NumPy arrays: made on the CPU (the default), or on a GPU and copied back.

        `device=None` (the default, and what a pipeline without a `to_*()` call does): every lane (image, video,
        audio, tensor, patches, Python) decodes, resizes and lays out each batch on its CPU threads, and the batch
        arrays are NumPy arrays viewing the lanes' memory (zero-copy; it goes back to the lane once the array is
        gone). No CUDA is touched, so it runs on machines without a GPU; forebay's GPU stages (`.augment`,
        `.geometric`, `.mixup`, ...) and GPU-only lane options (NVDEC, nvJPEG, nvCOMP, GPU decoded pools) raise
        `RuntimeError` there, and `.map` stages receive NumPy arrays.

        `device=N`: like [`to_dlpack`][forebay.Pipeline.to_dlpack] on CUDA device `N`, then every batch array is
        copied to the host once all stages have run (a synchronous device-to-host copy per array, on forebay's
        streams): for inspecting what the GPU path makes. Feeding a GPU this way costs two copies (use
        `to_torch` / `to_jax` / `to_dlpack`). NumPy has no bfloat16: bfloat16 batches raise `TypeError`.

        Args:
            device: `None`: the CPU; else the CUDA device index.
            max_failures: Raise once this many samples failed in total; see `to_torch`.
            max_failure_rate: Raise once this share of delivered samples failed; see `to_torch`.
            tuning: The loader's knobs (`forebay.Tuning`); see `to_torch`.

        Returns:
            The pipeline with the output set."""
        return replace(self.to_dlpack(device, max_failures=max_failures, max_failure_rate=max_failure_rate,
                                      tuning=tuning), _library="numpy")

    @property
    def _lib(self) -> Library:
        """This pipeline's array library adapter (forebay.arrays.Library), made once per pipeline."""
        lib = self._state.get("_lib")
        if lib is None or lib.index != self._device or lib.name != self._library:
            from forebay.arrays import adapter

            lib = self._state["_lib"] = adapter(self._library, self._device)
        return lib

    def tuned(self, tuning: Tuning | None) -> Pipeline:
        """Return this pipeline with the IO knobs of `tuning`.

        For pipelines that do not call `to_torch` (`.python()` stages).

        Args:
            tuning: `forebay.Tuning` (see `to_torch`); `None` clears it.

        Returns:
            The pipeline."""
        overrides: dict[str, Any] = tuning.pipeline_overrides() if tuning is not None else {}  # (replace's kwargs)
        return replace(self, _tuning=tuning, **overrides)

    def fields(self, *names: str) -> Pipeline:
        """Deliver attributes with every batch.

        `batch[name]` is a tensor per sample; category codes as int64, numbers as float32; names via
        `forebay.attributes(ds).names[name]`. Codes number the sorted values, so they do not depend on the
        order of the rows.

        Args:
            *names: Attribute names.

        Returns:
            The pipeline."""
        return replace(self, _fields=self._fields + tuple(names))

    def attributes(self) -> Attributes:
        """Return the dataset's attributes (annotations + its own columns), see `forebay.attributes`.

        Returns:
            The attributes."""
        from forebay.annotations import attributes

        return attributes(self.plan.source)

    def unit_attributes(self) -> UnitAttributes | None:
        """Return per-unit attributes and the unit table (row, start, end).

        Only when the plan's units come from annotations (`Intervals` / `Windows`), else `None`. See
        `forebay.spec.unit_attributes`.

        Returns:
            The unit attributes, or `None`."""
        from forebay.spec import unit_attributes

        u = self.plan.units
        if not isinstance(u, (Intervals, Windows)):
            return None
        if "_units" not in self._state:
            self._state["_units"] = unit_attributes(self.attributes(), u)
        ua: UnitAttributes = self._state["_units"]
        return ua

    def _spec(self) -> tuple[list[float] | None, str | None, str, list[int] | None]:
        """(weights list or None, the lanes' rule and policy names (rule None: no rule), groups list or None)."""
        from forebay.spec import Homogeneous, Term, compile_weights, rule_groups

        p = self.plan
        if self._image is not None and self._image.buckets:
            # Variable-size batches: every batch one bucket (strict: never mixed shapes).
            if p.rule is not None:
                raise ValueError("image buckets set the batch rule (one bucket per batch): drop rule=")
            groups = self._image_buckets().tolist()
            if p.where is not None or p.rows is not None or isinstance(p.weights, Term) or p.epoch_size is not None:
                attrs: Attributes | UnitAttributes = self.attributes()
                wa = compile_weights(attrs, p.where, p.weights if isinstance(p.weights, Term) else None,
                                     keep=None if p.rows is None else _working.selection(p.rows, attrs.rows))
                if p.weights is not None and not isinstance(p.weights, Term):
                    wa = wa * np.asarray(p.weights, float)
                if p.epoch_size is not None:
                    wa = wa * (p.epoch_size / wa.sum())
                w = wa.tolist()
            else:
                w = None if p.weights is None else [float(x) for x in p.weights]
            return w, Homogeneous().spec(), RulePolicy.STRICT.value, groups
        rule = None if p.rule is None else p.rule.spec()
        policy = RulePolicy.CARRY.value if p.rule is None else p.rule.policy.value
        on_attr = p.rule is not None and p.rule.attr is not None
        uses_attrs = (p.where is not None or p.rows is not None or isinstance(p.weights, Term) or on_attr
                      or p.epoch_size is not None)
        if not uses_attrs:
            w = None if p.weights is None or isinstance(p.weights, Term) else [float(x) for x in p.weights]
            self._check_label_rule(None if w is None else np.asarray(w))
            return w, rule, policy, None
        # The working set (expected uses per row) is cached per plan and dataset version: a hit skips loading the
        # attributes unless a rule groups by one.
        wkey = None if on_attr else _working.key(p)
        cached = None if wkey is None else _working.load(wkey)
        if cached is not None:
            w = cached
            if p.rule is not None:
                self._check_label_rule(w)
            return w.tolist(), rule, policy, None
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
            _check_rule_feasible(p.rule, np.asarray(groups)[np.asarray(w) > 0], p.batch)
        elif p.rule is not None and not isinstance(p.units, UnitTable) and units is None:
            self._check_label_rule(np.asarray(w))
        if isinstance(p.units, UnitTable):
            # Row-level spec over a unit table: one value per unit (the lane takes table weights per unit).
            vid = np.asarray(p.units.video, np.int64)
            w = w[vid]
            groups = None if groups is None else groups[vid]
        return w.tolist(), rule, policy, None if groups is None else groups.tolist()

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
        _check_rule_feasible(rule, labels if w is None or len(w) != len(labels) else labels[w > 0], self.plan.batch)

    def geometric(self, *ops: _GeometricOp, targets: Mapping[str, Role] | None = None) -> Pipeline:
        """Apply typed joint geometric transforms (`forebay.geometric`; on the GPU, or natively on a CPU pipeline).

        One draw per sample (keyed by the plan seed and the sample's stream position: deterministic,
        resumable), applied to every target column by its role. Runs as a `.map` stage (overlapped with
        training).

        Args:
            *ops: Geometric ops: `RandomScaleCrop`, `HFlip`, `VFlip`, `RandomAffine`.
            targets: `{column: role}` (`forebay.Role`: image / mask / depth / vector_field / points / boxes);
                `None`: the dataset's kinds (`forebay.kinds` / `forebay.set_kinds`).

        Returns:
            The pipeline with the stage."""
        from forebay.geometric import Geometric

        return replace(self, _maps=self._maps + (Geometric(ops, targets, self.plan.seed, self.plan.source),))

    def augment(self, *ops: _AugmentOp, columns: Sequence[str] | None = None,
                targets: Mapping[str, Role] | None = None, dtype: DTypeArg | None = None) -> Pipeline:
        """Apply fused augmentation (`forebay.augment`; on the GPU, or natively on a CPU pipeline).

        Geometric ops (`RandomScaleCrop`, `HFlip`, `VFlip`), `ColorJitter`, `RandomGrayscale`, `RandomGamma`,
        `GaussianBlur`, `Normalize`, `RandomErasing` in that order, in fused kernels over the uint8 `columns`,
        writing float32 (or `dtype`, e.g. `torch.bfloat16`). Draws are keyed by the plan seed and the sample's
        stream position (deterministic, resumable); torchvision semantics (`forebay.augment.reference` is the
        per-op oracle). The batch's other spatial targets get the geometric ops with the same draws. Runs as a
        `.map` stage (overlapped with training).

        Args:
            *ops: The ops (any of the geometric ones, `RandAugment`, `ColorJitter`, `RandomGrayscale`,
                `RandomGamma`, `GaussianBlur` / `BoxBlur`, `RandomNoise`, `Normalize`, `RandomErasing`,
                `Occlude`); they apply in the order above.
            columns: The uint8 columns to augment; `None`: `"image"`, or `"video"` (one draw per clip) after
                `.video()`.
            targets: `{column: role}` of the other spatial targets; `None`: the dataset's kinds.
            dtype: Output dtype; `None`: float32.

        Returns:
            The pipeline with the stage."""
        from forebay.augment import Augment

        cols = tuple(columns) if columns is not None else ("video",) if self._video is not None else ("image",)
        return replace(self, _maps=self._maps + (Augment(ops, cols, self.plan.seed, self.plan.source, targets,
                                                         dtype),))

    def offsets(self, values: ArrayLike, deltas: Sequence[int], groups: ArrayLike | None = None, key: str = "unit",
                out: str = "offsets") -> Pipeline:
        """Gather values at row offsets from each anchor (`forebay.offsets`).

        `batch[out]` = `values` at anchor + delta for each delta, clamped to the anchor's group (contiguous
        rows: an episode); `batch[out + "_is_pad"]` marks the clamped ones (LeRobot `delta_timestamps` for
        states / action chunks). Runs as a `.map` stage.

        Args:
            values: `[N, ...]` array aligned with `batch[key]`.
            deltas: Offsets from the anchor, in rows.
            groups: Group of each row (rows are clamped within the anchor's group); `None`: one group.
            key: The anchor: `"unit"` for video units, `"row"` otherwise.
            out: Output batch key.

        Returns:
            The pipeline with the stage."""
        from forebay.offsets import Offsets

        return replace(self, _maps=self._maps + (Offsets(values, deltas, groups, key, out),))

    def mosaic(self, m: Mosaic) -> Pipeline:
        """Apply YOLO Mosaic + RandomPerspective (`forebay.mosaic.Mosaic`).

        Works on `batch["image"]` (resized with the long side `m.imgsz`, top-left:
        `.image(crop=forebay.Crop.SHORT_EDGE, short_edge=s, max_size=s, size_divisibility=s)`) with per-image boxes /
        classes; partners from the batch, draws keyed by the plan seed and position. Runs as a `.map` stage.

        Args:
            m: The mosaic settings.

        Returns:
            The pipeline with the stage."""
        from forebay.mosaic import MosaicStage

        return replace(self, _maps=self._maps + (MosaicStage(m, self.plan.seed),))

    def kernel(self, *kernels: Kernel) -> Pipeline:
        """Run your own Triton kernels (`forebay.kernel.Kernel` declarations) as a stage.

        Compiled for this GPU once (cached on disk), launched from Rust per batch on the batch's columns,
        their outputs added to the batch; seed and positions from the plan. Runs as a `.map` stage.

        Args:
            *kernels: The kernel declarations.

        Returns:
            The pipeline with the stage."""
        from forebay.kernel import KernelStage

        return replace(self, _maps=self._maps + (KernelStage(kernels, self.plan.seed),))

    def heatmaps(self, hm: Heatmaps) -> Pipeline:
        """Render Gaussian landmark heatmaps (`forebay.heatmap.Heatmaps`).

        Of `batch[hm.column]` (points `[B, (T,) K, 2]`, after `.augment`) for `batch[hm.image]`'s size:
        `batch[hm.out]` `float32 [B, (T,) K, H / stride, W / stride]`, optionally stretched along contours. One
        GPU kernel (on a CPU pipeline, natively on the CPU); runs as a `.map` stage.

        Args:
            hm: The heatmap settings.

        Returns:
            The pipeline with the stage."""
        from forebay.heatmap import HeatmapStage

        return replace(self, _maps=self._maps + (HeatmapStage(hm),))

    def mixup(self, mx: Mixup) -> Pipeline:
        """Apply timm Mixup / CutMix (`forebay.mixup.Mixup`) on `batch[mx.column]` after `.augment`.

        Gives mixed images and `batch[mx.out]` soft targets `[B, num_classes]`; draws keyed by the plan seed
        and the local batch's first position (deterministic, resumable). Runs as a `.map` stage.

        Args:
            mx: The mixup settings.

        Returns:
            The pipeline with the stage."""
        from forebay.mixup import MixupStage

        return replace(self, _maps=self._maps + (MixupStage(mx, self.plan.seed),))

    def text(self, column: str, *ops: Choice | Longest | TagShuffle | TagDropout | CaptionDropout,
             tokenizer: Callable[[Sequence[str]], Array] | Tokenizer | None = None, out: str | None = None) -> Pipeline:
        """Deliver a string column with every batch, after the text ops.

        `batch[column]` is a list of str. Draws of the ops (`forebay.text`: `Choice`, `Longest`, `TagShuffle`,
        `TagDropout`, `CaptionDropout`) are keyed by the plan seed and the sample's stream position:
        deterministic, resumable. Runs as a `.map` stage, on the consumer's thread; a Python tokenizer
        (open_clip's: 20 ms per 256 captions) can then cap the loader: tokenizer processes, set per stage by its
        `out` name (`forebay.Tuning(text={out: forebay.tuning.Text(workers=N)})`), tokenize each batch in parallel.

        Args:
            column: The string column.
            *ops: Text ops, applied in order.
            tokenizer: Texts -> tensor, e.g. `open_clip.get_tokenizer(...)`, or a `forebay.Tokenizer`;
                `batch[out]` holds its output. `None`: no tokens.
            out: Key of the tokens, and the stage's name in `forebay.Tuning(text=)`; `None`: `f"{column}_tokens"`.

        Returns:
            The pipeline with the stage."""
        from forebay.text import Text

        return replace(self, _maps=self._maps + (Text(column, ops, self.plan.seed, self.plan.source, tokenizer, out),))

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

    def _prefetch_depth(self) -> int:
        """Batches produced (and mapped) ahead on helper threads.

        to_torch(prefetch=) when set, else 2 without map
        stages or when a map stage does GIL-free host work (e.g. .text with forebay.Tokenizer: ~8 ms per batch of 256 in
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
        return 2 if any(getattr(f, "host_work", False) for f in self._maps) else 0

    def _pipelined(self, make_src: Callable[[Pipeline], _Gen]) -> _Gen:
        """The batches of make_src(pipeline) after the map stages (if any), produced ahead when _prefetch > 0.

        Two helper threads: one gathers the lanes' batches (issuing their uploads and kernels), one
        runs the maps, so the consumer's step overlaps both and each batch costs the slowest stage
        rather than their sum (RAFT primed: the lane gathers, Augment and uploads ran one after the
        other on the training thread). Each thread works on its own copy of the pipeline's state;
        every batch carries its step / position, restored when the consumer takes it, so
        state_dict() stays exact. The consumer's stream waits for the map thread's work."""
        prefetch = self._prefetch_depth()
        if prefetch <= 0:
            yield from self._mapped(make_src(self))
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
        object.__setattr__(pg, "_max_batches_out", self._max_batches_out + 2 * prefetch + 2)
        keys = ("step", "position", "_mapped_n")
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
                g = pm._mapped(gathered())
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

        def run(f: Callable[[Batch], Batch], b: Batch) -> Batch:
            # Host time of each stage (its launches are asynchronous, so this is what it costs the
            # consumer's thread): summed per stage for explain(), and a trace span map.<Stage>.
            t0 = _time.monotonic_ns()  # (the clock of the python.wait / python.step spans)
            with _nvtx_range(f"map.{type(f).__name__}"):
                out = f(b)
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
            snap: dict[str, Any] = {k: self._state[k] for k in ("step", "position") if k in self._state}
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
                after: dict[str, Any] = {k: self._state[k] for k in ("step", "position") if k in self._state}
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
        """The plan's fingerprint (forebay._resume), computed once per plan."""
        cache = self._state.setdefault("_plan_fingerprints", {})
        key = id(self.plan)
        if key not in cache:
            from forebay import _resume

            cache[key] = (self.plan, _resume.fingerprint(self.plan))  # (the plan kept alive: ids stay unique)
        fp: tuple[str, dict[str, str]] = cache[key][1]
        return fp

    def state_dict(self) -> ResumeState:
        """Return the exact resume point: the next step, this rank's stream position and the plan's fingerprint.

        The position differs from `step * local batch` once unreadable items have been skipped; it belongs to
        this rank's stream, so the state also records the data-parallel layout (`ranks`, `rank`). Loaded into a
        pipeline with another layout (a different number of GPUs), only the step is used: the global batches do
        not depend on the layout, so training continues at the same step of the same sequence. Bucketed video
        pipelines resume from the step alone (the bucket cursor is replayed).

        The state is a plain dict ([`ResumeState`][forebay.ResumeState]): `torch.save` / `torch.load` keep it
        as is, and frameworks that checkpoint data loaders through `state_dict()` (Lightning, Accelerate,
        torchdata's StatefulDataLoader) save it with the rest of the checkpoint.

        Returns:
            `{"step", "position", "ranks", "rank", "plan", "plan_fields"}` (no position before the first batch).

        Raises:
            TypeError: The plan's `Order` is a Python function, which cannot be fingerprinted."""
        d: ResumeState = {"step": self._state.get("step", self._start_step)}
        if "position" in self._state:
            d["position"] = self._state["position"]
            d["ranks"], d["rank"] = (int(v) for v in self.plan.rank)
        if not (self.plan.order is not None and callable(self.plan.order.source)):
            d["plan"], d["plan_fields"] = self._plan_fingerprint()
        return d

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Resume at `state` (from `state_dict()`, on this or any other number of GPUs).

        The next iteration of this pipeline, and of pipelines derived from it afterwards, starts there. The
        saved position is used only when the state was saved under this pipeline's data-parallel layout
        (`Plan.rank`); otherwise the pipeline resumes at the saved step. The plan must be the one the state was
        saved from (the same fields and the same dataset rows, wherever the dataset now is): a state with a
        `plan` fingerprint is checked against this pipeline's.

        Args:
            state: A dict from `state_dict()`.

        Raises:
            ValueError: The state is from another plan; the message names the fields that differ."""
        if "plan" in state and not (self.plan.order is not None and callable(self.plan.order.source)):
            fp, fields = self._plan_fingerprint()
            if state["plan"] != fp:
                old = state.get("plan_fields") or {}
                diff = [f"{k}: {old.get(k, '?')} -> {v}" for k, v in fields.items() if old.get(k) != v]
                raise ValueError("forebay: this state was saved from a different plan, so resuming here would train "
                                 "on another sequence of samples; build the same plan (" + "; ".join(diff or ["fields"])
                                 + "), or pass the state without its 'plan' key to resume at the step regardless")
        layout = (state.get("ranks"), state.get("rank"))
        same = "position" in state and (layout == (None, None) or layout == tuple(int(v) for v in self.plan.rank))
        position = int(state["position"]) if same else None
        object.__setattr__(self, "_start_step", int(state["step"]))
        object.__setattr__(self, "_start_position", position)
        self._state.pop("position", None)
        self._state["step"] = int(state["step"])
        if position is not None:
            self._state["position"] = position

    def iter(self, start_step: int | None = None) -> _Gen:
        """Iterate from `start_step`.

        Every iteration starts at the resume point, not where a previous iteration of this object stopped: use
        `state_dict` / `load_state_dict`.

        Args:
            start_step: The first step; `None`: the resume point.

        Returns:
            A generator of `(step, batch)`; close it to release the lanes."""
        if start_step is not None:
            object.__setattr__(self, "_start_step", start_step)
            object.__setattr__(self, "_start_position", None)
        return self.__iter__()

    def stats(self) -> PipelineStats:
        """Report what the iteration delivered so far.

        Steps and samples delivered, rate, time the consumer waited for batches (mean / p99 ms) and the IO
        scheduler summary of the current lane(s).

        Returns:
            A `PipelineStats`; empty before the first batch."""
        st = self._state.get("stats")
        if not st:
            return {}
        import statistics

        waits = sorted(st["waits"]) or [0.0]
        wall = max(st["last"] - st["t0"], 1e-9)
        return {
            "steps": st["steps"],
            "samples": st["samples"],
            "samples_per_s": st["samples"] / wall,
            "wait_ms_mean": 1e3 * statistics.fmean(waits),
            "wait_ms_p99": 1e3 * waits[min(len(waits) - 1, int(len(waits) * 0.99))],
            "io": [lane.io_stats() for lane in st["lanes"]],
        }

    def explain(self, print_report: bool = True) -> Report:
        """Say what the running pipeline is spending its time and bytes on, and what to change, most valuable first.

        From the lanes' counters; iterate for a while first.

        Args:
            print_report: Print the report.

        Returns:
            A `forebay.explain.Report` (summary, findings, loader_bound, hw_jpeg; `as_dict()` for JSON)."""
        from forebay.explain import explain

        return explain(self, print_report=print_report)

    def _timed(self, gen: _Gen, lanes: list[_Lane], n_of: Callable[[_Step], int]) -> Iterator[_Step]:
        import time

        t0 = time.perf_counter()
        st: _Stats = {"steps": 0, "samples": 0, "waits": [], "lanes": lanes, "t0": t0, "last": t0}
        self._state["stats"] = st
        import os

        nsys = bool(os.environ.get("NVTX_INJECTION64_PATH"))  # set by Nsight Systems itself
        rec = _forebay.trace_record
        try:
            yield from self._timed_loop(gen, st, nsys, rec, n_of)
        finally:
            # Iteration ended (exhausted, closed, or the loop broke out): keep what stats() and
            # explain() read and let the lanes go. Holding the lanes kept their decoders, threads and
            # device memory (~2 GB for a hybrid video lane) alive until the Pipeline was freed.
            st["lanes"] = [_LaneSnapshot(lane) for lane in st["lanes"]]
            gen.close()

    def _timed_loop(self, gen: _Gen, st: _Stats, nsys: bool, rec: Callable[[str, int, int], None],
                    n_of: Callable[[_Step], int]) -> Iterator[_Step]:
        import time

        lib = self._lib
        post = self._epoch_post()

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
            if post is not None:
                item = post(item)
            item = lib.finish(item)  # (to_numpy: the host copies count as loader time)
            now = time.perf_counter()
            st["waits"].append(now - t)
            st["waits"] = st["waits"][-10000:]
            st["steps"] += 1
            st["samples"] += n_of(item)
            st["last"] = now
            if st["steps"] == 1:  # time to the first batch (planning, lane start-up)
                st["first"], st["first_samples"] = now, st["samples"]
            if self._max_failures is not None or self._max_failure_rate is not None:
                self._check_failures(st, item)
            yield item

    def _epoch_post(self) -> Callable[[_Step], _Step] | None:
        """What every delivered batch gets from the plan.

        Its items' `epoch` and, at a `Last.PARTIAL` epoch's end, only its real items (each per-item value cut
        to them: views, no copies).

        None for a pipeline of device sub-pipelines (theirs did it)."""
        if self._devices and len(self._devices) > 1:
            return None
        partial = self.plan.last is Last.PARTIAL
        local = self.plan.local_batch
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
            if rows < p.batch:
                raise ValueError(f"Plan(last=forebay.Last.DROP): an epoch of {rows} items holds no whole batch of {p.batch}")

        # (made here, before the lanes' threads copy the state, so an order error recorded there reaches this thread)
        errors: list[BaseException] = self._state.setdefault("_order_errors", [])
        # An order's next epoch is computed on this thread when an epoch starts, between batches, so the lanes
        # find it cached and never wait for the GIL (made now, before the lanes copy the state).
        order = self._order_source() if p.order is not None else None
        seen_epoch = [-1]

        def post(item: _Step) -> _Step:
            if errors:
                raise errors[0]
            step, b = item
            if not isinstance(b, dict):
                return item
            if "epoch" not in b and "position" in b:
                b["epoch"] = get().epochs_of([int(x) for x in b["position"]])
            if order is not None and b.get("epoch") is not None and len(b["epoch"]):
                e = int(b["epoch"][-1])
                if e != seen_epoch[0]:
                    seen_epoch[0] = e
                    order.prefetch(e + 1)
            if partial:
                n = get().valid(step)
                if n < local:
                    b = _narrow(b, n, local)
            return step, b

        return post

    def _check_failures(self, st: _Stats, item: _Step) -> None:
        """Raise once the failure budget (to_torch max_failures / max_failure_rate) is exceeded."""
        bs = item[1] if isinstance(item[1], list) else [item[1]]
        # Failed samples: decode / read failures replaced in the batch, and unreadable items skipped
        # (the batch filled from the following ones).
        st["failures"] = st.get("failures", 0) + sum(
            int(b.get("failures", 0) or 0) + int(b.get("skipped", 0) or 0) for b in bs if isinstance(b, dict))
        f, n = st["failures"], st["samples"]
        if self._max_failures is not None and f > self._max_failures:
            raise RuntimeError(f"forebay: {f} failed samples in {n} delivered exceeds max_failures="
                               f"{self._max_failures} (failed slots were filled with other samples; "
                               f"pipe.stats() / pipe.explain() show the lanes' counters)")
        if self._max_failure_rate is not None and n >= 1000 and f / n > self._max_failure_rate:
            raise RuntimeError(f"forebay: failure rate {f / n:.2%} ({f} of {n}) exceeds max_failure_rate="
                               f"{self._max_failure_rate:.2%}")

    def check(self, plan: bool = True, steps: int = 300, print_report: bool = True) -> CheckReport:
        """Find problems with this pipeline's spec and plan, before reading a byte (see `forebay.check`).

        Rules the data cannot meet, oversampling without reuse, self-defeating windows, and with `plan` the
        planned well-formed share, GETs per sample and padding over `steps` steps.

        Args:
            plan: Also plan `steps` steps and report on them.
            steps: Steps to plan.
            print_report: Print the report.

        Returns:
            The report: a list of Issues (severity, title, detail, fix), worst first."""
        from forebay.check import check

        return check(self, plan=plan, steps=steps, print_report=print_report)

    def tradeoffs(self, candidates: list[Candidate] | None = None, steps: int = 300, print_report: bool = True,
                  **estimate_kw: Unpack[EstimateKw]) -> Tradeoffs:
        """Compute the cost / quality curve of candidate plans, all planned without IO (`forebay.tradeoffs`).

        Candidates are shuffles and window reuse / pool / block, or `candidates`. Per candidate: predicted
        samples/s and its binding stage, GETs and MB per sample, GET $ per epoch, read amplification, batch
        label diversity and the rule's well-formed share, with the Pareto set marked.

        Args:
            candidates: Dicts of Plan overrides; `None`: shuffles and window reuse / pool / block.
            steps: Steps to plan per candidate.
            print_report: Print the table.
            **estimate_kw: Passed to `PlanView.estimate` (e.g. `decode_ms_per_sample=`, `step_ms=`).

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
        if not self._state.get("_checked"):
            from forebay.check import warn_on_start

            self._state["_checked"] = True
            warn_on_start(self)
        if self._library == "numpy" and any(dt is DType.BFLOAT16 for _, dt, _, _ in self._tensors):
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
            n, (size, r) = len(self._devices), self.plan.rank
            subs = [_checked(replace(self, plan=replace(self.plan, rank=(size * n, r * n + i)), _devices=(),
                                     _device=d)) for i, d in enumerate(self._devices)]
            its = [iter(sp) for sp in subs]
            def gen() -> _Gen:
                while True:
                    outs = [next(it) for it in its]
                    if not lanes:  # the sub-pipelines' lanes exist once they have started
                        lanes.extend(lane for sp in subs for lane in sp._state["stats"]["lanes"])
                    self._state["step"] = outs[0][0] + 1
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
            return self.plan.local_batch  # a custom collate's non-dict batch
        if self._more_images or (self._tensors and self._image is not None):
            yield from self._timed(self._pipelined(lambda p: p._iter_multi(lanes)), lanes, n_of)
            return
        if self._tensors:
            yield from self._timed(self._pipelined(lambda p: p._iter_tensors(lanes)), lanes, n_of)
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

    def _iter_multi(self, lanes: list[_Lane]) -> _Gen:
        """Several lanes over one plan (image columns + tensors), advanced in lockstep.

        Every lane
        plans the same rows per step (checked), their batches merge (shared keys once; failures
        summed; colliding keys prefixed with the lane's column), then .fields()."""
        p = self.plan
        if any(m.buckets for m in ([self._image] if self._image is not None else []) + list(self._more_images)):
            raise ValueError("several lanes in one pipeline cannot use image buckets (each lane would batch "
                             "its own shapes)")
        specs = ([self._image] if self._image is not None else []) + list(self._more_images)
        wl = self._multi_window_lens(specs) if (p.window is not None or p.rule is not None) else None
        th = self._lane_threads(len(specs))
        subs = [(m.column, _checked(replace(self, _image=m, _more_images=(), _tensors=(), _fields=(), _maps=(),
                                            _window_lens=wl, _threads=th))) for m in specs]
        gens = [sub._iter_image(lanes) for _, sub in subs]
        if self._tensors:
            tsub = _checked(replace(self, _image=None, _more_images=(), _fields=(), _maps=(), _window_lens=wl))
            gens.append(tsub._iter_tensors(lanes))
            subs.append(("tensors", tsub))
        fields = _resolve_fields(self) if self._fields else None
        shared = {"row", "position", "label"}
        while True:
            outs = [next(g) for g in gens]
            step = outs[0][0]
            rows0 = [int(r) for r in outs[0][1]["row"]]
            merged: Batch = {}
            for (name, _), (s, b) in zip(subs, outs):
                if s != step or [int(r) for r in b["row"]] != rows0:
                    raise RuntimeError(f"forebay: lanes disagree at step {step} ({name}): an unreadable item was "
                                       f"skipped in one lane; several lanes need every item readable")
                for k, v in b.items():
                    if k in ("failures", "skipped"):
                        merged[k] = merged.get(k, 0) + (v or 0)
                    elif k not in merged:
                        merged[k] = v
                    elif k not in shared:
                        merged[f"{name}.{k}"] = v
            if fields:
                merged.update(_field_tensors(fields, outs[0][1]["row"], self._lib))
            self._state["step"] = step + 1
            yield step, merged

    def _iter_audio(self, lanes: list[_Lane]) -> _Gen:
        lib = self._lib
        au = self._audio
        assert au is not None
        args, kw = self._audio_args()
        lane = _forebay.AudioLane(*args, **kw)
        lanes.append(lane)
        while True:
            step, audio, lengths, rows, positions, bucket, failures = lane.next()
            a = lib.wrap(audio)
            if au.channels == 1:
                # [B, 1, S] -> [B, S]; forebay's own tensors (to_dlpack / to_numpy) reshape, they don't index.
                own = isinstance(a, (_forebay.GpuTensor, _forebay.HostTensor))
                a = a.reinterpret(a.dtype, [a.shape[0], a.shape[-1]]) if own else a[:, 0]
            batch = {"audio": a, "length": lib.host(lengths, "int64"), "row": rows,
                     "position": positions, "bucket": bucket, "failures": failures}
            self._state["step"] = step + 1
            yield step, batch

    def _ragged_lens(self, name: str, dtype: DType, shape: Sequence[int]) -> I64:
        """Rows per item of a ragged tensor column (from the manifest's byte lengths; cached)."""
        import numpy as np

        k = f"_ragged:{name}"
        if k not in self._state:
            src = _forebay.RowSource(self.plan.source.uri, 1, [name], endpoint=self.plan.source.endpoint,
                                     region=self.plan.source.region)
            row = int(np.prod(shape[1:], dtype=np.int64)) * np.dtype(dtype.value if dtype is not DType.BFLOAT16 else "float16").itemsize
            self._state[k] = np.asarray(src.row_bytes(list(range(src.len))), np.int64) // max(row, 1)
        lens: I64 = self._state[k]
        return lens

    def _iter_tensors(self, lanes: list[_Lane]) -> _Gen:
        import numpy as np

        lib = self._lib
        args, kw = self._tensor_args()
        lane = _forebay.TensorLane(*args, **kw)
        lanes.append(lane)
        fields = _resolve_fields(self) if self._fields else None
        while True:
            step, tensors, rows, positions, failures = lane.next()
            batch = {name: lib.wrap(t) for name, t in tensors}
            batch.update(row=rows, position=positions, failures=failures)
            if fields:
                batch.update(_field_tensors(fields, rows, lib))
            for name, dtype, shape, ragged in self._tensors:
                if ragged:
                    lens = self._ragged_lens(name, dtype, shape)
                    batch[name + "_len"] = lib.host(lens[np.asarray(rows, np.int64)])
            self._state["step"] = step + 1
            yield step, batch

    def _iter_multi_video(self, lanes: list[_Lane]) -> _Gen:
        """Several video columns (cameras) over one plan, advanced in lockstep.

        Every lane plans the
        same units, starts and draws (one plan), so the clips are synchronised. Per camera
        batch[column], batch[column + ".frame"] / [".crop"]; shared keys once."""
        assert self._video is not None
        specs = [self._video, *self._more_videos]
        subs = [(m.column, _checked(replace(self, _video=m, _more_videos=(), _fields=(), _maps=()))) for m in specs]
        gens = [sub._iter_video(lanes) for _, sub in subs]
        own = ("video", "frame", "crop", "audio", "short")
        while True:
            outs = [next(g) for g in gens]
            step = outs[0][0]
            units0 = list(outs[0][1]["unit"])
            merged: Batch = {}
            for (name, _), (s_, b) in zip(subs, outs):
                if s_ != step or list(b["unit"]) != units0:
                    raise RuntimeError(f"forebay: video lanes disagree at step {step} ({name}): an item was skipped "
                                       f"in one camera; several cameras need every clip readable")
                for k, v in b.items():
                    if k == "video":
                        merged[name] = v
                    elif k in own:
                        merged[f"{name}.{k}"] = v
                    elif k in ("failures", "skipped"):
                        merged[k] = merged.get(k, 0) + (v or 0)
                    elif k not in merged:
                        merged[k] = v
            if self._fields:
                fields = _resolve_fields(self)
                per_unit = self.unit_attributes() is not None
                merged.update(_field_tensors(fields, merged["unit"] if per_unit else merged["row"], self._lib))
            self._state["step"] = step + 1
            yield step, merged

    def _iter_video(self, lanes: list[_Lane]) -> _Gen:
        lib = self._lib
        vd, p = self._video, self.plan
        assert vd is not None
        args, kw = self._video_args()
        lane = _forebay.VideoLane(*args, **kw)
        lanes.append(lane)
        fields = _resolve_fields(self) if self._fields else None
        per_unit = self.unit_attributes() is not None
        while True:
            step, frames, audio, labels, rows, positions, starts, meta = lane.next()
            failures, skipped, replaced, end_position, bucket, short, frame_index, crops, units, feats = meta
            batch = {
                "video": lib.wrap(frames),
                **({"audio": lib.wrap(audio)} if audio is not None else {}),
                "label": lib.device(labels, "int64"),
                "row": rows,
                "position": positions,
                "start": starts,
                "failures": failures,
                "skipped": skipped,
                "replaced": replaced,
                "bucket": bucket,
                "short": short,
                "frame": lib.host(frame_index, "int64").reshape(len(rows), -1),
                "crop": lib.host(crops, "float32"),
                "unit": units,
            }
            for (name, rate, _s, _d, shape), (t, n) in zip(vd.feats, feats):
                ft = lib.wrap(t)
                if rate is None and len(shape) == 1:  # (a whole item of shape (n,): [B, n], not [B, n, 1])
                    ft = ft.reshape(len(rows), shape[0])
                batch[name] = ft
                batch[name + "_len"] = lib.host(n, "int64")
            if fields:
                batch.update(_field_tensors(fields, units if per_unit else rows, lib))
            self._state["step"] = step + 1
            self._state["position"] = end_position
            yield step, batch

    def _tensor_args(self) -> tuple[tuple[str, int, list[tuple[str, str, list[int], bool]]], _LaneKw]:
        """TensorLane / TensorPlanner arguments of this pipeline."""
        p = self.plan
        kw: _LaneKw = dict(seed=p.seed, start_step=self._start_step, dp_size=p.rank[0], dp_rank=p.rank[1],
                           shuffle=p.shuffle.value, device=self._device, max_batches_out=self._max_batches_out, io_limit=max(self._io_limit, 32),
                  endpoint=p.source.endpoint, region=p.source.region)
        kw.update(self._spec_kw())
        return (p.source.uri, p.local_batch, [(n, d.value, s, r) for n, d, s, r in self._tensors]), kw

    def _audio_args(self) -> tuple[tuple[str, int], _LaneKw]:
        """AudioLane / AudioPlanner arguments of this pipeline."""
        p, au = self.plan, self._audio
        assert au is not None
        kw: _LaneKw = dict(
            rate=au.rate, channels=au.channels, max_seconds=au.max_seconds,
            window=au.window, bucket_edges=None if au.buckets is None else list(au.buckets), blob=au.blob,
            seed=p.seed, start_step=self._start_step, dp_size=p.rank[0], dp_rank=p.rank[1], shuffle=p.shuffle.value,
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
        return (p.source.uri, p.local_batch), kw

    def _video_args(self) -> tuple[tuple[str, int, int], _LaneKw]:
        """VideoLane / VideoPlanner arguments of this pipeline."""
        vd, p = self._video, self.plan
        assert vd is not None
        decode, sessions, cpu_threads = self._video_decode(vd)
        kw: _LaneKw = dict(
            stride=vd.stride, fps=vd.fps, size=vd.size, seed=p.seed,
            offsets=None if vd.offsets is None else list(vd.offsets), spread=vd.spread, whole=vd.whole,
            start_step=self._start_step, dp_size=p.rank[0], dp_rank=p.rank[1], shuffle=p.shuffle.value, sessions=sessions,
            device=self._device,
            max_batches_out=self._max_batches_out, io_limit=self._io_limit, endpoint=p.source.endpoint,
            # The video lane counts lookahead in items (clips in flight), the others in batches.
            # Hybrid: CPU workers only take clips whose batch is far enough ahead (their decode is
            # slower), so keep >= 16 batches in flight.
            lookahead=max(32, (max(self._lookahead, 16) if decode is VideoDecode.HYBRID else self._lookahead) * p.local_batch),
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
        return (p.source.uri, p.local_batch, vd.frames), kw

    def _feats_arg(self, vd: _Video) -> list[tuple[str, float | None, int, str, list[int]]]:
        """The video lane's tensor columns: (column, rate or None, rows per clip, dtype, row shape)."""
        out: list[tuple[str, float | None, int, str, list[int]]] = []
        for name, rate, seconds, dtype, shape in vd.feats:
            if rate is None:  # (the whole item: its first dimension is its rows)
                out.append((name, None, shape[0], dtype.value, list(shape[1:]) or [1]))
                continue
            secs = seconds if seconds is not None else vd.frames / float(vd.fps or 1.0)
            out.append((name, rate, max(1, round(secs * rate)), dtype.value, list(shape) or [1]))
        return out

    def _video_decode(self, vd: _Video) -> tuple[VideoDecode, int, int]:
        """Return (decoder, NVDEC sessions, CPU decode threads) of a video lane.

        `vd.decode` with AUTO resolved for the pipeline's device (HYBRID on a CUDA device, CPU on the CPU); the
        sessions and CPU decoders from `Tuning.video` (`sessions`, default 3; `cpu_decoders`), the decoders
        defaulting to 0 with NVDEC, on the CPU to the pipeline's worker threads (the decode threads
        also convert and resize there: K400 320p -> 16 x 224^2 on 12 threads, 6 / 12 decoders = 325 / 495
        clips/s), else half the cores (on a GPU device the CPU decoders share the cores with the GPU lanes'
        work)."""
        decode = vd.decode
        if decode is VideoDecode.AUTO:
            decode = VideoDecode.CPU if self._device is None else VideoDecode.HYBRID
        tv = self._tuning.video if self._tuning is not None else None
        sessions = tv.sessions if tv is not None and tv.sessions is not None else 3
        if decode is VideoDecode.NVDEC:
            threads = 0
        elif tv is not None and tv.cpu_decoders is not None:
            threads = tv.cpu_decoders
        else:
            threads = self._worker_threads() if self._device is None else max(1, self._process_cores() // 2)
        return decode, 0 if decode is VideoDecode.CPU else sessions, threads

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

    def _image_pool_kw(self, planner: bool = False) -> _LaneKw:
        """The image lane's GPU decoded pool size (window plans only).

        `Tuning.image.gpu_pool_mb`; for a planner also each row's (width, height) from
        the dataset's attributes, so plan_view models the pool's hits (none without them)."""
        if self.plan.window is None:
            return {}
        mb = (self._tuning.image.gpu_pool_mb or 0) if self._tuning is not None else 0
        if not mb:
            return {}
        kw = {"gpu_pool_mb": int(mb)}
        if planner and self._image is not None and not self._image.clips:
            if "_pool_sizes" not in self._state:
                try:
                    a = self.attributes()
                    w, h = a["width"], a["height"]
                    self._state["_pool_sizes"] = [(int(x), int(y)) for x, y in zip(w, h)]
                except (KeyError, ValueError):
                    self._state["_pool_sizes"] = None
            if self._state["_pool_sizes"] is not None:
                kw["pool_sizes"] = self._state["_pool_sizes"]
        return kw

    def _item_crops(self, lane: _forebay.ImageLane, img: Array, rows: Sequence[int], positions: Sequence[int],
                    lib: Library) -> tuple[Array, Array | None]:
        """The (crop, flip) of an image batch's items as their decodes drew them.

        crop [B, 4] source x, y, w, h; flip [B] (ImageLane.item_crops), for map stages moving annotations with the image
        (forebay.geometric.crop_points); (NaN crops, None) without width / height attributes."""
        import numpy as np

        if "_wh" not in self._state and self.plan.source.kind is SourceKind.PACK:
            self._state["_wh"] = None  # (a pack has no attribute table: no source sizes)
        if "_wh" not in self._state:
            a = self.attributes()
            self._state["_wh"] = ((np.asarray(a["width"], np.int64), np.asarray(a["height"], np.int64))
                                  if "width" in a and "height" in a else None)
        wh = self._state["_wh"]
        r = np.asarray(rows, np.int64)
        if wh is None:
            return lib.host(np.full((len(r), 4), np.nan, np.float32)), None
        cb, fl = lane.item_crops((int(img.shape[-2]), int(img.shape[-1])), wh[0][r].tolist(), wh[1][r].tolist(),
                                 np.asarray(positions, np.int64).tolist())
        crop = np.frombuffer(cb, np.float32).reshape(-1, 4).copy()  # (writable for the array library)
        flip = np.frombuffer(fl, np.uint8).astype(bool)  # (a copy)
        return lib.host(crop), lib.host(flip)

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
        size (torchrun: every rank sees every GPU of its node)."""
        from forebay.host import cores

        n, size = cores(), self.plan.rank[0]
        if size > 1 and (self._device is not None or self._devices):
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
        kw: _LaneKw = dict(
            size=im.size, seed=p.seed, start_step=self._start_step,
            dp_size=p.rank[0], dp_rank=p.rank[1], shuffle=p.shuffle.value,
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
            **({"jpeg_decode": im.jpeg.value, "jpeg_share": im.jpeg_share, "nvjpeg_lib": _nvjpeg_path()}
               if gpu and im.jpeg is not Jpeg.CPU else {}))
        spec = self._spec_kw()
        if spec.get("weights") is not None and im.clips:
            raise ValueError("where= / weights over rows do not apply to clip units yet")
        kw.update(spec)
        return (p.source.uri, p.local_batch), kw

    def _resize(self, im: _Image) -> Resize:
        """Where this pipeline's image lane resizes: `im.resize`, AUTO resolved for the pipeline's device."""
        if im.resize is not Resize.AUTO:
            return im.resize
        return Resize.CPU if self._device is None else Resize.GPU

    def _check_cpu_image(self, im: _Image) -> None:
        """A CPU image lane: the GPU-only options raise (named), never fall back."""
        x = im.clips.extra if im.clips else None
        fbzc = im.format is ImageFormat.FBZC or (x is not None and x.codec is Codec.FBZC)
        mb = (self._tuning.image.gpu_pool_mb or 0) if self._tuning is not None and self.plan.window is not None else 0
        gpu_only = [(im.resize is Resize.GPU, "resize=forebay.Resize.GPU"), (im.jpeg is not Jpeg.CPU, f"jpeg={im.jpeg!r}"),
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
            if "width" not in attrs or "height" not in attrs:
                raise ValueError("image buckets: the dataset has no width / height attributes; pass bucket_of=")
            ar = np.log(np.maximum(np.asarray(attrs["width"], float), 1) / np.maximum(np.asarray(attrs["height"], float), 1))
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
        if p.order is not None:
            kw["order"] = self._order_source()
        if p.window is not None or rule is not None:
            # (a rule / bucket plan without a window of its own: Window()'s pool. Its arena holds four
            # pools resident - 1.1 GiB for kohya's buckets - but smaller pools carried more leftovers
            # than kohya (64 MiB: 78 vs 46, 128 MiB: 54); a stream bucket plan would need none.)
            w = p.window or Window()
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
                                end=np.asarray(p.units.end, float))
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
                if callable(o.source):
                    v = o.source(e, np.random.default_rng([p.seed, e]), attrs)
                else:
                    v = o.source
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
            except Exception as ex:  # noqa: BLE001 (re-raised on the consumer's thread)
                if not errors:
                    errors.append(ex)
                return np.arange(n, dtype="<u8").tobytes()

        src = _forebay.EpochOrders(one)
        src.prefetch(0)
        if errors:
            raise errors[0]
        self._state["_order"] = src
        return src

    def _check_last(self, weights: Sequence[float] | None) -> None:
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
            uses = float(sum(weights)) if weights is not None else None
            if uses is not None and uses < p.batch:
                raise ValueError(f"Plan(last=forebay.Last.DROP): an epoch of {uses:.0f} uses holds no whole batch of "
                                 f"{p.batch}")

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
                    import numpy as np

                    from forebay.tools._manifest import read_rows

                    t = read_rows(man, None)
                    total = int(sum(np.asarray(t[c], np.int64).sum() for c in t if c.endswith(".len")))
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
        if self._video is not None:
            video_args, video_kw = self._video_args()
            return _forebay.VideoPlanner(*video_args, **video_kw)
        if self._audio is not None:
            audio_args, audio_kw = self._audio_args()
            return _forebay.AudioPlanner(*audio_args, **audio_kw)
        if self._image is None:
            raise ValueError("needs .image(...), .audio(...), .video(...), .tensor(...) or .patches(...)")
        image_args, image_kw = self._image_args(gpu=False)
        image_kw.update(self._image_pool_kw(planner=True))
        return _forebay.ImagePlanner(*image_args, **image_kw)

    def epoch_bounds(self, epoch: int = 0) -> tuple[int, int]:
        """Return the `[first, end)` global steps of `epoch`.

        With `Plan(last=forebay.Last.WRAP)` (the default) on a classic plan whose epoch is not a multiple of the global
        batch, the step at the boundary carries the next epoch's first samples (it belongs to the epoch of its
        first sample); with `DROP` / `PARTIAL` every step holds one epoch's items.

        Args:
            epoch: The epoch.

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
            return int((planner.epoch_first_step(1) - planner.epoch_first_step(0)) * p.batch)
        except Exception:  # noqa: BLE001 (planners without epoch steps)
            return int(planner.len)

    def steps_per_epoch(self, epoch: int = 0) -> int:
        """Return the number of steps of `epoch` (window plans and weights can make epochs differ).

        Args:
            epoch: The epoch."""
        a, b = self.epoch_bounds(epoch)
        return b - a

    def __len__(self) -> int:
        """Return the steps of epoch 0 (`len(pipe)`, as for a torch DataLoader)."""
        return self.steps_per_epoch(0)

    def epoch(self, epoch: int) -> _Gen:
        """Iterate exactly the steps of `epoch` (then stop).

        The same batches the continuous stream delivers at those steps, so `for e in range(E): for step, batch
        in pipe.epoch(e)` and resume agree. The pipeline itself is not changed (each call starts its own lanes).

        Args:
            epoch: The epoch.

        Yields:
            `(step, batch)`."""
        a, b = self.epoch_bounds(epoch)
        sub = replace(self)
        for k in ("_planner", "_order", "_order_errors"):
            if k in self._state:
                sub._state[k] = self._state[k]
        it = sub.iter(start_step=a)
        try:
            for _ in range(b - a):
                yield next(it)
        finally:
            it.close()

    def plan_view(self, steps: int = 200, start: int | None = None, shuffle: ShuffleSpec | None = None,
                  resolve: bool = False, media_sample: int = 32, columns: Sequence[str] = ()) -> PlanView:
        """Show what this pipeline will read, step by step, without a GPU: a `PlanView` (see `forebay.plan_view`).

        Per-sample and per-step columns, `summary()`, `estimate()` and SQL.

        - image: rows, labels, bytes, GET requests as the lane merges them (no IO).
        - tensor: rows, labels (a `label` column, else -1), bytes, GETs (no IO).
        - audio: clips, durations, buckets, padding per batch, GETs (no IO).
        - video: clips (video, unit, bucket, clip draw, video duration and size; no IO). With `resolve=True`
          also each clip's start, span, frames decoded, GETs and bytes, from the videos' media indexes (small
          reads; the lane reads the same ones). Frames decoded are exact for `media_sample` clips whose media is
          read (the lane skips non-reference pictures it does not show, which only the bytes tell) and scaled
          from them for the rest.

        Args:
            steps: Steps to plan.
            start: First step; `None`: the resume point.
            shuffle: Overrides the plan's, to compare plans.
            resolve: Video: read the media indexes for per-clip start, span, frames decoded, GETs and bytes.
            media_sample: Video with `resolve`: clips whose media is read for exact frames decoded.
            columns: Attributes joined into the samples table by row (category codes; names in `view.names`).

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
                if attrs.kinds[c] is AttrKind.TAGS:
                    view.samples[c] = np.asarray([",".join(map(str, attrs[c][r].tolist())) for r in rows])
                else:
                    view.samples[c] = attrs[c][rows]
                if c in attrs.names:
                    names[c] = attrs.names[c]
            view.names = {**view.names, **names}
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
        common = _ViewCommon(source=self.plan.source.uri, batch=self.plan.local_batch,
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
            return PlanView(columns, steps_t, kind=Lane.PATCHES, shuffle=shuf,
                            epoch_samples=patch_planner.epoch_patches, **common)
        if self._tensors:
            tensor_args, tensor_kw = self._tensor_args()
            tensor_planner = _forebay.TensorPlanner(*tensor_args, **tensor_kw)
            samples, steps_t = tensor_planner.tables(steps, start=start, shuffle=wire)
            return PlanView(samples, steps_t, kind=Lane.TENSOR, shuffle=shuf,
                            epoch_samples=self._epoch_uses(tensor_planner), **common)
        if self._video is not None:
            video_args, video_kw = self._video_args()
            video_planner = _forebay.VideoPlanner(*video_args, **video_kw)
            samples, steps_t = video_planner.tables(steps, start=start, resolve=resolve, shuffle=wire,
                                                    media_sample=media_sample)
            return PlanView(samples, steps_t, kind=Lane.VIDEO, shuffle=shuf,
                            epoch_samples=self._epoch_uses(video_planner), resolved=resolve, **common)
        if self._audio is not None:
            audio_args, audio_kw = self._audio_args()
            audio_planner = _forebay.AudioPlanner(*audio_args, **audio_kw)
            samples, steps_t = audio_planner.tables(steps, start=start, shuffle=wire)
            return PlanView(samples, steps_t, kind=Lane.AUDIO, shuffle=shuf,
                            epoch_samples=self._epoch_uses(audio_planner), **common)
        if self._image is None:
            raise ValueError("plan_view needs .image(...), .audio(...), .video(...) or .tensor(...)")
        image_args, image_kw = self._image_args(gpu=False)
        image_kw.update(self._image_pool_kw(planner=True))
        image_planner = _forebay.ImagePlanner(*image_args, **image_kw)
        samples, steps_t = image_planner.tables(steps, start=start, shuffle=wire)
        return PlanView(samples, steps_t, kind=Lane.IMAGE, shuffle=shuf,
                        epoch_samples=self._epoch_uses(image_planner), **common)

    def ceiling(self, step: Callable[[Batch], object] | None = None, steps: int = 50, warmup: int = 5,
                batches: int = 1) -> Ceiling:
        """Measure the IO-free limit of the loader.

        Read `batches` real batches once, then run `step(batch)` (your training step; `None`: no step, the
        delivery rate of cached batches) on them over and over with the `.map` transforms applied each time, so
        nothing is read or decoded. `explain()` and `plan_view()` then report how far the loader is from it
        (speeding the loader past it gains nothing). The pipeline's position is unchanged.

        Args:
            step: Your training step, called with each batch; `None`: none.
            steps: Timed steps.
            warmup: Untimed steps first.
            batches: Real batches read once and cycled.

        Returns:
            A `Ceiling` with `step_ms` and `samples_per_s`."""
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

    def _iter_image(self, lanes: list[_Lane]) -> _Gen:
        lib = self._lib
        if self._image is None:
            raise ValueError("call .image(...) first")
        im = self._image
        if self._device is None:
            self._check_cpu_image(im)
        args, kw = self._image_args()
        kw.update(self._image_pool_kw())
        if im.crop is Crop.SHORT_EDGE:
            assert im.crop_resize is not None  # (set from short_edge=)
            a = self.attributes()
            kw.update(crop_mode="short_edge", short_edge=(list(im.crop_resize[:-2]), im.crop_resize[-2], im.crop_resize[-1]),
                      item_sizes=[(int(x), int(y)) for x, y in zip(a["width"], a["height"])])
        elif im.crop is not Crop.RANDOM_RESIZED:
            kw.update(crop_mode=im.crop.value, crop_resize=None if im.crop_resize is None else list(im.crop_resize),
                      letterbox=im.letterbox)
        if im.interpolation is not Interpolation.BILINEAR:
            kw["interpolation"] = im.interpolation.value
        if im.buckets:
            kw.update(buckets=list(im.buckets), sample_buckets=self._image_buckets().tolist())
        lane = _forebay.ImageLane(*args, **kw)
        lanes.append(lane)
        fields = _resolve_fields(self) if self._fields else None
        x = im.clips.extra if im.clips is not None else None
        while True:
            step, images, labels, positions, (rows, failures, skipped, end_position, crops, extra, units) = lane.next()
            img = lib.wrap(images)
            flips: Array | None = None
            if im.clips:
                t = im.clips.frames
                img = lib.bytes_as(img, "uint8", (t, *img.shape[1:]))  # (any library's arrays, forebay's tensors)
                rows = lib.host(rows).reshape(-1, t)
                crops = lib.host(crops).reshape(-1, t, 4)
                units = lib.host(units).reshape(-1, t)[:, 0]  # (one unit per clip)
            else:
                crops, flips = self._item_crops(lane, img, rows, positions, lib)
            xt: Array | None = None
            if extra is not None:
                assert x is not None  # (extra: the clips' extra column was asked for)
                xt = lib.bytes_as(lib.wrap(extra), x.dtype.value, x.shape)
            batch: Batch = {
                **({x.blob: xt} if x is not None and extra is not None else {}),
                "crop": crops,
                im.column: img,
                "label": lib.device(labels, "int64"),
                "position": positions,
                "row": rows,
                **({"unit": units} if im.clips else {}),
                **({"flip": flips} if flips is not None else {}),
                "failures": failures,
                "skipped": skipped,
            }
            if fields:
                batch.update(_field_tensors(fields, rows, lib))
            if im.buckets:
                batch["bucket"] = int(self._image_buckets()[int(rows[0])])
            if im.crop is Crop.SHORT_EDGE:
                assert im.crop_resize is not None  # (set from short_edge=)
                a = self.attributes()
                r = np.asarray(rows, np.int64)
                batch["image_size"] = lib.host(short_edge_sizes(
                    self.plan.seed, positions, a["width"][r], a["height"][r], im.crop_resize[:-2], im.crop_resize[-2]),
                    "int64")
            self._state["step"] = step + 1
            self._state["position"] = end_position
            yield step, batch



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


def short_edge_sizes(seed: int, positions: ArrayLike, widths: Iterable[float], heights: Iterable[float],
                     choices: Sequence[int], max_size: int) -> I64:
    """Compute the resized `(h, w)` of each item for `crop=forebay.Crop.SHORT_EDGE`.

    The lane's first draw for the item (splitmix64 keyed by seed and position) picks the short side from
    `choices`, then detectron2's `get_output_shape` gives the size.

    Args:
        seed: The plan seed.
        positions: Each item's stream position.
        widths: Each item's source width.
        heights: Each item's source height.
        choices: The short side lengths drawn from (`Pipeline.image(short_edge=)`).
        max_size: Cap of the long side (`Pipeline.image(max_size=)`).

    Returns:
        `int64 [N, 2]`: `(h, w)` per item."""
    import numpy as np

    M = 0xFFFFFFFFFFFFFFFF
    out = []
    for p, w, h in zip(np.asarray(positions, np.uint64).tolist(), widths, heights):
        st = (int(seed) ^ (int(p) * 0xD1B54A32D192ED03)) & M
        st = (st + 0x9E3779B97F4A7C15) & M
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
        u = ((z ^ (z >> 31)) >> 11) / float(1 << 53)
        size = float(choices[min(int(u * len(choices)), len(choices) - 1)])
        w, h = float(w), float(h)
        scale = size / min(w, h)
        nh, nw = (size, scale * w) if h < w else (scale * h, size)
        if max(nh, nw) > max_size:
            k = max_size / max(nh, nw)
            nh, nw = nh * k, nw * k
        out.append((int(nh + 0.5), int(nw + 0.5)))
    return np.asarray(out, np.int64).reshape(-1, 2)


def debug(log: bool | None = None, verify: bool | None = None, no_skip: bool | None = None) -> None:
    """Set process-wide debug switches.

    Args:
        log: `True`: print why each item was skipped or failed.
        verify: `True`: check every video clip's frames against a separate decode (slow; tests).
        no_skip: `True`: feed every packet (no non-reference picture skipping)."""
    _forebay.set_debug(log, verify, no_skip)


@contextlib.contextmanager
def trace(path: str | os.PathLike[str], max_events: int = 2_000_000) -> Iterator[None]:
    """Record what the pipelines do inside the block as a Chrome trace.

    The trace is written to `path` as Chrome trace JSON (open in ui.perfetto.dev): per-item decode / extra
    spans on the decode threads, the lanes' waits and uploads, and on the consumer's thread `python.wait`
    (blocked on the loader) vs `python.step` (your training step between batches). Under Nsight Systems the
    same spans are NVTX ranges (domain "forebay") without this.

    ```python
    with forebay.trace("run.json"):
        for step, batch in pipe: ...
    ```

    Args:
        path: Output file.
        max_events: Span budget; spans beyond it are dropped, with a warning."""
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
def _nvtx_active(name: str) -> Iterator[None]:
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


def encode_blob(data: ArrayLike, filter: BlobFilter | None = None, chunk: int = 32 << 10, level: int = 3) -> bytes:
    """Encode an array as an FBZC blob.

    Exact, and chunked so it decompresses on the GPU (nvCOMP) or the CPU.

    Args:
        data: The array.
        filter: `forebay.BlobFilter`. `None`: follows the data. `uint8 [H, W, 3]` images get `RGB8` (read them
            with `.image(format=forebay.ImageFormat.FBZC)`); multi-byte dtypes get `SHUFFLE` by element size (e.g.
            float32 optical flow as a clips extra with `codec=forebay.Codec.FBZC`); anything else `NONE`.
        chunk: Chunk size in bytes.
        level: zstd level: 3 encodes fast; 19 is about 10% smaller for images and much slower to encode.

    Returns:
        The blob."""
    import numpy as np

    from forebay import _forebay

    a = np.ascontiguousarray(data)
    if filter is None:
        if a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3:
            filter = BlobFilter.RGB8
        elif a.dtype.itemsize > 1:
            filter = BlobFilter.SHUFFLE
        else:
            filter = BlobFilter.NONE
    filter = BlobFilter.of(filter, "encode_blob(filter=)")
    h, w = (a.shape[0], a.shape[1]) if filter is BlobFilter.RGB8 else (0, 0)
    return _forebay.encode_blob(a.tobytes(), filter.value, a.dtype.itemsize if filter is BlobFilter.SHUFFLE else 0,
                                w, h, chunk, level)


def decode_blob(blob: bytes) -> bytes:
    """Decode an FBZC blob on the CPU.

    Args:
        blob: A blob from [`encode_blob`][forebay.encode_blob].

    Returns:
        The raw bytes; reshape with the dtype / shape you stored."""
    from forebay import _forebay

    return _forebay.decode_blob(blob)

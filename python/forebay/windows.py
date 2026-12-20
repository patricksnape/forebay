"""Windows over a chunked array: `forebay.Window`, `forebay.index.zarr` and `forebay.Tensor(<array>)`.

A Zarr v3 array is indexed in place: the index records its chunk grid, codecs and each chunk's byte range, and one
dataset row per window, so a `forebay.Plan` over the rows shuffles, shards and resumes windows as it does any rows.
The window lane reads each step's chunks once, keeps decoded chunks for later steps in a pool
(`forebay.tuning.Pools(decoded_pool_mb=)`), and cuts every window from them on the engine's threads.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay.keys import Meta
from forebay.options import DType
from forebay.tools._indexed import Indexed

if TYPE_CHECKING:
    from forebay import Pipeline, _Lane
    from forebay._outputs import Output

#: The index's description of its array, beside the manifest.
SIDECAR = "_forebay_zarr.json"
#: Each chunk's stored bytes (-1: not stored), C order over the chunk grid.
CHUNKS = "_forebay_zarr_chunks.npy"
#: The Zarr data types a window lane delivers, by name.
_DTYPES = {"bool": "bool", "int8": "int8", "uint8": "uint8", "int16": "int16", "uint16": "uint16",
           "int32": "int32", "uint32": "uint32", "int64": "int64", "uint64": "uint64", "float16": "float16",
           "float32": "float32", "float64": "float64"}
#: The Blosc compressors and shuffles the lane decodes.
_BLOSC_CNAMES = ("lz4", "lz4hc", "zstd")
_BLOSC_SHUFFLES = ("noshuffle", "shuffle")


@dataclass(frozen=True)
class Window:
    """Samples that are windows of a chunked array: a fixed size along named dimensions, at origins a stride apart.

    Each window is one sample (one dataset row of `forebay.index.zarr`). Windows lie wholly inside the array: the
    origins along a dimension are `0, stride, 2 * stride, ...` while the window fits.

    Args:
        dims: The window's size along each dimension it cuts, by dimension name. A dimension not named is taken
            whole.
        stride: The step between origins: one for every named dimension, or one per name. `None` means the window's
            size (windows that tile the array without overlap). A stride smaller than the size makes windows
            overlap. """

    dims: Mapping[str, int]
    stride: int | Mapping[str, int] | None = None

    def plan(self, names: list[str], shape: list[int]) -> tuple[list[int], list[int], list[int]]:
        """The (size, stride, origin count) per dimension of an array with dimensions `names` and `shape`.

        Raises:
            ValueError: A name is not a dimension of the array, a size or stride is not positive, or a window is
                larger than the array."""
        for d in self.dims:
            if d not in names:
                raise ValueError(f"forebay.Window: {d!r} is not a dimension of the array (dimensions: {names})")
        if isinstance(self.stride, Mapping):
            for d in self.stride:
                if d not in self.dims:
                    raise ValueError(f"forebay.Window(stride=): {d!r} is not one of the window's dimensions")
        size, stride, counts = [], [], []
        for d, n in zip(names, shape):
            s = int(self.dims.get(d, n))
            st = (s if self.stride is None else int(self.stride) if isinstance(self.stride, int)
                  else int(self.stride.get(d, s))) if d in self.dims else n
            if s <= 0 or st <= 0:
                raise ValueError(f"forebay.Window: dimension {d!r} has size {s} and stride {st}: both must be positive")
            if s > n:
                raise ValueError(f"forebay.Window: a window of {s} along {d!r} does not fit the array's {n}")
            size.append(s)
            stride.append(st)
            counts.append((n - s) // st + 1)
        return size, stride, counts


def _zarr_meta(path: str) -> dict[str, Any]:
    with open(os.path.join(path, "zarr.json")) as f:
        meta: dict[str, Any] = json.load(f)
    if meta.get("zarr_format") != 3 or meta.get("node_type") != "array":
        raise ValueError(f"{path}: not a Zarr v3 array (zarr.json with zarr_format 3 and node_type array)")
    return meta


def _codecs(path: str, meta: dict[str, Any], item: int) -> tuple[bool, list[str]]:
    """(big endian, the bytes-to-bytes codecs as written) of an array, or why the lane cannot decode it."""
    big, chain = False, []
    codecs = meta.get("codecs") or []
    if not codecs or codecs[0].get("name") != "bytes":
        names = [c.get("name") for c in codecs]
        raise ValueError(f"{path}: codecs {names}: forebay reads arrays whose first codec is 'bytes' (no "
                         "'transpose' or 'sharding_indexed'), followed by 'zstd' or 'blosc'")
    big = (codecs[0].get("configuration") or {}).get("endian", "little") == "big" and item > 1
    for c in codecs[1:]:
        name, conf = c.get("name"), c.get("configuration") or {}
        if name == "zstd":
            if conf.get("checksum"):
                raise ValueError(f"{path}: zstd with checksums is not supported (checksum=False is)")
            chain.append("zstd")
        elif name == "blosc":
            if conf.get("cname") not in _BLOSC_CNAMES:
                raise ValueError(f"{path}: blosc with cname {conf.get('cname')!r} is not supported (one of "
                                 f"{list(_BLOSC_CNAMES)} is)")
            if conf.get("shuffle", "noshuffle") not in _BLOSC_SHUFFLES:
                raise ValueError(f"{path}: blosc with shuffle {conf.get('shuffle')!r} is not supported (one of "
                                 f"{list(_BLOSC_SHUFFLES)} is)")
            chain.append("blosc")
        else:
            raise ValueError(f"{path}: the codec {name!r} is not supported: forebay decodes 'zstd' and 'blosc' "
                             "on the CPU")
    return big, chain


def _fill(meta: dict[str, Any], dtype: np.dtype[Any]) -> bytes:
    v = meta.get("fill_value")
    if isinstance(v, str) and v.startswith("0x"):
        return int(v, 16).to_bytes(dtype.itemsize, "big")[::-1]
    if v is None:
        v = 0
    names = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
    return np.asarray(names.get(v, v) if isinstance(v, str) else v, dtype.newbyteorder("<")).tobytes()


def index_zarr(dataset_uri: str, store: str, array: str, window: Window) -> Indexed:
    """Index a Zarr v3 array in place as windows: one dataset row per window, read with `forebay.Tensor(<array>)`.

    The index records the array's chunk grid, data type, codecs and each chunk's byte range beside the manifest,
    and copies nothing. Each row holds its window's origin along each dimension, as a column named after the
    dimension (`.fields` delivers them). Arrays whose dimensions have no names take `dim_0`, `dim_1`, ...

    ```python
    window = forebay.Window(
        dims={"time": 24, "lat": 64, "lon": 64}, stride={"time": 12}
    )
    indexed = forebay.index.zarr(
        "data/era5-windows", "data/era5.zarr", "t2m", window
    )
    ```

    Args:
        dataset_uri: The local directory to write the index into.
        store: The Zarr store: a local directory.
        array: The array's path in the store (`""`: the store is the array).
        window: The windows ([`forebay.Window`][forebay.Window]).

    Returns:
        An `Indexed`: the windows as `.dataset`, ready for `forebay.Plan`.

    Raises:
        ValueError: The store is not local or not Zarr v3, or its data type, chunk grid or codecs are ones the
            lane does not read (sharding, `transpose`, codecs other than `zstd` and `blosc` with LZ4 or Zstandard and
            byte or no shuffle), or the window does not fit the array."""
    from forebay._paths import location
    from forebay.kinds import Kind, set_kinds
    from forebay.options import Codec, dtype_of
    from forebay.tools import _manifest as M
    from forebay.tools.index_files import index_table

    if "://" in store or "://" in dataset_uri:
        raise ValueError("forebay.index.zarr reads a local store into a local index")
    path = os.path.abspath(os.path.join(store, array))
    meta = _zarr_meta(path)
    dt = meta.get("data_type")
    if dt not in _DTYPES:
        raise ValueError(f"{path}: data type {dt!r} is not supported (one of {sorted(_DTYPES)} is)")
    dtype = np.dtype(_DTYPES[dt])
    grid = meta.get("chunk_grid") or {}
    if grid.get("name") != "regular":
        raise ValueError(f"{path}: chunk grid {grid.get('name')!r}: forebay reads regular grids")
    shape = [int(n) for n in meta["shape"]]
    chunks = [int(n) for n in grid["configuration"]["chunk_shape"]]
    big, codecs = _codecs(path, meta, dtype.itemsize)
    enc: dict[str, Any] = meta.get("chunk_key_encoding") or {"name": "default"}
    sep = (enc.get("configuration") or {}).get("separator", "/" if enc.get("name") == "default" else ".")
    if enc.get("name") not in ("default", "v2"):
        raise ValueError(f"{path}: chunk key encoding {enc.get('name')!r} is not supported")
    names = [str(n) if n is not None else f"dim_{i}" for i, n in enumerate(meta.get("dimension_names")
                                                                            or [None] * len(shape))]
    size, stride, counts = window.plan(names, shape)
    grid_n = [math.ceil(s / c) for s, c in zip(shape, chunks)]
    lens = np.full(int(np.prod(grid_n)), -1, np.int64)
    for i, coords in enumerate(np.ndindex(*grid_n)):
        key = (("c" + sep) if enc.get("name") == "default" else "") + sep.join(map(str, coords))
        try:
            lens[i] = os.path.getsize(os.path.join(path, key) if key else os.path.join(path, "c"))
        except FileNotFoundError:
            pass
    dest = location(dataset_uri)
    os.makedirs(dest, exist_ok=True)
    n = int(np.prod(counts))
    origins = np.indices(counts).reshape(len(counts), -1) * np.asarray(stride)[:, None] if n else np.zeros((len(counts), 0))
    cols = {d: origins[k].astype(np.int64) for k, d in enumerate(names)}
    name = os.path.basename(path.rstrip("/")) or "array"
    if name in cols:
        raise ValueError(f"{path}: the array {name!r} has a dimension of the same name")
    ix = index_table(dest, cols, files={})
    # (the array is the dataset's chunked column: its kind routes a Tensor of it on a grid to the box engine)
    set_kinds(dest, {name: Kind(Codec.ZARR, dtype=dtype_of(dtype, "index.zarr"), shape=tuple(shape))})
    ix = replace(ix, manifest_path=M.current(os.path.join(dest, "_forebay")))
    np.save(os.path.join(dest, CHUNKS), lens)
    side = {"array": path, "name": name, "dims": names, "shape": shape,
            "chunks": chunks, "dtype": dtype.name, "big_endian": big, "codecs": codecs,
            "fill": _fill(meta, dtype).hex(), "key_encoding": enc.get("name"), "separator": sep,
            "size": size, "stride": stride, "counts": counts}
    with open(os.path.join(dest, SIDECAR), "w") as f:
        json.dump(side, f)
    return ix


def sidecar(pipe: Pipeline) -> dict[str, Any]:
    """The array description `forebay.index.zarr` wrote beside the pipeline's dataset.

    Raises:
        ValueError: The dataset is not an index of `forebay.index.zarr`."""
    uri = pipe.plan.dataset.uri
    try:
        with open(os.path.join(uri, SIDECAR)) as f:
            side: dict[str, Any] = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"forebay: forebay.Tensor of a Zarr array reads a dataset indexed by forebay.index.zarr ({uri} has no "
                         f"{SIDECAR})") from None
    return side


@dataclass(frozen=True)
class Windowed:
    """The function of a pipeline whose lane is a window lane (`forebay.Tensor(<array>)`): the engine reads, never called.

    Attributes:
        name: The batch key of the windows.
        dtype: Their element type.
        shape: One window's shape.
    """

    name: str
    dtype: DType
    shape: tuple[int, ...]

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Raise: a window lane runs in the engine.

        Args:
            sample: The sample."""
        raise RuntimeError("forebay: a window lane runs in the engine; it calls no Python per sample")

    def label(self) -> str:
        """How the pipeline's repr names the lane."""
        return f"windows({self.name!r})"

    def keys(self) -> dict[str, str]:
        """Every batch key the lane writes, with what writes it."""
        return {self.name: f"the windows of array {self.name!r} (forebay.Tensor of the array)"}

    def declarations(self) -> dict[str, Output]:
        """The declarations (`forebay._outputs`) of its batch keys."""
        from forebay._outputs import Output, Place, Slicing

        return {self.name: Output(Slicing.SAMPLE, self.dtype, Place.OUTPUT)}


def iter_windows(pipe: Pipeline, lanes: list[_Lane]) -> Generator[tuple[int, Any], None, None]:
    """Run a pipeline whose lane is a window lane.

    Args:
        pipe: A pipeline with a window lane.
        lanes: Receives the lane, so the caller can close it.

    Yields:
        `(step, batch)` in plan order.
    """
    lane, batch_of = window_lane(pipe, lanes)
    while True:
        step, b = batch_of(lane.next())
        pipe._propose(step + 1)
        yield step, b


def window_lane(pipe: Pipeline, lanes: list[_Lane],
                feed: Any = None) -> tuple[Any, Callable[[Any], tuple[int, dict[str, Any]]]]:
    """The box engine of a pipeline's windows (appended to `lanes`) and the function that makes its batches.

    Args:
        pipe: A pipeline with a window lane.
        lanes: Receives the engine, so the caller can close it.
        feed: A native join's shared feed (`_forebay.JoinFeed`): the engine takes its groups from it and reports its
            failures to the join.

    Returns:
        The engine and the function.
    """
    from forebay import _forebay, _lane_fields
    from forebay.python_stage import knobs

    spec = pipe._python
    assert spec is not None and isinstance(spec.fn, Windowed)
    w = spec.fn
    side = sidecar(pipe)
    p = pipe.plan
    threads, lookahead, _ = knobs(pipe)
    pools = pipe._tuning.pools if pipe._tuning is not None else None
    kw: dict[str, Any] = dict(seed=p.seed, dp_size=p.world_size, dp_rank=p.rank, shuffle=p.shuffle.value,
                              io_limit=max(pipe._io_limit, 32), endpoint=p.dataset.endpoint, region=p.dataset.region,
                              start_step=pipe._start_step or 0, threads=threads, lookahead=lookahead,
                              max_batches_out=pipe._max_batches_out, failed_step=pipe._failed_step.value,
                              decoded_pool_mb=(pools.decoded_pool_mb or 0) if pools is not None else 0,
                              device=pipe._device)
    kw.update(pipe._spec_kw())
    lens = np.load(os.path.join(p.dataset.uri, CHUNKS))
    array = (side["shape"], side["chunks"], np.dtype(side["dtype"]).itemsize, bool(side["big_endian"]),
             list(side["codecs"]), bytes.fromhex(side["fill"]), side["array"], side["key_encoding"],
             side["separator"], [int(x) for x in lens])
    window = (side["size"], [0] * len(side["size"]), side["stride"], side["counts"])
    lane = _forebay.BoxLane.grid(p.dataset.uri, p.local_batch_size, array, window, fields=_lane_fields(pipe),
                                 report_failures=feed is not None, feed=feed, **kw)
    lanes.append(lane)
    lib = pipe._lib

    def batch_of(got: Any) -> tuple[int, dict[str, Any]]:
        step, (data,), (row_b, pos_b, epoch_b, draw_b), _, failures, valid, _, field_ts = got
        # (the windows' bytes, viewed as the array's type: one window per row)
        b: dict[str, Any] = {w.name: lib.bytes_as(lib.wrap(data), w.dtype.value, w.shape)}
        b.update({n: lib.wrap(t) for n, t in field_ts})
        b.update({Meta.ROW.value: np.frombuffer(row_b, np.int64), Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                  Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64), Meta.DRAW.value: np.frombuffer(draw_b, np.int64),
                  Meta.FAILURES.value: int(failures), "_valid": int(valid)})
        return step, b

    return lane, batch_of

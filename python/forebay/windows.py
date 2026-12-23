"""Windows over a chunked array.

Covers `forebay.index.zarr`, `Plan(units=forebay.Grid(...))` and `forebay.Tensor(<array>)`.

A Zarr v3 array is indexed in place: the index records its chunk grid, codecs and each chunk's byte
range, and copies nothing. The plan's `forebay.Grid` cuts it into windows, each a sample with its
origin, so the plan shuffles, shards and resumes windows as it does rows, and another window size is
another plan, not another index. The engine reads each step's chunks once, keeps decoded chunks for
later steps in a pool (`forebay.tuning.Pools(decoded_pool_mb=)`), and cuts every window from them on
its threads.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay import _trace
from forebay._paths import location, path_str
from forebay.keys import _ZEROED, Meta
from forebay.options import DType
from forebay.tools._indexed import Indexed

if TYPE_CHECKING:
    from forebay import Pipeline, _Lane
    from forebay.units import Grid
    from forebay._outputs import Output

#: The index's description of its array, beside the manifest.
SIDECAR = "_forebay_zarr.json"
#: Each chunk's stored bytes (-1: not stored), C order over the chunk grid.
CHUNKS = "_forebay_zarr_chunks.npy"
#: The Zarr data types a window lane delivers, by name.
_DTYPES = {
    "bool": "bool",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
    "float16": "float16",
    "float32": "float32",
    "float64": "float64",
}
#: The Blosc compressors and shuffles the lane decodes.
_BLOSC_CNAMES = ("lz4", "lz4hc", "zstd")
_BLOSC_SHUFFLES = ("noshuffle", "shuffle")


def _zarr_meta(path: str) -> dict[str, Any]:
    with open(os.path.join(path, "zarr.json")) as f:
        meta: dict[str, Any] = json.load(f)
    if meta.get("zarr_format") != 3 or meta.get("node_type") != "array":
        raise ValueError(
            f"{path}: not a Zarr v3 array (zarr.json with zarr_format 3 and node_type array)"
        )
    return meta


def _codecs(path: str, meta: dict[str, Any], item: int) -> tuple[bool, list[str]]:
    """(big endian, the bytes-to-bytes codecs as written) of an array.

    Or why the engine cannot decode it."""
    big, chain = False, []
    codecs = meta.get("codecs") or []
    if not codecs or codecs[0].get("name") != "bytes":
        names = [c.get("name") for c in codecs]
        raise ValueError(
            f"{path}: codecs {names}: forebay reads arrays whose first codec is 'bytes' (no "
            "'transpose' or 'sharding_indexed'), followed by 'zstd' or 'blosc'"
        )
    big = (codecs[0].get("configuration") or {}).get("endian", "little") == "big" and item > 1
    for c in codecs[1:]:
        name, conf = c.get("name"), c.get("configuration") or {}
        if name == "zstd":
            if conf.get("checksum"):
                raise ValueError(
                    f"{path}: zstd with checksums is not supported (checksum=False is)"
                )
            chain.append("zstd")
        elif name == "blosc":
            if conf.get("cname") not in _BLOSC_CNAMES:
                raise ValueError(
                    f"{path}: blosc with cname {conf.get('cname')!r} is not supported (one of "
                    f"{list(_BLOSC_CNAMES)} is)"
                )
            if conf.get("shuffle", "noshuffle") not in _BLOSC_SHUFFLES:
                raise ValueError(
                    f"{path}: blosc with shuffle {conf.get('shuffle')!r} is not supported (one of "
                    f"{list(_BLOSC_SHUFFLES)} is)"
                )
            chain.append("blosc")
        else:
            raise ValueError(
                f"{path}: the codec {name!r} is not supported: forebay decodes 'zstd' and 'blosc' "
                "on the CPU"
            )
    return big, chain


def _fill(meta: dict[str, Any], dtype: np.dtype[Any]) -> bytes:
    v = meta.get("fill_value")
    if isinstance(v, str) and v.startswith("0x"):
        return int(v, 16).to_bytes(dtype.itemsize, "big")[::-1]
    if v is None:
        v = 0
    names = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
    return np.asarray(
        names.get(v, v) if isinstance(v, str) else v, dtype.newbyteorder("<")
    ).tobytes()


def index_zarr(
    manifest_dir: str | os.PathLike[str], store_dir: str | os.PathLike[str], array: str
) -> Indexed:
    """Index a Zarr v3 array in place: one dataset row, the array.

    It is read window by window under `forebay.Grid`. The index records the array's chunk grid, data
    type, codecs and each chunk's byte range beside the manifest, and copies nothing. The array is a
    column named after it, of kind `Kind(Codec.ZARR, dtype, shape)`. Its windows are the plan's:
    `Plan(units=forebay.Grid(array, size=(...)))`.

    ```python
    indexed = forebay.index.zarr("data/era5-index", "data/era5.zarr", "t2m")
    plan = forebay.Plan(indexed.dataset, global_batch_size=16, seed=0,
                        units=forebay.Grid("t2m", size=(24, 64, 64)))
    ```

    Args:
        manifest_dir: The local directory to write the index into.
        store_dir: The Zarr store: a local directory.
        array: The array's path in the store (`""`: the store is the array).

    Returns:
        An `Indexed`: the array as `.dataset`, ready for `forebay.Plan`.

    Raises:
        ValueError: The store is not local or not Zarr v3, or its data type, chunk grid or codecs
            are ones the engine does not read (sharding, `transpose`, codecs other than `zstd` and
            `blosc` with LZ4 or Zstandard and byte or no shuffle)."""
    manifest_dir = path_str(manifest_dir)
    store_dir = path_str(store_dir)
    from forebay import Dataset
    from forebay.kinds import Kind, set_kinds
    from forebay.options import Codec, dtype_of
    from forebay.tools import _manifest as M
    from forebay.tools.index_files import index_table

    if "://" in store_dir or "://" in manifest_dir:
        raise ValueError("forebay.index.zarr reads a local store into a local index")
    path = os.path.abspath(os.path.join(store_dir, array))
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
    sep = (enc.get("configuration") or {}).get(
        "separator", "/" if enc.get("name") == "default" else "."
    )
    if enc.get("name") not in ("default", "v2"):
        raise ValueError(f"{path}: chunk key encoding {enc.get('name')!r} is not supported")
    names = [
        str(n) if n is not None else f"dim_{i}"
        for i, n in enumerate(meta.get("dimension_names") or [None] * len(shape))
    ]
    grid_n = [math.ceil(s / c) for s, c in zip(shape, chunks)]
    lens = np.full(int(np.prod(grid_n)), -1, np.int64)
    for i, coords in enumerate(np.ndindex(*grid_n)):
        key = (("c" + sep) if enc.get("name") == "default" else "") + sep.join(map(str, coords))
        try:
            lens[i] = os.path.getsize(os.path.join(path, key) if key else os.path.join(path, "c"))
        except FileNotFoundError:
            pass
    dest = location(manifest_dir)
    os.makedirs(dest, exist_ok=True)
    name = os.path.basename(path.rstrip("/")) or "array"
    ix = index_table(dest, {"source": [path]})
    # (the array's kind routes a Tensor of it under a Grid to the box engine)
    set_kinds(
        Dataset(dest),
        {name: Kind(Codec.ZARR, dtype=dtype_of(dtype, "index.zarr"), shape=tuple(shape))},
    )
    ix = replace(ix, manifest_path=M.current(os.path.join(dest, "_forebay")))
    np.save(os.path.join(dest, CHUNKS), lens)
    side = {
        "array": path,
        "name": name,
        "dims": names,
        "shape": shape,
        "chunks": chunks,
        "dtype": dtype.name,
        "big_endian": big,
        "codecs": codecs,
        "fill": _fill(meta, dtype).hex(),
        "key_encoding": enc.get("name"),
        "separator": sep,
    }
    with open(os.path.join(dest, SIDECAR), "w") as f:
        json.dump(side, f)
    return ix


def grid_windows(side: Mapping[str, Any], grid: Grid) -> tuple[list[int], list[int], list[int]]:
    """The (size, stride, origin count) per axis of `grid` over the array `side` describes.

    Raises:
        ValueError: `size` or `stride` does not have one entry per axis, an entry is not positive,
            or a window does not fit the array."""
    names, shape, name = list(side["dims"]), [int(n) for n in side["shape"]], side["name"]
    axes = f"{len(shape)} axes ({', '.join(names)})"
    if len(grid.size) != len(shape):
        raise ValueError(
            f"Grid({grid.column!r}): size has {len(grid.size)} entries but {name} has {axes}"
        )
    if grid.stride is not None and len(grid.stride) != len(shape):
        raise ValueError(
            f"Grid({grid.column!r}): stride has {len(grid.stride)} entries but {name} has {axes}"
        )
    size, stride, counts = [], [], []
    for k, (d, n) in enumerate(zip(names, shape)):
        want = grid.size[k]
        s = n if want is None else int(want)
        step = None if grid.stride is None else grid.stride[k]
        st = s if step is None else int(step)
        if s <= 0 or st <= 0:
            raise ValueError(
                f"Grid({grid.column!r}): axis {d!r} has size {s} and stride {st}: "
                "both must be positive"
            )
        if s > n:
            raise ValueError(
                f"Grid({grid.column!r}): a window of {s} along {d!r} does not fit the array's {n}"
            )
        size.append(s)
        stride.append(st)
        counts.append((n - s) // st + 1)
    return size, stride, counts


def grid_index(dataset: Any, grid: Grid) -> Any:
    """The dataset of `grid`'s windows over the array `dataset` indexes: one row per window.

    Each row holds its origin per axis as a column `origin_<axis>`. The dataset is built once beside
    the index, from the manifest alone, and reused.

    Raises:
        ValueError: `dataset` is not an index of `forebay.index.zarr` of `grid.column`, or as
            `grid_windows`."""
    import hashlib
    import shutil
    import tempfile

    import forebay
    from forebay.kinds import Kind, set_kinds
    from forebay.options import Codec, dtype_of
    from forebay.tools.index_files import index_table

    uri = dataset._root
    try:
        with open(os.path.join(uri, SIDECAR)) as f:
            side: dict[str, Any] = json.load(f)
    except FileNotFoundError:
        raise ValueError(
            f"forebay.Grid({grid.column!r}) cuts an array indexed by forebay.index.zarr "
            f"({uri} has no {SIDECAR})"
        ) from None
    if side["name"] != grid.column:
        raise ValueError(
            f"forebay.Grid({grid.column!r}): the dataset indexes the array {side['name']!r}"
        )
    size, stride, counts = grid_windows(side, grid)
    key = hashlib.sha1(json.dumps([side["array"], size, stride]).encode()).hexdigest()[:16]
    dest = os.path.join(uri, "_grid", key)
    if not os.path.exists(os.path.join(dest, SIDECAR)):
        os.makedirs(os.path.join(uri, "_grid"), exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=f".{key}-", dir=os.path.join(uri, "_grid"))
        n = int(np.prod(counts))
        origins = (
            np.indices(counts).reshape(len(counts), -1) * np.asarray(stride)[:, None]
            if n
            else np.zeros((len(counts), 0), np.int64)
        )
        cols = {f"origin_{d}": origins[k].astype(np.int64) for k, d in enumerate(side["dims"])}
        index_table(tmp, cols)
        set_kinds(
            forebay.Dataset(tmp),
            {
                side["name"]: Kind(
                    Codec.ZARR,
                    dtype=dtype_of(np.dtype(side["dtype"]), "Grid"),
                    shape=tuple(int(x) for x in side["shape"]),
                )
            },
        )
        shutil.copyfile(os.path.join(uri, CHUNKS), os.path.join(tmp, CHUNKS))
        with open(os.path.join(tmp, SIDECAR), "w") as f:
            json.dump({**side, "size": size, "stride": stride, "counts": counts}, f)
        try:
            os.rename(tmp, dest)
        except OSError:
            # Another process built it first: the same windows.
            shutil.rmtree(tmp, ignore_errors=True)
    return forebay.Dataset(dest)


def sidecar(pipe: Pipeline) -> dict[str, Any]:
    """The array description `forebay.index.zarr` wrote beside the pipeline's dataset.

    Raises:
        ValueError: The dataset is not an index of `forebay.index.zarr`."""
    uri = pipe.plan.dataset._root
    try:
        with open(os.path.join(uri, SIDECAR)) as f:
            side: dict[str, Any] = json.load(f)
    except FileNotFoundError:
        raise ValueError(
            "forebay: forebay.Tensor of a Zarr array reads a dataset indexed by forebay.index.zarr "
            f"({uri} has no {SIDECAR})"
        ) from None
    return side


@dataclass(frozen=True)
class Windowed:
    """The function of a pipeline whose engine is a window engine (`forebay.Tensor(<array>)`).

    The engine reads; it is never called.

    Attributes:
        name: The batch key of the windows.
        dtype: Their element type.
        shape: One window's shape.
    """

    name: str
    dtype: DType
    shape: tuple[int, ...]

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Raise: a window engine runs in the engine.

        Args:
            sample: The sample."""
        raise RuntimeError(
            "forebay: a window engine runs in the engine; it calls no Python per sample"
        )

    def label(self) -> str:
        """How the pipeline's repr names the engine."""
        return f"windows({self.name!r})"

    def keys(self) -> dict[str, str]:
        """Every batch key the engine writes, with what writes it."""
        return {self.name: f"the windows of array {self.name!r} (forebay.Tensor of the array)"}

    def declarations(self) -> dict[str, Output]:
        """The declarations (`forebay._outputs`) of its batch keys."""
        from forebay._outputs import Output, Place, Slicing

        return {self.name: Output(Slicing.SAMPLE, self.dtype, Place.OUTPUT)}


def iter_windows(pipe: Pipeline, engines: list[_Lane]) -> Generator[tuple[int, Any], None, None]:
    """Run a pipeline whose engine is a window engine.

    Args:
        pipe: A pipeline with a window engine.
        engines: Receives the engine, so the caller can close it.

    Yields:
        `(step, batch)` in plan order.
    """
    lane, batch_of = window_lane(pipe, engines)
    while True:
        step, b = _trace.next_batch(lane, batch_of)
        pipe._propose(step + 1)
        yield step, b


def window_lane(
    pipe: Pipeline, engines: list[_Lane], feed: Any = None
) -> tuple[Any, Callable[[Any], tuple[int, dict[str, Any]]]]:
    """The box engine of a pipeline's windows and the function that makes its batches.

    The engine is appended to `engines`.

    Args:
        pipe: A pipeline with a window engine.
        engines: Receives the engine, so the caller can close it.
        feed: A native join's shared feed (`_forebay.JoinFeed`): the engine takes its groups from it
            and reports its failures to the join.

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
    kw: dict[str, Any] = dict(
        seed=p.seed,
        dp_size=p.world_size,
        dp_rank=p.rank,
        shuffle=p.shuffle.value,
        io_limit=max(pipe._io_limit, 32),
        endpoint=p.dataset.endpoint,
        region=p.dataset.region,
        start_step=pipe._start_step or 0,
        threads=threads,
        lookahead=lookahead,
        max_batches_out=pipe._max_batches_out,
        on_failure=pipe._engine_policy(),
        failure_log=pipe._log_as(w.name),
        decoded_pool_mb=(pools.decoded_pool_mb or 0) if pools is not None else 0,
        device=pipe._device,
    )
    kw.update(pipe._spec_kw())
    lens = np.load(os.path.join(p.dataset._root, CHUNKS))
    array = (
        side["shape"],
        side["chunks"],
        np.dtype(side["dtype"]).itemsize,
        bool(side["big_endian"]),
        list(side["codecs"]),
        bytes.fromhex(side["fill"]),
        side["array"],
        side["key_encoding"],
        side["separator"],
        [int(x) for x in lens],
    )
    window = (side["size"], [0] * len(side["size"]), side["stride"], side["counts"])
    lane = _forebay.BoxLane.grid(
        p.dataset._root,
        p.local_batch_size,
        array,
        window,
        fields=_lane_fields(pipe),
        report_failures=feed is not None,
        feed=feed,
        **kw,
    )
    engines.append(lane)
    lib = pipe._lib

    def batch_of(got: Any) -> tuple[int, dict[str, Any]]:
        (
            step,
            (data,),
            (row_b, pos_b, epoch_b, draw_b),
            _,
            failures,
            valid,
            (_, zeroed),
            field_ts,
        ) = got
        # (the windows' bytes, viewed as the array's type: one window per row)
        b: dict[str, Any] = {w.name: lib.bytes_as(lib.wrap(data), w.dtype.value, w.shape)}
        b.update({n: lib.wrap(t) for n, t in field_ts})
        b.update(
            {
                Meta.ROW.value: np.frombuffer(row_b, np.int64),
                Meta.POSITION.value: np.frombuffer(pos_b, np.int64),
                Meta.EPOCH.value: np.frombuffer(epoch_b, np.int64),
                Meta.DRAW.value: np.frombuffer(draw_b, np.int64),
                Meta.FAILURES.value: int(failures),
                "_valid": int(valid),
            }
        )
        if zeroed:
            b[_ZEROED] = zeroed
        return step, b

    return lane, batch_of

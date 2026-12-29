"""Windows over a chunked array.

Covers `forebay.index.zarr`, `Plan(units=forebay.Patches(...))` and `forebay.Tensor(<array>)`.

A Zarr v3 array is indexed in place: the index records its chunk grid, codecs and each chunk's byte
range, and copies nothing. The plan's `forebay.Patches` cut it into windows, each a sample with its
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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay import _trace
from forebay._paths import location, path_str
from forebay.keys import _ZEROED, Meta
from forebay.options import DType

if TYPE_CHECKING:
    from forebay import Pipeline, _Lane
    from forebay.units import Patches
    from forebay._outputs import Output

#: The index's description of its array, beside the manifest.
SIDECAR = "_forebay_zarr.json"
#: Each chunk's stored bytes (-1: not stored), C order over the chunk grid.
CHUNKS = "_forebay_zarr_chunks.npy"


def array_name(dataset: Any) -> str | None:
    """The array `dataset` indexes in place (`forebay.index.zarr`), or `None` for other datasets."""
    try:
        with open(os.path.join(dataset._root, SIDECAR)) as f:
            return str(json.load(f)["name"])
    except (OSError, AttributeError):
        return None


def grid_windows(
    side: Mapping[str, Any], patches: Patches
) -> tuple[list[int], list[int], list[int]]:
    """The (size, stride, origin count) per axis of `patches` over the array `side` describes.

    Raises:
        ValueError: The patches are not a grid, their size or stride does not have one entry per
            axis, or a patch does not fit the array."""
    from forebay.units import Grid

    names, shape, name = list(side["dims"]), [int(n) for n in side["shape"]], side["name"]
    axes = f"{len(shape)} axes ({', '.join(names)})"
    if not isinstance(patches.at, Grid):
        raise ValueError(
            f"Patches({patches.size}): windows of the array {name!r} are placed on a grid: "
            "at=forebay.Grid()"
        )
    sizes = patches.size if isinstance(patches.size, tuple) else (patches.size,) * len(shape)
    given = patches.at.stride
    strides = given if isinstance(given, tuple) else (given,) * len(shape)
    if len(sizes) != len(shape):
        raise ValueError(f"Patches({patches.size}): {len(sizes)} sizes, but {name!r} has {axes}")
    if len(strides) != len(shape):
        raise ValueError(f"Grid(stride={given}): {len(strides)} entries, but {name!r} has {axes}")
    size, stride, counts = [], [], []
    for k, (d, n) in enumerate(zip(names, shape)):
        want, step = sizes[k], strides[k]
        s = n if want is None else int(want)
        st = s if step is None else int(step)
        if s > n:
            raise ValueError(
                f"Patches({patches.size}): a patch of {s} along {d!r} does not fit the array's {n}"
            )
        size.append(s)
        stride.append(st)
        counts.append((n - s) // st + 1)
    return size, stride, counts


def grid_index(dataset: Any, patches: Patches) -> Any:
    """The dataset of `patches`' windows over the array `dataset` indexes: one row per window.

    Each row holds its origin per axis as a column `origin_<axis>`. The dataset is built once beside
    the index, from the manifest alone, and reused.

    Raises:
        ValueError: As `grid_windows`."""
    import hashlib
    import shutil
    import tempfile

    import forebay
    from forebay.kinds import Kind, set_kinds
    from forebay.options import Codec, dtype_of
    from forebay.index._files import index_table

    uri = dataset._root
    with open(os.path.join(uri, SIDECAR)) as f:
        side: dict[str, Any] = json.load(f)
    size, stride, counts = grid_windows(side, patches)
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
        cols: dict[str, Any] = {
            f"origin_{d}": origins[k].astype(np.int64) for k, d in enumerate(side["dims"])
        }
        index_table(tmp, cols)
        set_kinds(
            forebay.Dataset(tmp),
            {
                side["name"]: Kind(
                    Codec.ZARR,
                    dtype=dtype_of(np.dtype(side["dtype"]), "Patches"),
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

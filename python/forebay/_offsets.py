"""Row-offset gathers (Fields(rows=)).

For each sample's anchor row, the rows anchor + delta for each delta, clamped to the anchor's group
(an episode of contiguous rows), with a padding mask: LeRobot's delta_timestamps for non-video keys
(states, action chunks), nuScenes / Argoverse sweeps.

    forebay.Fields("observation.state", rows=forebay.RowOffsets([-1, 0], group="episode_index"))
    forebay.Fields("action", rows=forebay.RowOffsets(range(16), group="episode_index"))
    # batch["action"] float32 [B, 16, D], batch["action_is_pad"] bool [B, 16]

`values`: an [N, ...] array aligned with the anchors' index (`key`: "unit" for video units, "row"
for row datasets); `groups`: [N] group ids (rows of a group contiguous); deltas in rows (LeRobot:
round(seconds x fps)).
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from forebay._typing import Batch, I64, NDArray
from forebay._arrays import cuda_device, library, wrap_like
from forebay.keys import is_pad_of

if TYPE_CHECKING:
    from forebay import _forebay


def bounds(groups: npt.ArrayLike) -> tuple[I64, I64]:
    """Return, per row, the `[start, end)` row range of its group.

    Args:
        groups: One group id per row; the rows of a group must be contiguous.

    Returns:
        `(start, end)`, two `int64 [N]` arrays.
    """
    g = np.asarray(groups)
    n = len(g)
    change = np.flatnonzero(np.diff(g) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    seg = np.repeat(np.arange(len(starts)), ends - starts)
    return starts[seg], ends[seg]


#: NumPy dtype names forebay's tensors carry; other dtypes are gathered for host batches only.
_DTYPES = frozenset(
    {"uint8", "int16", "uint16", "int32", "int64", "float16", "float32", "float64", "bool"}
)


def _exec(values: NDArray, deltas: Sequence[int], start: I64, end: I64) -> _forebay.OffsetsExec:
    """The Rust gather over `values` (C-contiguous; read in place: keep it alive with the exec)."""
    from forebay import _forebay

    row = values.shape[1:]
    flat = values.reshape(-1).view(np.uint8) if values.size else np.zeros(0, np.uint8)
    return _forebay.OffsetsExec(
        flat,
        [int(x) for x in row],
        values.itemsize * int(np.prod(row, dtype=np.int64)),
        values.dtype.name if values.dtype.name in _DTYPES else None,
        [int(d) for d in deltas],
        np.ascontiguousarray(start, np.int64),
        np.ascontiguousarray(end, np.int64),
    )


def _host(
    ex: _forebay.OffsetsExec, values: NDArray, anchors: NDArray, k: int
) -> tuple[NDArray, npt.NDArray[np.bool_]]:
    v, pad = ex.host(anchors)
    b = len(anchors)
    return (
        np.frombuffer(v, values.dtype).reshape(b, k, *values.shape[1:]),
        np.frombuffer(pad, np.bool_).reshape(b, k),
    )


def gather(
    values: npt.ArrayLike, anchors: npt.ArrayLike, deltas: Iterable[int], start: I64, end: I64
) -> tuple[NDArray, npt.NDArray[np.bool_]]:
    """Gather the rows at `anchor + delta`, clamped to each anchor's group, in Rust.

    This is LeRobot's `delta_window`.

    Args:
        values: Array `[N, ...]` to gather from.
        anchors: `[B]` anchor rows.
        deltas: `K` offsets in rows.
        start: Per-row group start, from `bounds`.
        end: Per-row group end (exclusive), from `bounds`.

    Returns:
        `(values, pad)`: the values at the clamped rows `[B, K, ...]`, and a bool mask `[B, K]` that
        is true where the requested row fell outside the group.
    """
    vals = np.ascontiguousarray(values)
    d = list(deltas)
    return _host(
        _exec(vals, d, start, end),
        vals,
        np.ascontiguousarray(anchors, np.int64).reshape(-1),
        len(d),
    )


class Offsets:
    """Map stage behind `Fields(rows=)`: add the rows around each sample's anchor.

    Adds `batch[out]` (`[B, K, ...]`, one entry per delta, in the batch's array library and on its
    device: NumPy on the CPU path) and
    `batch[out + "_is_pad"]` (bool `[B, K]`, true where the row fell outside the anchor's group and
    was clamped).

    Args:
        values: Array `[N, ...]` aligned with the anchors' index.
        deltas: Offsets in rows (LeRobot: `round(seconds x fps)`).
        groups: `[N]` group ids, rows of a group contiguous (an episode). `None`: one group.
        key: Batch column holding the anchor rows: `"unit"` for video units, `"row"` for row
            datasets.
        out: Output column name.
        positions: Each anchor's index into `values`, by the anchor (`batch[key]`) itself: `values`
            in another order than the anchors' index, such as a dataset's rows in logical episode
            order. `None`: the anchor is the index.

    Raises:
        ValueError: `groups` does not have one id per row of `values`.
    """

    def __init__(
        self,
        values: npt.ArrayLike,
        deltas: Iterable[int],
        groups: npt.ArrayLike | None = None,
        key: str = "unit",
        out: str = "offsets",
        positions: npt.ArrayLike | None = None,
    ) -> None:
        self.values = np.asarray(values)
        self.deltas = tuple(int(d) for d in deltas)
        n = len(self.values)
        g = np.zeros(n, np.int64) if groups is None else np.asarray(groups)
        if len(g) != n:
            raise ValueError(f"offsets: {len(g)} group ids for {n} rows")
        self.start, self.end = bounds(g)
        self.key, self.out = key, out
        self.positions = None if positions is None else np.ascontiguousarray(positions, np.int64)
        # Built on first use: a Rust object does not pickle.
        self._exec: _forebay.OffsetsExec | None = None

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["_exec"] = None
        return d

    def on_rows(self, rows: npt.ArrayLike) -> "Offsets":
        """This stage for a dataset whose row `i` is this one's row `rows[i]`."""
        at = np.asarray(rows, np.int64)
        out = copy.copy(self)
        out.positions = at if self.positions is None else self.positions[at]
        return out

    def writes(self) -> tuple[str, ...]:
        """The keys the stage adds to the batch: the values and their padding mask."""
        return (self.out, is_pad_of(self.out))

    def __call__(self, batch: Batch) -> Batch:
        """Return `batch` with the gathered rows and their padding mask added.

        The outputs follow the batch's arrays: on the device of its first PyTorch / JAX / CuPy array
        (`to_torch`, `to_jax`), else NumPy arrays (`to_numpy()`, `to_dlpack`, the CPU path: no array
        library is imported).
        """
        anchors = np.ascontiguousarray(np.asarray(batch[self.key]).reshape(-1), np.int64)
        if self.positions is not None:
            anchors = self.positions[anchors]
        if self._exec is None:
            self.values = np.ascontiguousarray(self.values)
            self._exec = _exec(self.values, self.deltas, self.start, self.end)
        out = dict(batch)
        like = next((x for x in batch.values() if library(x) in ("torch", "jax", "cupy")), None)
        dev = cuda_device(like) if like is not None else None
        if dev is not None and self.values.dtype.name in _DTYPES:
            # Gathered on the host, one pinned upload on the stage's stream.
            dv, dpad = self._exec.device(anchors, dev)
            out[self.out], out[is_pad_of(self.out)] = wrap_like(dv, like), wrap_like(dpad, like)
            return out
        v, pad = _host(self._exec, self.values, anchors, len(self.deltas))
        out[self.out] = _as_like(v, like)
        out[is_pad_of(self.out)] = _as_like(pad, like)
        return out


def _as_like(a: np.ndarray, like: object) -> Any:
    """Host array `a` as an array of `like`'s library on its device (None: `a` itself, NumPy)."""
    lib = library(like)
    if like is None or lib not in ("torch", "jax", "cupy"):
        return a
    if lib == "torch":
        import torch

        assert isinstance(like, torch.Tensor)
        return torch.as_tensor(a).to(like.device, non_blocking=True)
    if lib == "jax":
        import jax

        arr: Any = like
        return jax.device_put(a, next(iter(arr.devices())))
    import cupy

    cp: Any = like
    with cp.device:
        return cupy.asarray(a)

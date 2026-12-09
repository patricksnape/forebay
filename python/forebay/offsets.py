"""Row-offset gathers (Pipeline.offsets).

For each sample's anchor row, the rows anchor + delta for each delta, clamped to the anchor's group
(an episode of contiguous rows), with a padding mask: LeRobot's delta_timestamps for non-video keys
(states, action chunks), nuScenes / Argoverse sweeps.

    pipe.offsets(state, deltas=[-1, 0], groups=episode_index, out="observation.state")
    pipe.offsets(action, deltas=range(16), groups=episode_index, out="action")
    # batch["action"] float32 [B, 16, D], batch["action_is_pad"] bool [B, 16]

`values`: an [N, ...] array aligned with the anchors' index (`key`: "unit" for video units, "row"
for row datasets); `groups`: [N] group ids (rows of a group contiguous); deltas in rows (LeRobot:
round(seconds x fps)).
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import numpy.typing as npt

from forebay._typing import Batch, I64, NDArray
from forebay.arrays import library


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


def gather(values: npt.ArrayLike, anchors: npt.ArrayLike, deltas: Iterable[int], start: I64,
           end: I64) -> tuple[NDArray, npt.NDArray[np.bool_]]:
    """Gather the rows at `anchor + delta`, clamped to each anchor's group (LeRobot `delta_window`).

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
    a = np.asarray(anchors, np.int64)[:, None]
    q = a + np.asarray(list(deltas), np.int64)[None]
    lo, hi = start[a[:, 0]][:, None], end[a[:, 0]][:, None]
    pad = (q < lo) | (q >= hi)
    return np.asarray(values)[np.clip(q, lo, hi - 1)], pad


class Offsets:
    """Map stage behind `Pipeline.offsets`: add the rows around each sample's anchor.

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

    Raises:
        ValueError: `groups` does not have one id per row of `values`.
    """

    def __init__(self, values: npt.ArrayLike, deltas: Iterable[int], groups: npt.ArrayLike | None = None,
                 key: str = "unit", out: str = "offsets") -> None:
        self.values = np.asarray(values)
        self.deltas = tuple(int(d) for d in deltas)
        n = len(self.values)
        g = np.zeros(n, np.int64) if groups is None else np.asarray(groups)
        if len(g) != n:
            raise ValueError(f"offsets: {len(g)} group ids for {n} rows")
        self.start, self.end = bounds(g)
        self.key, self.out = key, out

    def __call__(self, batch: Batch) -> Batch:
        """Return `batch` with the gathered rows and their padding mask added.

        The outputs follow the batch's arrays: on the device of its first PyTorch / JAX / CuPy array
        (`to_torch`, `to_jax`), else NumPy arrays (`to_numpy()`, `to_dlpack`, the CPU path: no array
        library is imported).
        """
        anchors = np.asarray(batch[self.key]).reshape(-1)
        v, pad = gather(self.values, anchors, self.deltas, self.start, self.end)
        out = dict(batch)
        like = next((x for x in batch.values() if library(x) in ("torch", "jax", "cupy")), None)
        out[self.out] = _as_like(v, like)
        out[f"{self.out}_is_pad"] = _as_like(pad, like)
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

        arr: Any = like  # (a jax.Array: typed by the optional dependency, not here)
        return jax.device_put(a, next(iter(arr.devices())))
    import cupy

    cp: Any = like  # (a cupy array)
    with cp.device:
        return cupy.asarray(a)

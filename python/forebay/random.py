"""Keyed randomness: every random draw of a stage is a pure function of one 64-bit draw key per sample.

A draw key folds the plan seed and the sample's use into one 64-bit value: `batch["draw"]` holds it, as an int64
bit pattern. It is the same for any rank layout, thread count or resume, and it differs between plan seeds. With
`Plan(draws=)` it is the same for every use of a row, or of a row in an epoch.

`uniform(draws, op, k)` is the `k`-th draw of operation `op` for each key:

    uniform(draw, op, k) = (mix(draw ^ mix(opkey)) >> 11) / 2^53
    opkey                = ((op << 8) | k) * 0x632BE59BD9B4E019      (mod 2^64)
    mix(x)               = splitmix64's finaliser: x += 0x9E3779B97F4A7C15, then two xor-shift-multiply
                           rounds (30, 0xBF58476D1CE4E5B9; 27, 0x94D049BB133111EB) and a final x ^ x >> 31

The built-in stages (`forebay._forebay.DrawOp`) use op ids below 256. Code of your own uses ids from 256 up,
and `k` below 256. The Rust engine (`forebay_plan::augment::uniform`) and the Triton kernels
(`forebay.kernels.rand.uniform`) compute the same values bit for bit.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast, overload

import numpy as np
import numpy.typing as npt

from forebay._typing import F64, I64, Batch, NDArray
from forebay.options import Draws

_G, _C1, _C2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_MASK = 0xFFFFFFFFFFFFFFFF


def _mix(x: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    """splitmix64's finaliser on a uint64 array (array arithmetic wraps mod 2^64 silently)."""
    x = x + _G
    x = (x ^ (x >> _S30)) * _C1
    x = (x ^ (x >> _S27)) * _C2
    return x ^ (x >> _S31)


def _mix_int(x: int) -> int:
    """_mix on a Python int (mod 2^64)."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def batch_draws(batch: Batch) -> Any:
    """Return each sample's draw key: `batch["draw"]`, the key every built-in stage draws its random parameters from.

    A pipeline's batches carry it; a batch made by hand takes its keys from [`draw_keys`][forebay.random.draw_keys].

    Args:
        batch: The batch.

    Raises:
        KeyError: The batch has no `draw` key.
    """
    if "draw" not in batch:
        raise KeyError("forebay: the batch has no 'draw' key: a pipeline's batches carry it; for a batch made by "
                       "hand, set batch['draw'] = forebay.random.draw_keys(seed, positions)")
    return batch["draw"]


def draw_keys(seed: int, positions: Any, draws: Draws = Draws.PER_USE, units: Any = None,
              epochs: Any = None) -> I64:
    """Return the draw keys a pipeline gives the samples at `positions`: `batch["draw"]`.

    A draw key folds the plan seed and the sample's use into one 64-bit key. Per use (the default) the use is the
    sample's stream position; per epoch or per row it is its unit (the row, or the clip's unit) and epoch, so the
    uses that draw the same share a key ([`Plan(draws=)`][forebay.Plan]).

    Args:
        seed: The plan seed.
        positions: The samples' stream positions.
        draws: Which uses share draws.
        units: Each sample's unit (its row, or its clip's unit). Needed per epoch and per row.
        epochs: Each sample's epoch. Needed per epoch.

    Returns:
        int64 keys, one per position (their bits are the unsigned 64-bit key).

    Raises:
        ValueError: `units` or `epochs` is missing where `draws` needs it.
    """
    from forebay import _forebay

    pos = np.asarray(positions, np.int64).reshape(-1)
    if draws is not Draws.PER_USE and units is None:
        raise ValueError(f"forebay.random.draw_keys: {draws!r} keys by unit: give units=")
    if draws is Draws.PER_EPOCH and epochs is None:
        raise ValueError("forebay.random.draw_keys: Draws.PER_EPOCH keys by epoch: give epochs=")
    u = np.zeros_like(pos) if units is None else np.asarray(units, np.int64).reshape(-1)
    e = np.zeros_like(pos) if epochs is None else np.asarray(epochs, np.int64).reshape(-1)
    return np.frombuffer(_forebay.draw_keys(draws.value, int(seed) & 0xFFFFFFFFFFFFFFFF, u, e, pos), np.int64)


def _keys(draws: Sequence[int] | NDArray) -> npt.NDArray[np.uint64]:
    """The draw keys as a flat uint64 array (an int64 bit pattern keeps its bits)."""
    a = np.asarray(draws)
    if a.dtype != np.uint64:
        a = a.astype(np.int64).astype(np.uint64)
    return a.reshape(-1)


@overload
def uniform(draws: int | np.integer[Any], op: int, k: int) -> float: ...
@overload
def uniform(draws: Sequence[int] | NDArray, op: int, k: int) -> F64: ...
def uniform(draws: int | np.integer[Any] | Sequence[int] | NDArray, op: int, k: int) -> float | F64:
    """Draw `U[0, 1)` per draw key, keyed by `(draw key, op, k)` (splitmix64).

    Called ~80 times per batch by the augment stages: constants are prebuilt and no errstate context is
    entered, which took it from 59 to a few us per call.

    Args:
        draws: The draw key(s) of the sample(s): `batch["draw"]`, or a Python int (negative values are int64 bit patterns).
        op: Draw op id (`DrawOp`; ids from 256 up are yours).
        k: Index of the draw within the op.

    Returns:
        A float for an integer key, else a float64 array shaped like `draws`.
    """
    mk = _mix_int(((op << 8) | k) * 0x632BE59BD9B4E019 & _MASK)
    if isinstance(draws, (int, np.integer)) or not np.ndim(draws):
        return (_mix_int((int(cast("int", draws)) & _MASK) ^ mk) >> 11) / float(1 << 53)
    if len(draws) <= 16:  # (a batch: Python ints beat numpy's per-ufunc cost on a few values)
        return np.array([(_mix_int((int(q) & _MASK) ^ mk) >> 11) / float(1 << 53) for q in draws], np.float64)
    x = _mix(_keys(draws) ^ np.uint64(mk))
    return (x >> _S11).astype(np.float64) / float(1 << 53)


@overload
def normal(draws: int | np.integer[Any], op: int, k: int) -> float: ...
@overload
def normal(draws: Sequence[int] | NDArray, op: int, k: int) -> F64: ...
def normal(draws: int | np.integer[Any] | Sequence[int] | NDArray, op: int, k: int) -> float | F64:
    """Draw a standard normal per draw key: Box-Muller of `uniform(draws, op, k)` and `uniform(draws, op, k + 1)`.

    The first uniform is clamped to at least 1e-300.

    Args:
        draws: The draw key(s) of the sample(s), as for `uniform`.
        op: Draw op id.
        k: Index of the first of the two draws.

    Returns:
        A float for an integer key, else a float64 array shaped like `draws`.
    """
    u1 = np.maximum(uniform(draws, op, k), 1e-300)
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * uniform(draws, op, k + 1))
    return float(z) if np.ndim(z) == 0 else cast("F64", z)

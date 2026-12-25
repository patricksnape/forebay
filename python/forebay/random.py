"""Random numbers that depend only on the sample, so that a run can be reproduced and resumed.

Every sample has a draw key, `batch["draw"]` or `sample["draw"]`. The same key always gives the same
numbers, whatever the number of threads or GPUs. Use it in your own functions, in place of a global
random generator:

```python
def add_noise(sample):
    rng = forebay.random.Random(sample["draw"])
    x = decode(sample["x"])
    return {"x": x + 0.1 * rng.normal(size=x.shape)}
```

For whole batches, `uniform(draws, op, k)` gives one number per sample. `op` tells your operations
apart: use numbers from 256, since forebay uses those below. `k` tells apart the draws of one
operation, from 0 to 255. [Randomness](../concepts/randomness.md) explains which uses of a row share
a key.

The Rust engine and the Triton kernels compute exactly the same numbers:

    uniform(draw, op, k) = (mix(draw ^ mix(opkey)) >> 11) / 2^53
    opkey                = ((op << 8) | k) * 0x632BE59BD9B4E019      (mod 2^64)
    mix(x)               = splitmix64's finaliser: x += 0x9E3779B97F4A7C15, then two
                           xor-shift-multiply rounds (30, 0xBF58476D1CE4E5B9;
                           27, 0x94D049BB133111EB) and a final x ^ x >> 31
"""

from __future__ import annotations

import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any, cast, overload

import numpy as np
import numpy.typing as npt

from forebay._typing import F64, I64, Batch, NDArray
from forebay.options import Draws

_G, _C1, _C2 = (
    np.uint64(0x9E3779B97F4A7C15),
    np.uint64(0xBF58476D1CE4E5B9),
    np.uint64(0x94D049BB133111EB),
)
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
    """Return each sample's draw key, `batch["draw"]`.

    Every built-in stage draws its random parameters from it.

    A pipeline's batches carry it; a batch made by hand takes its keys from
    [`draw_keys`][forebay.random.draw_keys].

    Args:
        batch: The batch.

    Raises:
        KeyError: The batch has no `draw` key.
    """
    if "draw" not in batch:
        raise KeyError(
            "forebay: the batch has no 'draw' key: a pipeline's batches carry it; "
            "for a batch made by hand, set "
            "batch['draw'] = forebay.random.draw_keys(seed, positions)"
        )
    return batch["draw"]


def salted(draws: Any, salt: int) -> I64:
    """The draw keys of the random group whose salt is `salt` (0: `draws`, the samples' own)."""
    keys = np.asarray(draws, np.int64)
    return keys if not salt else (keys.view(np.uint64) ^ np.uint64(salt)).view(np.int64)


def draw_keys(
    seed: int, positions: Any, draws: Draws = Draws.PER_USE, units: Any = None, epochs: Any = None
) -> I64:
    """Return the draw keys a pipeline gives the samples at `positions`: `batch["draw"]`.

    A draw key folds the plan seed and the sample's use into one 64-bit key. Per use (the default)
    the use is the sample's stream position; per epoch or per row it is its unit (the row, or the
    clip's unit) and epoch, so the uses that draw the same share a key
    ([`Plan(draws=)`][forebay.Plan]).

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
    return np.frombuffer(
        _forebay.draw_keys(draws.value, int(seed) & 0xFFFFFFFFFFFFFFFF, u, e, pos), np.int64
    )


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

    Args:
        draws: The draw key(s) of the sample(s): `batch["draw"]`, or a Python int (negative values
            are int64 bit patterns).
        op: Draw op id (`DrawOp`; ids from 256 up are yours).
        k: Index of the draw within the op.

    Returns:
        A float for an integer key, else a float64 array shaped like `draws`.
    """
    mk = _mix_int(((op << 8) | k) * 0x632BE59BD9B4E019 & _MASK)
    if isinstance(draws, (int, np.integer)) or not np.ndim(draws):
        return (_mix_int((int(cast("int", draws)) & _MASK) ^ mk) >> 11) / float(1 << 53)
    # Python ints beat numpy's per-ufunc cost on few values.
    if len(draws) <= 16:
        return np.array(
            [(_mix_int((int(q) & _MASK) ^ mk) >> 11) / float(1 << 53) for q in draws], np.float64
        )
    x = _mix(_keys(draws) ^ np.uint64(mk))
    return (x >> _S11).astype(np.float64) / float(1 << 53)


@overload
def normal(draws: int | np.integer[Any], op: int, k: int) -> float: ...
@overload
def normal(draws: Sequence[int] | NDArray, op: int, k: int) -> F64: ...
def normal(draws: int | np.integer[Any] | Sequence[int] | NDArray, op: int, k: int) -> float | F64:
    """Draw a standard normal per draw key.

    It is Box-Muller of `uniform(draws, op, k)` and `uniform(draws, op, k + 1)`. The first uniform
    is clamped to at least 1e-300.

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


#: The first op id of a `Random`'s draws: its n-th draw is
#: `uniform(draw, RANDOM_OP + n // 256, n % 256)`. Ids 256 to `RANDOM_OP - 1` are free for callers.
RANDOM_OP = 1 << 16

#: Held while `Random.seeded` seeds and uses the process's global generators.
_GLOBAL_RNG_LOCK = threading.Lock()


def _bits(keys: npt.NDArray[np.uint64], start: int, count: int) -> npt.NDArray[np.uint64]:
    """A `Random`'s raw 64 bits of draws `start .. start + count` per key: `(len(keys), count)`."""
    n = np.arange(start, start + count, dtype=np.uint64)
    # ((op << 8) | k), wrapping mod 2^64.
    opkeys = (np.uint64(RANDOM_OP << 8) + n) * np.uint64(0x632BE59BD9B4E019)
    return _mix(keys[:, None] ^ _mix(opkeys)[None, :])


class Random:
    """Random numbers for one sample or for a batch, from its draw key.

    ```python
    def jitter(batch):  # a .map function
        rng = forebay.random.Random(batch["draw"])
        brightness = rng.uniform(0.8, 1.2)  # one number per sample
        batch["image"] = batch["image"] * brightness[:, None, None, None]
        return batch
    ```

    Each call returns new numbers. A sample gets the same sequence on every machine, with any number
    of threads or GPUs, after a resume, and in [`Pipeline.item_at`][forebay.Pipeline.item_at].

    To make another library reproducible in the same way, pass it
    [`seed`][forebay.random.Random.seed], [`numpy`][forebay.random.Random.numpy],
    [`torch`][forebay.random.Random.torch] or [`jax`][forebay.random.Random.jax]. For code that uses
    a global generator, such as torchvision's transforms, use
    [`seeded`][forebay.random.Random.seeded].

    Args:
        draw: One sample's key, `sample["draw"]`, or a batch's keys, `batch["draw"]`."""

    def __init__(self, draw: int | np.integer[Any] | Sequence[int] | NDArray) -> None:
        self._one = isinstance(draw, (int, np.integer)) or not np.ndim(draw)
        keys = [int(cast("int", draw))] if self._one else draw
        self._keys = _keys(cast("Sequence[int] | NDArray", keys))
        self._n = 0

    def _next(self, count: int) -> npt.NDArray[np.uint64]:
        out = _bits(self._keys, self._n, count)
        self._n += count
        return out

    def _shape(self, size: int | Sequence[int] | None) -> tuple[int, ...]:
        return (
            ()
            if size is None
            else (int(size),)
            if isinstance(size, (int, np.integer))
            else tuple(int(s) for s in size)
        )

    def _uniforms(self, shape: tuple[int, ...]) -> F64:
        m = int(np.prod(shape, dtype=np.int64))
        u = (self._next(m) >> _S11).astype(np.float64) / float(1 << 53)
        return u.reshape((() if self._one else (len(self._keys),)) + shape)

    def _out(self, x: NDArray) -> Any:
        return x.item() if x.ndim == 0 else x

    def uniform(
        self, low: float = 0.0, high: float = 1.0, size: int | Sequence[int] | None = None
    ) -> Any:
        """Draw uniform values in `[low, high)`.

        Args:
            low: The lower bound.
            high: The upper bound (excluded).
            size: The shape drawn per sample. `None` draws one value.

        Returns:
            A float for one sample and `size=None`, else a float64 array: `size`, with a leading
            batch axis for a batch."""
        return self._out(low + (high - low) * self._uniforms(self._shape(size)))

    def normal(
        self, loc: float = 0.0, scale: float = 1.0, size: int | Sequence[int] | None = None
    ) -> Any:
        """Draw normal values (Box-Muller of two uniforms each).

        Args:
            loc: The mean.
            scale: The standard deviation.
            size: The shape drawn per sample. `None` draws one value.

        Returns:
            As [`uniform`][forebay.random.Random.uniform]."""
        shape = self._shape(size)
        u = self._uniforms(shape + (2,))
        z = np.sqrt(-2.0 * np.log(np.maximum(u[..., 0], 1e-300))) * np.cos(2.0 * np.pi * u[..., 1])
        return self._out(loc + scale * z)

    def integers(
        self, low: int, high: int | None = None, size: int | Sequence[int] | None = None
    ) -> Any:
        """Draw integers in `[low, high)`, or `[0, low)` without `high`.

        Args:
            low: The lower bound, or the upper bound without `high`.
            high: The upper bound (excluded).
            size: The shape drawn per sample. `None` draws one value.

        Returns:
            An int for one sample and `size=None`, else an int64 array shaped as `uniform`'s.

        Raises:
            ValueError: The range is empty."""
        lo, hi = (0, int(low)) if high is None else (int(low), int(high))
        if hi <= lo:
            raise ValueError(f"Random.integers: an empty range [{lo}, {hi})")
        x = lo + np.floor(self._uniforms(self._shape(size)) * (hi - lo)).astype(np.int64)
        return self._out(np.minimum(x, hi - 1))

    def choice(self, n: int, size: int | Sequence[int] | None = None) -> Any:
        """Draw indices into `n` items, with replacement.

        Args:
            n: The number of items.
            size: The shape drawn per sample. `None` draws one index.

        Returns:
            As [`integers`][forebay.random.Random.integers]."""
        return self.integers(n, size=size)

    def permutation(self, n: int) -> Any:
        """Draw a permutation of `range(n)`.

        Args:
            n: The length.

        Returns:
            An int64 array: `(n,)`, or `(B, n)` for a batch."""
        return np.argsort(self._uniforms((int(n),)), axis=-1, kind="stable").astype(np.int64)

    def seed(self, bits: int = 63) -> Any:
        """Draw an integer seed for another library's generator.

        Args:
            bits: The seed's width: 63 (non-negative, for anything that takes a Python int:
                Albumentations, `numpy.random.default_rng`, `torch.manual_seed`), or 32 for those
                that need it (`numpy.random.seed`, OpenCV's `cv2.setRNGSeed`).

        Returns:
            An int for one sample, else an int64 array (one seed per sample).

        Raises:
            ValueError: `bits` is not between 1 and 63."""
        if not 1 <= bits <= 63:
            raise ValueError("Random.seed(bits=): between 1 and 63")
        x = (self._next(1)[:, 0] >> np.uint64(64 - bits)).astype(np.int64)
        return int(x[0]) if self._one else x

    def _single(self, what: str) -> None:
        if not self._one:
            raise ValueError(
                f"Random.{what}: one generator per sample: use Random(sample's draw) for each, or "
                "Random(batch['draw']).seed() for one seed per sample"
            )

    def numpy(self) -> np.random.Generator:
        """Return a NumPy `Generator` seeded from the next draw (one sample's).

        Returns:
            `numpy.random.default_rng(self.seed())`.

        Raises:
            ValueError: This `Random` holds a batch."""
        self._single("numpy()")
        return np.random.default_rng(self.seed())

    def torch(self, device: Any = "cpu") -> Any:
        """Return a `torch.Generator` on `device`, seeded from the next draw (one sample's).

        Args:
            device: The generator's device.

        Returns:
            The generator, for functions that take `generator=`.

        Raises:
            ValueError: This `Random` holds a batch."""
        import torch

        self._single("torch()")
        g = torch.Generator(device=device)
        g.manual_seed(self.seed())
        return g

    def jax(self) -> Any:
        """Return JAX random keys from the next draw: one key, or a key array, one per sample.

        The key's data is the draw's 64 bits (threefry2x32), so it needs no 64-bit JAX mode.

        Returns:
            A `jax.random` key, or a key array of shape `(B,)`."""
        import jax
        import jax.numpy as jnp

        x = self._next(1)[:, 0]
        data = np.stack(
            [(x >> np.uint64(32)).astype(np.uint32), (x & np.uint64(0xFFFFFFFF)).astype(np.uint32)],
            -1,
        )
        keys = jax.random.wrap_key_data(jnp.asarray(data, jnp.uint32), impl="threefry2x32")
        return keys[0] if self._one else keys

    @contextmanager
    def seeded(self) -> Generator[None]:
        """Seed the process's global generators from the next draw for the block, then restore them.

        Within the block, torch's generators (when torch is imported: CPU and every initialised CUDA
        device), `numpy.random`'s and `random`'s draw from this sample's seed, so code that draws
        from them (torchvision's random transforms, `torch.rand`, `np.random.*`) gives the same
        values for the sample on every run. The block holds a process-wide lock, as the global
        generators are shared by every thread: blocks on worker threads run one at a time.

        Raises:
            ValueError: This `Random` holds a batch."""
        import random as _random
        import sys

        self._single("seeded()")
        s = self.seed()
        with _GLOBAL_RNG_LOCK:
            torch = sys.modules.get("torch")
            cuda = torch is not None and torch.cuda.is_initialized()
            saved = (
                _random.getstate(),
                np.random.get_state(),
                torch.random.get_rng_state() if torch is not None else None,
                torch.cuda.get_rng_state_all() if torch is not None and cuda else None,
            )
            _random.seed(s)
            np.random.seed(s & 0xFFFFFFFF)
            if torch is not None:
                # (CUDA's only once initialised: a seed queued for later would outlive the block)
                torch.random.default_generator.manual_seed(s)
                if cuda:
                    torch.cuda.manual_seed_all(s)
            try:
                yield
            finally:
                _random.setstate(saved[0])
                np.random.set_state(saved[1])
                if torch is not None:
                    torch.random.set_rng_state(saved[2])
                    if saved[3] is not None:
                        torch.cuda.set_rng_state_all(saved[3])

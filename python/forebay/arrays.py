"""Arrays across libraries.

forebay's built-in stages take any DLPack array (PyTorch, JAX, CuPy) and return forebay tensors that
Rust allocated and wrote; `wrap_like` hands one to the caller's library zero-copy (its `from_dlpack`
makes the consumer's stream wait for forebay's work).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy.typing as npt

from forebay._typing import Array, DLPack
from forebay.options import DTypeArg


def cuda_device(x: Any) -> int | None:  # (x: any object; a non-array gives None)
    """The CUDA device of a DLPack array.

    Args:
        x: Any object; a non-array gives `None`.

    Returns:
        The CUDA device ordinal, or `None` (host memory, or not an array).
    """
    try:
        kind, idx = x.__dlpack_device__()
    except (AttributeError, TypeError):
        return None
    return int(idx) if int(kind) == 2 else None


def dtype_name(d: DTypeArg | None) -> str:
    """A dtype of any library (or its name) as forebay's name (`"float32"`, `"bfloat16"`, ...).

    Args:
        d: A NumPy / JAX / PyTorch dtype or a dtype name. `None`: `"float32"`.
    """
    if d is None:
        return "float32"
    if isinstance(d, str):
        return d
    name = getattr(d, "name", None)  # (NumPy / JAX dtypes)
    if isinstance(name, str):
        return name
    return str(d).removeprefix("torch.")


def library(x: object) -> str:
    """The array library of `x` (`"torch"`, `"jax"`, `"cupy"`, `"numpy"`, `"forebay"`).

    Args:
        x: An array; the library is its type's top-level module (`jaxlib` counts as `"jax"`).
    """
    root = type(x).__module__.split(".")[0]
    return "jax" if root in ("jax", "jaxlib") else root


def wrap_like(t: DLPack, like: object) -> Array:
    """Forebay tensor `t` as an array of `like`'s library, zero-copy.

    Args:
        t: A forebay tensor (a DLPack producer), consumed.
        like: An array of the target library. If it is itself a forebay tensor, `t` is returned
            as is (`Pipeline.to_dlpack`).

    Returns:
        `t` as a PyTorch, JAX or CuPy array.

    Raises:
        TypeError: `like` is of an unsupported library.
    """
    lib = library(like)
    if lib == "forebay":
        return t
    if lib == "torch":
        from torch.utils.dlpack import from_dlpack  # (torch.from_dlpack, which its stubs do not export)

        return from_dlpack(t)
    if lib == "jax":
        import jax.dlpack

        return jax.dlpack.from_dlpack(t)
    if lib == "cupy":
        import cupy

        return cupy.from_dlpack(t)
    raise TypeError(f"forebay: arrays of {type(like).__module__}.{type(like).__name__} are not supported")


class Library:
    """How a pipeline hands batches to an array library (`Pipeline.to_torch` / `to_jax`).

    forebay tensors are wrapped zero-copy, small per-batch metadata become host or device arrays.
    This is the base class of the adapters; get one with [`adapter`][forebay.arrays.adapter].

    Args:
        device: The CUDA device ordinal.

    Attributes:
        name: The library's name.
        overlap: Whether the library exposes CUDA streams, so map stages can run ahead on a side stream.
        index: The CUDA device ordinal.
    """

    name = ""
    overlap = False

    def __init__(self, device: int) -> None:
        self.index = int(device)

    def wrap(self, t: DLPack) -> Array:
        """A forebay tensor as this library's device array (zero-copy, ordered after its ready event).

        Args:
            t: The forebay tensor, consumed.
        """
        raise NotImplementedError

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """A small host array (per-sample metadata).

        Args:
            a: The data.
            dtype: The dtype's name. `None`: the data's.
        """
        raise NotImplementedError

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """A small host array copied to the pipeline's GPU.

        Args:
            a: The data.
            dtype: The dtype's name. `None`: the data's.
        """
        raise NotImplementedError

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """`uint8` device bytes reinterpreted as `dtype` with shape `[-1, *shape]`.

        Args:
            x: The `uint8` device array.
            dtype: The target dtype's name.
            shape: The shape of one element of the result.
        """
        raise NotImplementedError

    def to_float(self, x: Array) -> Array:
        """`x` as `float32`.

        Args:
            x: A device array.
        """
        raise NotImplementedError

    def clip(self, x: Array, lo: float, hi: float) -> Array:
        """`x` clamped to `[lo, hi]` (in place where the library allows it).

        Args:
            x: A device array.
            lo: The lower bound.
            hi: The upper bound.
        """
        raise NotImplementedError

    def is_array(self, x: object) -> bool:
        """Whether `x` is an array of this library.

        Args:
            x: Any object.
        """
        raise NotImplementedError

    def copy(self, x: Array) -> Array:
        """An own copy of a (possibly pooled, forebay-owned) array.

        Args:
            x: The array to copy.
        """
        raise NotImplementedError

    def synchronize(self) -> None:
        """Wait for the GPU work queued so far."""
        raise NotImplementedError

    def device_nbytes(self, x: Array) -> int:
        """Bytes of `x` on the GPU (0 for host arrays).

        Args:
            x: An array.
        """
        raise NotImplementedError

    def release_cache(self) -> None:
        """Return the library's cached device memory to the driver (between tuning trials)."""

    def finish(self, item: Any) -> Any:
        """A delivered `(step, batch)` as the caller receives it, after every stage.

        Args:
            item: The delivered `(step, batch)`. `NumpyLibrary` copies its arrays to the host.
        """
        return item


class TorchLibrary(Library):
    """PyTorch: `torch.Tensor`s on `cuda:device`; map stages can overlap on a side stream.

    Args:
        device: The CUDA device ordinal.
    """

    name = "torch"
    overlap = True

    def __init__(self, device: int) -> None:
        super().__init__(device)
        import torch

        self.torch = torch
        self.dev = torch.device("cuda", self.index)

    def wrap(self, t: DLPack) -> Array:
        """As [`Library.wrap`][forebay.arrays.Library.wrap]."""
        return self.torch.utils.dlpack.from_dlpack(t)

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.host`][forebay.arrays.Library.host]."""
        import numpy as np

        return self.torch.as_tensor(np.asarray(a, dtype))

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """A small host array copied to the GPU from pinned memory.

        The copy runs on this library's own stream, never on the default stream: a copy queued
        there (pageable, synchronous) made the training loop's stream wait behind forebay's batch uploads. The
        current stream only waits for this copy (an event), and the result is recorded as used by it.

        Args:
            a: The data.
            dtype: The dtype's name. `None`: the data's.
        """
        torch = self.torch
        h = self.host(a, dtype)
        if self.dev.type != "cuda" or not torch.cuda.is_available():
            return h.to(self.dev)
        s = getattr(self, "_side", None)
        if s is None:
            s = self._side = torch.cuda.Stream(self.dev)
        h = h.pin_memory()
        with torch.cuda.stream(s):
            d = h.to(self.dev, non_blocking=True)
        cur = torch.cuda.current_stream(self.dev)
        cur.wait_stream(s)
        d.record_stream(cur)
        return d

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """As [`Library.bytes_as`][forebay.arrays.Library.bytes_as]."""
        return x.view(getattr(self.torch, dtype)).view(-1, *shape)

    def to_float(self, x: Array) -> Array:
        """As [`Library.to_float`][forebay.arrays.Library.to_float]."""
        return x.float()

    def clip(self, x: Array, lo: float, hi: float) -> Array:
        """As [`Library.clip`][forebay.arrays.Library.clip]."""
        return x.clamp_(lo, hi)

    def is_array(self, x: object) -> bool:
        """As [`Library.is_array`][forebay.arrays.Library.is_array]."""
        return isinstance(x, self.torch.Tensor)

    def copy(self, x: Array) -> Array:
        """As [`Library.copy`][forebay.arrays.Library.copy]."""
        return x.clone()

    def synchronize(self) -> None:
        """As [`Library.synchronize`][forebay.arrays.Library.synchronize]."""
        self.torch.cuda.synchronize(self.index)

    def device_nbytes(self, x: Array) -> int:
        """As [`Library.device_nbytes`][forebay.arrays.Library.device_nbytes]."""
        return x.numel() * x.element_size() if x.is_cuda else 0

    def release_cache(self) -> None:
        """As [`Library.release_cache`][forebay.arrays.Library.release_cache]."""
        # (the batches sit in torch's caching allocator; the next lanes allocate through the driver)
        self.torch.cuda.empty_cache()


class JaxLibrary(Library):
    """JAX: arrays on `jax.devices("gpu")[device]`.

    JAX orders its own work (no user streams), so map stages run inline. Per-sample host metadata
    stays NumPy.

    Args:
        device: The CUDA device ordinal.
    """

    name = "jax"

    def __init__(self, device: int) -> None:
        super().__init__(device)
        import jax
        import jax.numpy as jnp

        self.jax, self.jnp = jax, jnp
        self.dev = jax.devices("gpu")[self.index]

    def wrap(self, t: DLPack) -> Array:
        """As [`Library.wrap`][forebay.arrays.Library.wrap]."""
        return self.jax.dlpack.from_dlpack(t)

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.host`][forebay.arrays.Library.host]."""
        import numpy as np

        return np.asarray(a, dtype)

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.device`][forebay.arrays.Library.device]."""
        import numpy as np

        return self.jax.device_put(np.asarray(a, dtype), self.dev)

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """As [`Library.bytes_as`][forebay.arrays.Library.bytes_as]."""
        import numpy as np

        dt = self.jnp.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
        k = self.jnp.dtype(dt).itemsize
        y = x.reshape(-1, k) if k > 1 else x.reshape(-1)
        return self.jax.lax.bitcast_convert_type(y, dt).reshape(-1, *shape)

    def to_float(self, x: Array) -> Array:
        """As [`Library.to_float`][forebay.arrays.Library.to_float]."""
        return x.astype(self.jnp.float32)

    def clip(self, x: Array, lo: float, hi: float) -> Array:
        """As [`Library.clip`][forebay.arrays.Library.clip]."""
        return self.jnp.clip(x, lo, hi)

    def is_array(self, x: object) -> bool:
        """As [`Library.is_array`][forebay.arrays.Library.is_array]."""
        return isinstance(x, self.jax.Array)

    def copy(self, x: Array) -> Array:
        """As [`Library.copy`][forebay.arrays.Library.copy]."""
        return self.jnp.array(x, copy=True)

    def synchronize(self) -> None:
        """As [`Library.synchronize`][forebay.arrays.Library.synchronize]."""
        (self.jax.device_put(0, self.dev) + 0).block_until_ready()  # (JAX's queue is in order per device)

    def device_nbytes(self, x: Array) -> int:
        """As [`Library.device_nbytes`][forebay.arrays.Library.device_nbytes]."""
        return x.nbytes if any(d.platform == "gpu" for d in x.devices()) else 0


class DLPackLibrary(Library):
    """No array library (`Pipeline.to_dlpack`).

    Batch arrays are forebay's own device tensors
    ([`GpuTensor`][forebay._forebay.GpuTensor]: DLPack producers, or raw pointers through
    `GpuTensor.export(stream)`), per-sample metadata NumPy arrays on the host. Map stages run inline;
    forebay's own stages (augment, geometric, mixup, ...) take and return forebay tensors. Stages that
    need an array library (`patches(intensity=)`, copying a batch) raise `NotImplementedError`.

    Args:
        device: The CUDA device ordinal.
    """

    name = "dlpack"

    def __init__(self, device: int) -> None:
        super().__init__(device)
        from forebay import _forebay

        self._fb = _forebay

    def wrap(self, t: DLPack) -> Array:
        """As [`Library.wrap`][forebay.arrays.Library.wrap]."""
        return t

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.host`][forebay.arrays.Library.host]."""
        import numpy as np

        return np.asarray(a, dtype)

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.device`][forebay.arrays.Library.device]."""
        # (no array library to place small arrays on the GPU with: per-sample metadata stays on the host)
        return self.host(a, dtype)

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """As [`Library.bytes_as`][forebay.arrays.Library.bytes_as]."""
        import math

        import numpy as np

        def size(name: str) -> int:
            return 2 if name == "bfloat16" else np.dtype(name).itemsize

        n = math.prod(x.shape) * size(x.dtype)
        return x.reinterpret(dtype, [n // (size(dtype) * max(math.prod(shape), 1)), *shape])

    def _unsupported(self, what: str) -> NotImplementedError:
        return NotImplementedError(f"forebay: {what} needs an array library: use to_torch / to_jax "
                                   "(to_dlpack delivers forebay's tensors as they are)")

    def to_float(self, x: Array) -> Array:
        """As [`Library.to_float`][forebay.arrays.Library.to_float]."""
        raise self._unsupported("patches(intensity=)")

    def clip(self, x: Array, lo: float, hi: float) -> Array:
        """As [`Library.clip`][forebay.arrays.Library.clip]."""
        raise self._unsupported("patches(intensity=)")

    def is_array(self, x: object) -> bool:
        """As [`Library.is_array`][forebay.arrays.Library.is_array]."""
        return isinstance(x, self._fb.GpuTensor)

    def copy(self, x: Array) -> Array:
        """As [`Library.copy`][forebay.arrays.Library.copy]."""
        raise self._unsupported("copying a batch (Pipeline.ceiling)")

    def synchronize(self) -> None:
        """As [`Library.synchronize`][forebay.arrays.Library.synchronize]."""
        self._fb.cuda_synchronize(self.index)

    def device_nbytes(self, x: Array) -> int:
        """As [`Library.device_nbytes`][forebay.arrays.Library.device_nbytes]."""
        return int(x.nbytes) if isinstance(x, self._fb.GpuTensor) else 0


class NumpyLibrary(DLPackLibrary):
    """Host NumPy arrays (`Pipeline.to_numpy`).

    forebay's stages run on the GPU as in `to_dlpack`, then each delivered batch's device tensors are
    copied to the host (a synchronous device-to-host copy per array: for inspection and CPU
    consumers, not for feeding a GPU). `bfloat16` arrays need `ml_dtypes`.

    Args:
        device: The CUDA device ordinal.
    """

    name = "numpy"

    def finish(self, item: Any) -> Any:
        """As [`Library.finish`][forebay.arrays.Library.finish]."""
        step, b = item
        if isinstance(b, list):
            return step, [self._host_batch(x) for x in b]
        return step, self._host_batch(b)

    def _host_batch(self, b: Any) -> Any:
        if not isinstance(b, dict):
            return b
        return {k: self.to_host(v) if isinstance(v, self._fb.GpuTensor) else v for k, v in b.items()}

    def to_host(self, t: Any) -> Any:
        """Forebay tensor `t` as a NumPy array (copied; consumes `t`).

        Args:
            t: A forebay tensor.

        Raises:
            TypeError: `t` is `bfloat16` and `ml_dtypes` is not installed.
        """
        import numpy as np

        if t.dtype == "bfloat16":
            try:
                import ml_dtypes
            except ImportError:
                raise TypeError("forebay: a bfloat16 batch array as NumPy needs ml_dtypes (pip install ml_dtypes)") from None
            dt = np.dtype(ml_dtypes.bfloat16)
        else:
            dt = np.dtype(t.dtype)
        raw = np.empty(t.nbytes, np.uint8)
        shape, strides = list(t.shape), t.strides
        t.copy_to_host(raw)
        if strides is None:
            return raw.view(dt).reshape(shape)
        flat = raw.view(dt)
        return np.ascontiguousarray(np.lib.stride_tricks.as_strided(flat, shape, [s * dt.itemsize for s in strides]))


_LIBRARIES: dict[str, type[Library]] = {"torch": TorchLibrary, "jax": JaxLibrary, "dlpack": DLPackLibrary,
                                         "numpy": NumpyLibrary}


def adapter(name: str, device: int) -> Library:
    """The [`Library`][forebay.arrays.Library] adapter for an array library on a CUDA device.

    Args:
        name: `"torch"`, `"jax"`, `"dlpack"` or `"numpy"`.
        device: The CUDA device ordinal.

    Raises:
        ValueError: `name` is not one of those.
    """
    if name not in _LIBRARIES:
        raise ValueError(f"forebay: array library {name!r}: one of {sorted(_LIBRARIES)}")
    return _LIBRARIES[name](device)

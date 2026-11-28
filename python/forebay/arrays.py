"""Arrays across libraries. forebay's built-in stages take any DLPack array (PyTorch, JAX, CuPy) and
return forebay tensors that Rust allocated and wrote; `wrap_like` hands one to the caller's library
zero-copy (its from_dlpack makes the consumer's stream wait for forebay's work)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy.typing as npt

from forebay._typing import Array, DLPack
from forebay.options import DTypeArg


def cuda_device(x: Any) -> int | None:  # (x: any object; a non-array gives None)
    """The CUDA device of a DLPack array, or None (host memory, or not an array)."""
    try:
        kind, idx = x.__dlpack_device__()
    except (AttributeError, TypeError):
        return None
    return int(idx) if int(kind) == 2 else None


def dtype_name(d: DTypeArg | None) -> str:
    """A dtype of any library (or its name) as forebay's name ("float32", "bfloat16", ...)."""
    if d is None:
        return "float32"
    if isinstance(d, str):
        return d
    name = getattr(d, "name", None)  # (NumPy / JAX dtypes)
    if isinstance(name, str):
        return name
    return str(d).removeprefix("torch.")


def library(x: object) -> str:
    """The array library of `x` ("torch", "jax", "cupy", "numpy")."""
    root = type(x).__module__.split(".")[0]
    return "jax" if root in ("jax", "jaxlib") else root


def wrap_like(t: DLPack, like: object) -> Array:
    """Forebay tensor `t` as an array of `like`'s library, zero-copy."""
    lib = library(like)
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
    """How a pipeline hands batches to an array library (Pipeline.to_torch / to_jax): forebay
    tensors wrapped zero-copy, small per-batch metadata as host or device arrays. `overlap`: the
    library exposes CUDA streams, so map stages can run ahead on a side stream."""

    name = ""
    overlap = False

    def __init__(self, device: int) -> None:
        self.index = int(device)

    def wrap(self, t: DLPack) -> Array:
        """A forebay tensor as this library's device array (zero-copy, ordered after its ready event)."""
        raise NotImplementedError

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """A small host array (per-sample metadata)."""
        raise NotImplementedError

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """A small host array copied to the pipeline's GPU."""
        raise NotImplementedError

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """uint8 device bytes reinterpreted as `dtype` [-1, *shape]."""
        raise NotImplementedError

    def to_float(self, x: Array) -> Array:
        raise NotImplementedError

    def clip(self, x: Array, lo: float, hi: float) -> Array:
        raise NotImplementedError

    def is_array(self, x: object) -> bool:
        raise NotImplementedError

    def copy(self, x: Array) -> Array:
        """An own copy of a (possibly pooled, forebay-owned) array."""
        raise NotImplementedError

    def synchronize(self) -> None:
        """Wait for the GPU work queued so far."""
        raise NotImplementedError

    def device_nbytes(self, x: Array) -> int:
        """Bytes of `x` on the GPU (0 for host arrays)."""
        raise NotImplementedError

    def release_cache(self) -> None:
        """Return the library's cached device memory to the driver (between tuning trials)."""


class TorchLibrary(Library):
    name = "torch"
    overlap = True

    def __init__(self, device: int) -> None:
        super().__init__(device)
        import torch

        self.torch = torch
        self.dev = torch.device("cuda", self.index)

    def wrap(self, t: DLPack) -> Array:
        return self.torch.utils.dlpack.from_dlpack(t)

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        import numpy as np

        return self.torch.as_tensor(np.asarray(a, dtype))

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """Copied from pinned memory on this library's own stream, never on the default stream: a copy queued
        there (pageable, synchronous) made the training loop's stream wait behind forebay's batch uploads. The
        current stream only waits for this copy (an event), and the result is recorded as used by it."""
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
        return x.view(getattr(self.torch, dtype)).view(-1, *shape)

    def to_float(self, x: Array) -> Array:
        return x.float()

    def clip(self, x: Array, lo: float, hi: float) -> Array:
        return x.clamp_(lo, hi)

    def is_array(self, x: object) -> bool:
        return isinstance(x, self.torch.Tensor)

    def copy(self, x: Array) -> Array:
        return x.clone()

    def synchronize(self) -> None:
        self.torch.cuda.synchronize(self.index)

    def device_nbytes(self, x: Array) -> int:
        return x.numel() * x.element_size() if x.is_cuda else 0

    def release_cache(self) -> None:
        # (the batches sit in torch's caching allocator; the next lanes allocate through the driver)
        self.torch.cuda.empty_cache()


class JaxLibrary(Library):
    """JAX: arrays on jax.devices("gpu")[device]; JAX orders its own work (no user streams), so map
    stages run inline. Per-sample host metadata stays NumPy."""

    name = "jax"

    def __init__(self, device: int) -> None:
        super().__init__(device)
        import jax
        import jax.numpy as jnp

        self.jax, self.jnp = jax, jnp
        self.dev = jax.devices("gpu")[self.index]

    def wrap(self, t: DLPack) -> Array:
        return self.jax.dlpack.from_dlpack(t)

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        import numpy as np

        return np.asarray(a, dtype)

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        import numpy as np

        return self.jax.device_put(np.asarray(a, dtype), self.dev)

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        import numpy as np

        dt = self.jnp.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
        k = self.jnp.dtype(dt).itemsize
        y = x.reshape(-1, k) if k > 1 else x.reshape(-1)
        return self.jax.lax.bitcast_convert_type(y, dt).reshape(-1, *shape)

    def to_float(self, x: Array) -> Array:
        return x.astype(self.jnp.float32)

    def clip(self, x: Array, lo: float, hi: float) -> Array:
        return self.jnp.clip(x, lo, hi)

    def is_array(self, x: object) -> bool:
        return isinstance(x, self.jax.Array)

    def copy(self, x: Array) -> Array:
        return self.jnp.array(x, copy=True)

    def synchronize(self) -> None:
        (self.jax.device_put(0, self.dev) + 0).block_until_ready()  # (JAX's queue is in order per device)

    def device_nbytes(self, x: Array) -> int:
        return x.nbytes if any(d.platform == "gpu" for d in x.devices()) else 0


_LIBRARIES: dict[str, type[Library]] = {"torch": TorchLibrary, "jax": JaxLibrary}


def adapter(name: str, device: int) -> Library:
    """The Library adapter for array library `name` ("torch", "jax") on CUDA device `device`."""
    if name not in _LIBRARIES:
        raise ValueError(f"forebay: array library {name!r}: one of {sorted(_LIBRARIES)}")
    return _LIBRARIES[name](device)

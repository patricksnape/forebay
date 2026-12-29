"""Arrays across libraries.

forebay's built-in stages take any DLPack array (PyTorch, JAX, CuPy) and return forebay tensors that
Rust allocated and wrote; `wrap_like` hands one to the caller's library zero-copy (its `from_dlpack`
makes the consumer's stream wait for forebay's work). On the CPU (a pipeline delivering to
`device=None`) the engines' batches are host tensors, handed to NumPy or PyTorch the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy.typing as npt

from forebay._typing import Array, DLPack
from forebay.options import DType, DTypeArg

if TYPE_CHECKING:
    import torch


def cuda_device(x: Any) -> int | None:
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


def is_host(x: Any) -> bool:
    """Whether `x` is an array in host memory (kDLCPU: NumPy, CPU PyTorch, forebay host tensors).

    Args:
        x: Any object; a non-array gives `False`.
    """
    try:
        kind, _ = x.__dlpack_device__()
    except (AttributeError, TypeError):
        return False
    return int(kind) == 1


def host_input(x: Any) -> Any:
    """A host array as forebay's CPU stages import it (DLPack): a read-only NumPy array is copied.

    Args:
        x: A host array.

    Returns:
        `x`, or a writable copy of a read-only NumPy array (DLPack cannot export those).
    """
    flags = getattr(x, "flags", None)
    if flags is not None and not getattr(flags, "writeable", True):
        return x.copy()
    return x


def dtype_name(d: DTypeArg | None) -> str:
    """A dtype of any library (or its name) as forebay's name (`"float32"`, `"bfloat16"`, ...).

    Args:
        d: A `forebay.DType`, a NumPy / JAX / PyTorch dtype, or a dtype name. `None`: `"float32"`.
    """
    if d is None:
        return "float32"
    if isinstance(d, DType):
        return d.value
    if isinstance(d, str):
        return d
    if isinstance(d, type):
        import numpy as np

        if issubclass(d, np.generic):
            return np.dtype(d).name
    name = getattr(d, "name", None)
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
        `t` as a PyTorch, JAX, CuPy or NumPy array (NumPy: a host tensor viewed zero-copy).

    Raises:
        TypeError: `like` is of an unsupported library.
    """
    lib = library(like)
    if lib == "forebay":
        return t
    if lib == "torch":
        from torch.utils.dlpack import (
            from_dlpack,
        )

        return from_dlpack(t)
    if lib == "jax":
        import jax.dlpack

        return jax.dlpack.from_dlpack(t)
    if lib == "cupy":
        import cupy

        return cupy.from_dlpack(t)
    if lib == "numpy":
        import numpy as np

        return np.asarray(t)
    raise TypeError(
        f"forebay: arrays of {type(like).__module__}.{type(like).__name__} are not supported"
    )


class Library:
    """The base class of the adapters that hand batches to an array library.

    `Pipeline.to_torch` and `to_jax` use them.

    An adapter wraps Forebay's tensors without copying them, and turns the small per-batch metadata
    into host or device arrays. Get one with [`adapter`][forebay._arrays.adapter].

    Args:
        device: The CUDA device index. `None` means the CPU, with batches in host memory and no CUDA
            used.

    Attributes:
        name: The library's name.
        overlap: Whether the library exposes CUDA streams, so that map stages can run ahead on a
            side stream.
        index: The CUDA device index, or `None` for the CPU.
    """

    name = ""
    overlap = False

    def __init__(self, device: int | None) -> None:
        self.index = None if device is None else int(device)

    def wrap(self, t: DLPack) -> Array:
        """A forebay tensor as this library's array, without a copy.

        A device array is ordered after its ready event.

        Args:
            t: The forebay tensor, consumed.
        """
        raise NotImplementedError

    def column(self, t: DLPack) -> Array:
        """A column the delivery thread made, as this library's array, without a copy.

        A host column of a GPU pipeline becomes what [`host`][forebay._arrays.Library.host] makes.

        Args:
            t: The forebay tensor, consumed.
        """
        from forebay import _forebay

        if self.index is not None and isinstance(t, _forebay.HostTensor):
            import numpy as np

            return self.host(np.asarray(t))
        return self.wrap(t)

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """A small host array (per-sample metadata).

        Args:
            a: The data.
            dtype: The dtype's name. `None`: the data's.
        """
        raise NotImplementedError

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """A small host array copied to the pipeline's GPU (on the CPU: the host array).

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
        """Wait for the GPU work queued so far (nothing to wait for on the CPU)."""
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
    """PyTorch: `torch.Tensor`s on `cuda:device` or on the CPU.

    On a CUDA device, map stages can overlap on a side stream.

    Args:
        device: The CUDA device ordinal; `None`: CPU tensors (the engines' host batches, zero-copy).
    """

    name = "torch"

    def __init__(self, device: int | None) -> None:
        super().__init__(device)
        import torch
        import torch.utils.dlpack

        self.torch = torch
        self.overlap = self.index is not None
        self.dev = torch.device("cpu") if self.index is None else torch.device("cuda", self.index)
        # (private to torch: without it, `current_stream`)
        self._current = getattr(torch._C, "_cuda_getCurrentStream", None)
        self._handles: dict[tuple[int, ...], int] = {}

    def wrap(self, t: DLPack) -> Array:
        """As [`Library.wrap`][forebay._arrays.Library.wrap]."""
        if self.index is None:
            return self.torch.utils.dlpack.from_dlpack(t)
        # (what from_dlpack does with a CUDA tensor, without parsing its device for every column)
        return self.torch.utils.dlpack.from_dlpack(t.__dlpack__(stream=self._stream()))

    def _stream(self) -> int:
        """The current stream's handle, as DLPack takes it.

        `current_stream` builds a `Stream` object each time; its key is much cheaper to get."""
        key = self._current(self.index) if self._current is not None else None
        handle = self._handles.get(key) if key is not None else None
        if handle is None:
            # (0, the default stream, is 1 in DLPack)
            handle = int(self.torch.cuda.current_stream(self.index).cuda_stream) or 1
            if key is not None:
                self._handles[key] = handle
        return handle

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.host`][forebay._arrays.Library.host]."""
        import numpy as np

        return self.torch.as_tensor(np.asarray(a, dtype))

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """A host array copied to the GPU from pinned memory.

        The array is staged in pinned memory by [`pinned_copy`][forebay._arrays.pinned_copy]. The
        copy to the GPU runs on this library's own stream, never on the default stream: a copy
        queued there (pageable, synchronous) made the training loop's stream wait behind forebay's
        batch uploads. The current stream only waits for this copy (an event), and the result is
        recorded as used by it.

        Args:
            a: The data.
            dtype: The dtype's name. `None`: the data's.
        """
        torch = self.torch
        if self.dev.type != "cuda" or not torch.cuda.is_available():
            return self.host(a, dtype).to(self.dev)
        s = getattr(self, "_side", None)
        if s is None:
            s = self._side = torch.cuda.Stream(self.dev)
        h = pinned_copy(self.host(a, dtype))
        with torch.cuda.stream(s):
            d = h.to(self.dev, non_blocking=True)
        cur = torch.cuda.current_stream(self.dev)
        cur.wait_stream(s)
        d.record_stream(cur)
        return d

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """As [`Library.bytes_as`][forebay._arrays.Library.bytes_as]."""
        return x.view(getattr(self.torch, dtype)).view(-1, *shape)

    def is_array(self, x: object) -> bool:
        """As [`Library.is_array`][forebay._arrays.Library.is_array]."""
        return isinstance(x, self.torch.Tensor)

    def copy(self, x: Array) -> Array:
        """As [`Library.copy`][forebay._arrays.Library.copy]."""
        return x.clone()

    def synchronize(self) -> None:
        """As [`Library.synchronize`][forebay._arrays.Library.synchronize]."""
        if self.index is not None:
            self.torch.cuda.synchronize(self.index)

    def device_nbytes(self, x: Array) -> int:
        """As [`Library.device_nbytes`][forebay._arrays.Library.device_nbytes]."""
        return x.numel() * x.element_size() if x.is_cuda else 0

    def release_cache(self) -> None:
        """As [`Library.release_cache`][forebay._arrays.Library.release_cache]."""
        # (the batches sit in torch's caching allocator; the next lanes allocate through the driver)
        if self.index is not None:
            self.torch.cuda.empty_cache()


class JaxLibrary(Library):
    """JAX: arrays on `jax.devices("gpu")[device]`.

    JAX orders its own work (no user streams), so map stages run inline. Per-sample host metadata
    stays NumPy.

    Args:
        device: The CUDA device ordinal.
    """

    name = "jax"

    def __init__(self, device: int | None) -> None:
        if device is None:
            raise RuntimeError(
                "forebay: to_jax delivers to a CUDA device; on the CPU use to_numpy() (NumPy "
                "arrays JAX takes as they are) or to_dlpack(None)"
            )
        super().__init__(device)
        import jax
        import jax.numpy as jnp

        self.jax, self.jnp = jax, jnp
        self.dev = jax.devices("gpu")[device]

    def wrap(self, t: DLPack) -> Array:
        """As [`Library.wrap`][forebay._arrays.Library.wrap]."""
        return self.jax.dlpack.from_dlpack(t)

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.host`][forebay._arrays.Library.host]."""
        import numpy as np

        return np.asarray(a, dtype)

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.device`][forebay._arrays.Library.device]."""
        import numpy as np

        return self.jax.device_put(np.asarray(a, dtype), self.dev)

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """As [`Library.bytes_as`][forebay._arrays.Library.bytes_as]."""
        import numpy as np

        dt = self.jnp.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
        k = self.jnp.dtype(dt).itemsize
        y = x.reshape(-1, k) if k > 1 else x.reshape(-1)
        return self.jax.lax.bitcast_convert_type(y, dt).reshape(-1, *shape)

    def is_array(self, x: object) -> bool:
        """As [`Library.is_array`][forebay._arrays.Library.is_array]."""
        return isinstance(x, self.jax.Array)

    def copy(self, x: Array) -> Array:
        """As [`Library.copy`][forebay._arrays.Library.copy]."""
        return self.jnp.array(x, copy=True)

    def synchronize(self) -> None:
        """As [`Library.synchronize`][forebay._arrays.Library.synchronize]."""
        # JAX's queue is in order per device.
        (self.jax.device_put(0, self.dev) + 0).block_until_ready()

    def device_nbytes(self, x: Array) -> int:
        """As [`Library.device_nbytes`][forebay._arrays.Library.device_nbytes]."""
        return x.nbytes if any(d.platform == "gpu" for d in x.devices()) else 0


class DLPackLibrary(Library):
    """The adapter for pipelines that deliver Forebay's own tensors, set by `Pipeline.to_dlpack`.

    On a GPU, batch arrays are [`GpuTensor`][forebay._forebay.GpuTensor]s, which hand over through
    DLPack or as raw pointers with `GpuTensor.export(stream)`. On the CPU, they are
    [`HostTensor`][forebay._forebay.HostTensor]s, which hand over through DLPack or the buffer
    protocol. Per-sample metadata are NumPy arrays in host memory.

    Map stages run on the iterating thread. Forebay's own stages, such as augment, geometric and
    mixup, take and return Forebay tensors. Operations that need an array library, such as copying a
    batch, raise `NotImplementedError`.

    Args:
        device: The CUDA device index. `None` means the CPU.
    """

    name = "dlpack"

    def __init__(self, device: int | None) -> None:
        super().__init__(device)
        from forebay import _forebay

        self._fb = _forebay

    def wrap(self, t: DLPack) -> Array:
        """As [`Library.wrap`][forebay._arrays.Library.wrap]."""
        return t

    def host(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.host`][forebay._arrays.Library.host]."""
        import numpy as np

        return np.asarray(a, dtype)

    def device(self, a: npt.ArrayLike, dtype: str | None = None) -> Array:
        """As [`Library.device`][forebay._arrays.Library.device]."""
        # No array library for the GPU: metadata stays on the host.
        return self.host(a, dtype)

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """As [`Library.bytes_as`][forebay._arrays.Library.bytes_as]."""
        import math

        import numpy as np

        def size(name: str) -> int:
            return 2 if name == "bfloat16" else np.dtype(name).itemsize

        n = math.prod(x.shape) * size(x.dtype)
        return x.reinterpret(dtype, [n // (size(dtype) * max(math.prod(shape), 1)), *shape])

    def _unsupported(self, what: str) -> NotImplementedError:
        return NotImplementedError(
            f"forebay: {what} needs an array library: use to_torch / to_jax "
            "(to_dlpack delivers forebay's tensors as they are)"
        )

    def is_array(self, x: object) -> bool:
        """As [`Library.is_array`][forebay._arrays.Library.is_array]."""
        return isinstance(x, (self._fb.GpuTensor, self._fb.HostTensor))

    def copy(self, x: Array) -> Array:
        """As [`Library.copy`][forebay._arrays.Library.copy]."""
        raise self._unsupported("copying a batch (Pipeline.ceiling)")

    def synchronize(self) -> None:
        """As [`Library.synchronize`][forebay._arrays.Library.synchronize]."""
        if self.index is not None:
            self._fb.cuda_synchronize(self.index)

    def device_nbytes(self, x: Array) -> int:
        """As [`Library.device_nbytes`][forebay._arrays.Library.device_nbytes]."""
        return int(x.nbytes) if isinstance(x, self._fb.GpuTensor) else 0


#: The error of a bfloat16 batch array delivered as NumPy.
BFLOAT16_NUMPY = (
    "forebay: NumPy has no bfloat16 dtype: deliver bfloat16 batches with "
    "to_torch / to_jax / to_dlpack, or use a float16 / float32 dtype with to_numpy"
)


class NumpyLibrary(DLPackLibrary):
    """Host NumPy arrays (`Pipeline.to_numpy`).

    On the CPU (`device=None`) the engines' host tensors become NumPy arrays zero-copy (the buffer
    protocol: each array views the engine's memory, which returns to the engine once the array is
    gone). On a CUDA device forebay's stages run on the GPU as in `to_dlpack`, then each delivered
    batch's device tensors are copied to the host (a synchronous device-to-host copy per array: for
    inspection and CPU consumers, not for feeding a GPU). NumPy has no bfloat16: such batches go
    through `to_torch` / `to_jax` / `to_dlpack`.

    Args:
        device: The CUDA device ordinal; `None`: the CPU.
    """

    name = "numpy"

    def wrap(self, t: DLPack) -> Array:
        """A host tensor as a NumPy array (zero-copy); a device tensor stays one until `finish`.

        Raises:
            TypeError: `t` is `bfloat16` (NumPy has none).
        """
        import numpy as np

        if not isinstance(t, self._fb.HostTensor):
            return t
        if t.dtype == "bfloat16":
            raise TypeError(BFLOAT16_NUMPY)
        return np.asarray(t)

    def bytes_as(self, x: Array, dtype: str, shape: Sequence[int]) -> Array:
        """As [`Library.bytes_as`][forebay._arrays.Library.bytes_as] (NumPy arrays: a view)."""
        import numpy as np

        if isinstance(x, np.ndarray):
            return x.view(np.dtype(dtype)).reshape(-1, *shape)
        return super().bytes_as(x, dtype, shape)

    def is_array(self, x: object) -> bool:
        """As [`Library.is_array`][forebay._arrays.Library.is_array].

        True for NumPy arrays and forebay tensors."""
        import numpy as np

        return isinstance(x, np.ndarray) or super().is_array(x)

    def copy(self, x: Array) -> Array:
        """As [`Library.copy`][forebay._arrays.Library.copy] (NumPy arrays)."""
        import numpy as np

        if isinstance(x, np.ndarray):
            return x.copy()
        return super().copy(x)

    def finish(self, item: Any) -> Any:
        """As [`Library.finish`][forebay._arrays.Library.finish]."""
        step, b = item
        if isinstance(b, list):
            return step, [self._host_batch(x) for x in b]
        return step, self._host_batch(b)

    def _host_batch(self, b: Any) -> Any:
        if not isinstance(b, dict):
            return b
        return {
            k: self.to_host(v) if isinstance(v, self._fb.GpuTensor) else v for k, v in b.items()
        }

    def to_host(self, t: Any) -> Any:
        """Forebay tensor `t` as a NumPy array (copied; consumes `t`).

        Args:
            t: A forebay tensor.

        Raises:
            TypeError: `t` is `bfloat16` (NumPy has none).
        """
        import numpy as np

        if t.dtype == "bfloat16":
            raise TypeError(BFLOAT16_NUMPY)
        dt = np.dtype(t.dtype)
        raw = np.empty(t.nbytes, np.uint8)
        shape, strides = list(t.shape), t.strides
        t.copy_to_host(raw)
        if strides is None:
            return raw.view(dt).reshape(shape)
        flat = raw.view(dt)
        return np.ascontiguousarray(
            np.lib.stride_tricks.as_strided(flat, shape, [s * dt.itemsize for s in strides])
        )


_LIBRARIES: dict[str, type[Library]] = {
    "torch": TorchLibrary,
    "jax": JaxLibrary,
    "dlpack": DLPackLibrary,
    "numpy": NumpyLibrary,
}


def adapter(name: str, device: int | None) -> Library:
    """The [`Library`][forebay._arrays.Library] adapter for an array library on a GPU or the CPU.

    Args:
        name: `"torch"`, `"jax"`, `"dlpack"` or `"numpy"`.
        device: The CUDA device ordinal; `None`: the CPU (no CUDA is touched).

    Raises:
        ValueError: `name` is not one of those.
    """
    if name not in _LIBRARIES:
        raise ValueError(f"forebay: array library {name!r}: one of {sorted(_LIBRARIES)}")
    return _LIBRARIES[name](device)


def pinned_copy(t: torch.Tensor) -> torch.Tensor:
    """Copy a CPU tensor into a block of torch's pinned memory, on the calling thread.

    The block comes from torch's pinned allocator, so torch keeps it from reuse until the copies
    queued from it finish. NumPy copies the bytes: torch's own host copy (`Tensor.pin_memory`) runs
    an OpenMP team for a large tensor, whose threads then spin on the CPUs that forebay's engine
    threads need.

    Args:
        t: A tensor in host memory, of any dtype.

    Returns:
        A tensor of the same shape, dtype and values, in pinned memory.
    """
    import numpy as np
    import torch

    src = t.detach().contiguous()
    h = torch.empty(src.shape, dtype=src.dtype, pin_memory=True)
    if src.numel():
        np.copyto(h.view(-1).view(torch.uint8).numpy(), src.view(-1).view(torch.uint8).numpy())
    return h

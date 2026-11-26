"""Arrays across libraries. forebay's built-in stages take any DLPack array (PyTorch, JAX, CuPy) and
return forebay tensors that Rust allocated and wrote; `wrap_like` hands one to the caller's library
zero-copy (its from_dlpack makes the consumer's stream wait for forebay's work)."""
from __future__ import annotations


def cuda_device(x) -> int | None:
    """The CUDA device of a DLPack array, or None (host memory, or not an array)."""
    try:
        kind, idx = x.__dlpack_device__()
    except (AttributeError, TypeError):
        return None
    return int(idx) if int(kind) == 2 else None


def dtype_name(d) -> str:
    """A dtype of any library (or its name) as forebay's name ("float32", "bfloat16", ...)."""
    if d is None:
        return "float32"
    if isinstance(d, str):
        return d
    name = getattr(d, "name", None)  # (NumPy / JAX dtypes)
    if isinstance(name, str):
        return name
    return str(d).removeprefix("torch.")


def library(x) -> str:
    """The array library of `x` ("torch", "jax", "cupy", "numpy")."""
    root = type(x).__module__.split(".")[0]
    return "jax" if root in ("jax", "jaxlib") else root


def wrap_like(t, like):
    """Forebay tensor `t` as an array of `like`'s library, zero-copy."""
    lib = library(like)
    if lib == "torch":
        import torch

        return torch.from_dlpack(t)
    if lib == "jax":
        import jax.dlpack

        return jax.dlpack.from_dlpack(t)
    if lib == "cupy":
        import cupy

        return cupy.from_dlpack(t)
    raise TypeError(f"forebay: arrays of {type(like).__module__}.{type(like).__name__} are not supported")

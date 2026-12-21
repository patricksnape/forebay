"""Shared type aliases for forebay's annotations (no runtime behaviour).

forebay is framework-agnostic: a batch's arrays are the caller's library's (PyTorch, JAX, CuPy) or
forebay tensors handed over by DLPack, so those are `Array` (Any, named). Host-side arrays are
numpy's NDArray."""

from __future__ import annotations

from typing import Any, Protocol, TypeAlias

import numpy as np
import numpy.typing as npt

#: An array of the pipeline's library (torch.Tensor, jax.Array, cupy.ndarray) or a forebay
#: tensor: anything with __dlpack__. Any on purpose: forebay never imports the library to type it.
Array: TypeAlias = Any
#: A batch, as a pipeline delivers it and as `.map` stages take and return it: column name to
#: array (or to host metadata such as the rows' positions).
Batch: TypeAlias = dict[str, Any]
#: Parsed / to-be-written JSON (manifests, meta.json, saved Tuning).
JSON: TypeAlias = dict[str, Any]
#: Host numpy arrays.
NDArray: TypeAlias = npt.NDArray[Any]
F32: TypeAlias = npt.NDArray[np.float32]
F64: TypeAlias = npt.NDArray[np.float64]
I32: TypeAlias = npt.NDArray[np.int32]
I64: TypeAlias = npt.NDArray[np.int64]
U8: TypeAlias = npt.NDArray[np.uint8]


class ArrowStream(Protocol):
    """A table with the Arrow PyCapsule stream interface (pyarrow, pandas, polars, DuckDB)."""

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...


class DLPack(Protocol):
    """An array exchangeable by DLPack."""

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any: ...

    def __dlpack_device__(self) -> tuple[int, int]: ...

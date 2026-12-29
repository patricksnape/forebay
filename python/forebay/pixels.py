"""`Normalize` for image columns read with `forebay.Pixels` other than 8-bit RGB.

The stage scales each sample to `[0, 1]` by its dtype's maximum (255 for uint8, 65535 for uint16;
float32 samples are not scaled) and normalises each channel as `(x - mean) / std`, giving float32
`[B, C, H, W]`. On CUDA it is a `forebay.kernel.Kernel` launched from Rust; for host arrays
`forebay._forebay.CpuPixelNormalize` does the same arithmetic.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from forebay.options import DType

from forebay._typing import Array, Batch

if TYPE_CHECKING:
    from forebay import _forebay as F
    from forebay import kernel as K
    from forebay.augment import Normalize
    from forebay.kernel import KernelStage

BLOCK = 1024
SCALE = {DType.UINT8: 1.0 / 255.0, DType.UINT16: 1.0 / 65535.0, DType.FLOAT32: 1.0}


def kernels(column: str, scale: float, key: str = "y") -> list[K.Kernel]:
    """Build `column`'s normalisation as a prebuilt `forebay.kernel.Kernel` declaration.

    Args:
        column: The image column, `[B, C, H, W]` uint8 / uint16 / float32.
        scale: The factor that takes the column's samples to `[0, 1]`.
        key: The output column, float32 of the same shape.

    Returns:
        The one kernel, reading the per-channel tables `_mean` and `_istd` (float32 `[C]`).
    """
    from forebay import kernel as K

    B, C = K.dim(column, 0), K.dim(column, 1)
    hw = K.dim(column, 2) * K.dim(column, 3)
    return [
        K.Kernel(
            "forebay.kernels.image:pixel_normalize",
            args={
                "x": K.In(column),
                "out": K.Out(key, DType.FLOAT32, K.like(column)),
                "mean": K.In("_mean", DType.FLOAT32),
                "istd": K.In("_istd", DType.FLOAT32),
                "C": C,
                "HW": hw,
                "SCALE": float(scale),
            },
            grid=(B * C, K.cdiv(hw, BLOCK)),
            constexprs={"BLOCK": BLOCK},
            name=K.Name("pixel_normalize", column),
            variants=tuple({column: d} for d in SCALE),
        )
    ]


def declarations() -> list[K.Kernel]:
    """Return this module's built-in kernel declarations (`forebay.kernels.aot` prebuilds them)."""
    return kernels("x", 1.0)


class PixelNormalize:
    """The map stage applying `Normalize` to `forebay.Pixels` image columns other than 8-bit RGB.

    Args:
        norm: The `Normalize`, with one mean and one standard deviation per channel.
        columns: The image columns.
        channels: Their channels (the resolved `Pixels.channels`).
        dtype: Their dtype.

    Raises:
        ValueError: `norm` has a mean or standard deviation count other than `channels`, a zero
            standard deviation, or `bgr` set.
    """

    def __init__(
        self, norm: Normalize, columns: tuple[str, ...], channels: int, dtype: DType
    ) -> None:
        if len(norm.mean) != channels or len(norm.std) != channels:
            raise ValueError(
                f"Normalize: {channels} means and standard deviations for {channels}-channel "
                f"pixels (got {len(norm.mean)} and {len(norm.std)})"
            )
        if any(s == 0 for s in norm.std):
            raise ValueError("Normalize: a standard deviation is 0")
        if norm.bgr:
            raise ValueError("Normalize(bgr=True) reorders RGB, and these pixels are not 8-bit RGB")
        self.columns, self.dtype = columns, dtype
        self.scale = SCALE[dtype] if norm.scale is None else float(norm.scale)
        self.mean = np.asarray(norm.mean, np.float32)
        self.istd = (1.0 / np.asarray(norm.std, np.float64)).astype(np.float32)
        self._stage: KernelStage | None = None

    def apply(self, x: Array, column: str) -> Array:
        """Normalise one column's batch (any DLPack array, on a CUDA device or in host memory).

        Raises:
            ValueError: `x` is not `[B, C, H, W]` of this stage's dtype and channels."""
        from forebay import _forebay
        from forebay._arrays import cuda_device, dtype_name, host_input, wrap_like
        from forebay.host import stage_pool

        if (
            len(x.shape) != 4
            or x.shape[1] != len(self.mean)
            or dtype_name(x.dtype) != self.dtype.value
        ):
            raise ValueError(
                f"Normalize: {self.dtype.value} [B, {len(self.mean)}, H, W] expected, got "
                f"{dtype_name(x.dtype)} {list(x.shape)}"
            )
        if cuda_device(x) is None:
            ex = _forebay.CpuPixelNormalize(self.mean.tolist(), self.istd.tolist(), self.scale)
            return wrap_like(ex.run(host_input(x), pool=stage_pool()), x)
        if self._stage is None:
            from forebay.kernel import KernelStage

            self._stage = KernelStage(kernels("x", self.scale))
        return self._stage({"x": x, "_mean": self.mean, "_istd": self.istd})["y"]

    def _native(
        self, columns: Mapping[str, tuple[int | None, str | None]], device: int
    ) -> list[F.DeliveryStage]:
        """The stages for an engine's delivery thread, one per column, each replacing its column.

        `columns` says where each is (`_forebay.DeliveryStage`)."""
        from forebay import _forebay
        from forebay.kernel import KernelStage

        stage = KernelStage(kernels("x", self.scale))
        dtypes = {"x": self.dtype.value, "_mean": "float32", "_istd": "float32"}
        names = [v for _, v in stage.inputs if isinstance(v, str)]
        exec_ = stage._prepare(tuple(dtypes[n] for n in names), device)
        tables = {
            n: (v.tobytes(), "float32", [len(v)])
            for n, v in (("_mean", self.mean), ("_istd", self.istd))
        }
        return [
            _forebay.DeliveryStage.kernels(
                exec_, [tables.get(n, columns[c]) for n in names], [columns[c]], "PixelNormalize"
            )
            for c in self.columns
        ]

    def __call__(self, batch: Batch) -> Batch:
        """Normalise the batch's image columns.

        Args:
            batch: Column name to array.

        Returns:
            A new batch with the columns normalised, as float32.
        """
        out = dict(batch)
        for c in self.columns:
            out[c] = self.apply(batch[c], c)
        return out

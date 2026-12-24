"""Deterministic timm Mixup / CutMix: the [`Pipeline.mixup`][forebay.Pipeline.mixup] stage.

Draws are keyed by the draw key of the local batch's first sample (one draw per rank
and step in batch mode, as timm's per-process random state gives each rank its own), so resume
and plan views reproduce it.

```python
pipe.transform(
    forebay.RandAugment(),
    forebay.Normalize(MEAN, STD),
    forebay.RandomErasing(0.25, mode=forebay.EraseMode.PIXEL),
).mixup(forebay.Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=1000))
# batch["image"] mixed in place of the augmented images, batch["target"] float [B, C]
```

Draws: forebay's keyed uniforms (draw key, op, k), as every built-in op; Beta(a, a) from two
Marsaglia-Tsang gammas.

Semantics of `timm.data.mixup.Mixup`: modes `forebay.MixupMode.BATCH` (one lambda, the batch mixed
with its flip), `PAIR`, `ELEM` (per pair / element, partner `B - 1 - i`); mixup with probability
`1 - switch_prob`, lambda `~ Beta(mixup_alpha)`, else CutMix lambda `~ Beta(cutmix_alpha)` with
`rand_bbox` (corrected to the clipped area, `correct_lam`) or `cutmix_minmax`; applied with
probability `prob`; targets one-hot smoothed (`label_smoothing / C` off, `1 - s + s / C` on) and
mixed by lambda.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING

import numpy as np

from forebay._checks import fields, fraction, not_negative, one_or_more, span_from_zero
from forebay._once import once
from forebay._typing import Array, Batch, NDArray
from forebay.geometric import Params
from forebay.options import DType, MixupMode
from forebay.random import batch_draws, uniform

if TYPE_CHECKING:
    import torch

    from forebay import _forebay
    from forebay import kernel as K
    from forebay.kernel import KernelStage


@dataclass(frozen=True)
class Mixup:
    """Mix each image with a partner and blend their labels, as timm's `Mixup` and CutMix do.

    Image `i` is mixed with image `B - 1 - i`. The stage reads `column`, float `[B, C, H, W]` or
    `[B, T, C, H, W]` after `Normalize`, and the integer `label` column, `[B]`. It writes the mixed
    images back to `column` and the float32 soft targets, `[B, num_classes]`, to `key`. The local
    batch size must be even.

    Args:
        mixup_alpha: The Beta parameter of Mixup's mixing weight, drawn from `Beta(a, a)`. 0 turns
            Mixup off.
        cutmix_alpha: The Beta parameter of CutMix's mixing weight. 0 turns CutMix off, unless
            `cutmix_minmax` is set.
        cutmix_minmax: `(min, max)`: the CutMix box's side as a fraction of the image's side, used
            instead of `cutmix_alpha` to size the box. `None` sizes it from the mixing weight, as
            timm's `rand_bbox` does.
        prob: The probability of mixing at all, per batch, pair or element according to `mode`.
        switch_prob: The probability of CutMix rather than Mixup when both are on.
        mode: The [`forebay.MixupMode`][forebay.MixupMode]. With `BATCH`, one draw mixes the whole
            batch with its reversed order. With `PAIR` or `ELEM`, each pair or each element gets its
            own draw.
        correct_lam: Correct the mixing weight to the CutMix box's area after it is clipped to the
            image, as timm does.
        label_smoothing: The label smoothing applied to the one-hot targets before mixing.
        num_classes: The number of classes, `C`, in the soft targets.
        column: The image column to mix.
        label: The integer class label column.
        key: The batch key the soft targets are written to.

    Raises:
        TypeError: `mode` is a string rather than a `forebay.MixupMode`.
        ValueError: `prob`, `switch_prob` or `label_smoothing` is not from 0 to 1, or
            `num_classes` is below 1, an alpha is negative, or Mixup and CutMix are both off.
    """

    _: KW_ONLY
    num_classes: int
    mixup_alpha: float = 0.8
    cutmix_alpha: float = 1.0
    cutmix_minmax: tuple[float, float] | None = None
    prob: float = 1.0
    switch_prob: float = 0.5
    mode: MixupMode = MixupMode.BATCH
    correct_lam: bool = True
    label_smoothing: float = 0.1
    column: str = "image"
    label: str = "label"
    key: str = "target"

    def __post_init__(self) -> None:
        fields(fraction, self, "prob switch_prob label_smoothing")
        fields(one_or_more, self, "num_classes")
        fields(not_negative, self, "mixup_alpha cutmix_alpha")
        fields(span_from_zero, self, "cutmix_minmax")
        if not (self.mixup_alpha or self.cutmix_alpha or self.cutmix_minmax):
            raise ValueError(
                "Mixup: mixup_alpha and cutmix_alpha are both 0, which turns both off: leave the "
                "stage out, or give one of them a value"
            )
        object.__setattr__(self, "mode", MixupMode.of(self.mode, "Mixup(mode=)"))


from forebay._forebay import DrawOp as _D  # noqa: E402

_OP, _OP_BETA = int(_D.Mixup), int(_D.MixupBeta)
_GAMMA_TRIES = 64


def _u(draw: int, op: int, k: int) -> float:
    return float(uniform(int(draw), op, k))


def _gamma(pos: int, a: float, op: int) -> float:
    """Gamma(a, 1) keyed at uniforms 10..203 of `op` (Marsaglia and Tsang; a < 1 boosted)."""
    boost = a < 1.0
    d = (a + 1.0 if boost else a) - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    g = d
    for t in range(_GAMMA_TRIES):
        k = 10 + 3 * t
        u1 = max(_u(pos, op, k), 1e-300)
        x = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * _u(pos, op, k + 1))
        v = (1.0 + c * x) ** 3
        if v <= 0.0:
            continue
        if math.log(max(_u(pos, op, k + 2), 1e-300)) < 0.5 * x * x + d - d * v + d * math.log(v):
            g = d * v
            break
    if boost:
        g *= max(_u(pos, op, 10 + 3 * _GAMMA_TRIES), 1e-300) ** (1.0 / a)
    return g


def _beta(pos: int, a: float) -> float:
    x, y = _gamma(pos, a, _OP), _gamma(pos, a, _OP_BETA)
    return x / (x + y) if x + y > 0 else 0.5


def _draw(mx: Mixup, pos: int) -> tuple[float, bool]:
    """(lam, use_cutmix) as timm's _params_per_batch / one element of _params_per_elem."""
    if _u(pos, _OP, 0) >= mx.prob:
        return 1.0, False
    if mx.mixup_alpha > 0 and (mx.cutmix_alpha > 0 or mx.cutmix_minmax is not None):
        cut = _u(pos, _OP, 1) < mx.switch_prob
    else:
        cut = mx.mixup_alpha <= 0
    a = (mx.cutmix_alpha or 1.0) if cut else mx.mixup_alpha
    return _beta(pos, a), bool(cut)


def _box(mx: Mixup, pos: int, h: int, w: int, lam: float) -> tuple[int, int, int, int]:
    """Return timm's rand_bbox (or the cutmix_minmax box)."""

    def int_in(lo: int, hi: int, k: int) -> int:
        return lo + math.floor(_u(pos, _OP, k) * (hi - lo))

    mm = mx.cutmix_minmax
    if mm is not None:
        ch, cw = (
            int_in(int(h * mm[0]), int(h * mm[1]), 210),
            int_in(int(w * mm[0]), int(w * mm[1]), 211),
        )
        yl, xl = int_in(0, h - ch + 1, 212), int_in(0, w - cw + 1, 213)
        return yl, yl + ch, xl, xl + cw
    r = math.sqrt(1 - lam)
    ch, cw = int(h * r), int(w * r)
    cy, cx = int_in(0, h, 210), int_in(0, w, 211)
    return (
        min(max(cy - ch // 2, 0), h),
        min(max(cy + (ch + 1) // 2, 0), h),
        min(max(cx - cw // 2, 0), w),
        min(max(cx + (cw + 1) // 2, 0), w),
    )


def _native(mx: Mixup) -> _forebay.MixupSpec:
    """`mx` as forebay_plan::augment's spec (forebay._forebay.MixupSpec, defined in Rust)."""
    from forebay import _forebay as F

    mm = (
        None
        if mx.cutmix_minmax is None
        else (float(mx.cutmix_minmax[0]), float(mx.cutmix_minmax[1]))
    )
    return F.MixupSpec(
        mixup_alpha=float(mx.mixup_alpha),
        cutmix_alpha=float(mx.cutmix_alpha),
        cutmix_minmax=mm,
        prob=float(mx.prob),
        switch_prob=float(mx.switch_prob),
        mode=getattr(F.MixupMode, mx.mode.value.capitalize()),
        correct_lam=bool(mx.correct_lam),
        label_smoothing=float(mx.label_smoothing),
        num_classes=int(mx.num_classes),
    )


def params(mx: Mixup, draw_keys: Sequence[int] | NDArray, h: int, w: int) -> Params:
    """Make the Mixup / CutMix draws, per element, in Rust.

    Made by `forebay_plan::augment::mixup_params`; `params_reference` is the same draws in Python.

    Args:
        mx: The Mixup spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        h: Image height in pixels.
        w: Image width in pixels.

    Returns:
        `lam` `[B]` (after the CutMix area correction), `cutmix` `[B]` bool, `box` `[B, 4]`
        `(yl, yh, xl, xh)` and `partner` `[B]` (`B - 1 - i`).
    """
    from forebay import _forebay
    from forebay.geometric import _from_native

    pos = np.asarray(draw_keys, np.int64).reshape(-1)
    d = _from_native(_forebay.mixup_draws(_native(mx), pos, int(h), int(w)))
    d["partner"] = np.arange(len(pos))[::-1].copy()
    return d


def params_reference(mx: Mixup, draw_keys: Sequence[int] | NDArray, h: int, w: int) -> Params:
    """Make `params` in Python: timm's decisions on the keyed draws.

    One draw per batch (keyed by its first draw key), per pair or per element, by `mx.mode`.

    Args:
        mx: The Mixup spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        h: Image height in pixels.
        w: Image width in pixels.

    Returns:
        The draws, as `params`.

    Raises:
        ValueError: The (local) batch size is odd.
    """
    pos = np.asarray(draw_keys, np.int64)
    B = len(pos)
    if B % 2:
        raise ValueError("Mixup: the (local) batch size must be even")
    lam, cut, box = np.ones(B), np.zeros(B, bool), np.zeros((B, 4), np.int64)

    def one(p: int) -> tuple[float, bool, tuple[int, int, int, int]]:
        li, ci = _draw(mx, p)
        b = (0, 0, 0, 0)
        if li != 1.0 and ci:
            b = _box(mx, p, h, w, li)
            if mx.correct_lam or mx.cutmix_minmax is not None:
                li = 1.0 - (b[1] - b[0]) * (b[3] - b[2]) / float(h * w)
        return li, ci and li != 1.0, b

    n = {MixupMode.BATCH: min(B, 1), MixupMode.PAIR: B // 2, MixupMode.ELEM: B}[mx.mode]
    for i in range(n):
        li, ci, b = one(int(pos[i]))
        for j in {MixupMode.BATCH: range(B), MixupMode.PAIR: (i, B - 1 - i), MixupMode.ELEM: (i,)}[
            mx.mode
        ]:
            lam[j], cut[j], box[j] = li, ci, b
    return dict(lam=lam, cutmix=cut, box=box, partner=np.arange(B)[::-1].copy())


#: Kernel block sizes of the mix and the soft-target kernels.
MIX_BLOCK, TARGET_BLOCK = 512, 256


def kernels(mx: Mixup, x: str = "x", labels: str = "labels") -> list[K.Kernel]:
    """Build Mixup / CutMix on the user kernel interface (`forebay.kernel`), prebuilt in the wheel.

    The mix of column `x` into `mx.column` and the soft targets of `labels` into `mx.key`, from
    the per-batch draw tables `_lam` (float32 `[B]`), `_cut` (int32 `[B]`) and `_box` (int64
    `[B, 4]`) that `forebay_plan::augment::mixup_params` makes.

    Args:
        mx: The Mixup spec.
        x: Name of the float input column `[B, (T,) C, H, W]`, one draw per sample.
        labels: Name of the int label column `[B]`.

    Returns:
        The mix kernel and the soft-target kernel.
    """
    from forebay import kernel as K

    B, H, W = K.dim(x, 0), K.dim(x, -2), K.dim(x, -1)
    ct = K.numel(x) // (B * H * W)
    hw = H * W
    s, c = mx.label_smoothing, float(mx.num_classes)
    mix = K.Kernel(
        "forebay.kernels.mixup:mixup_mix",
        args={
            "x": K.In(x),
            "out": K.Out(mx.column, K.dtype_like(x), K.like(x)),
            "lam": K.In("_lam", DType.FLOAT32),
            "cut": K.In("_cut", DType.INT32),
            "box": K.In("_box", DType.INT64),
            "B": B,
            "CT": ct,
            "H": H,
            "W": W,
            "s_b": K.i64(ct * hw),
            "s_c": K.i64(hw),
            "s_h": K.i64(W),
            "s_w": K.i64(1),
            "o_b": K.i64(ct * hw),
            "o_c": K.i64(hw),
            "o_h": K.i64(W),
            "o_w": K.i64(1),
        },
        grid=(B, K.cdiv(hw, MIX_BLOCK)),
        constexprs={"BLOCK": MIX_BLOCK},
        name=K.Name("mixup_mix", x),
        variants=tuple({x: d} for d in (DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16)),
    )
    targets = K.Kernel(
        "forebay.kernels.mixup:mixup_targets",
        args={
            "labels": K.In(labels),
            "lam": K.In("_lam", DType.FLOAT32),
            "out": K.Out(mx.key, DType.FLOAT32, (B, int(mx.num_classes))),
            "B": B,
            "C": int(mx.num_classes),
            "OFF": float(s / c),
            "ON": float(1.0 - s + s / c),
        },
        grid=(B, -(-int(mx.num_classes) // TARGET_BLOCK)),
        constexprs={"BLOCK": TARGET_BLOCK},
        name=K.Name("mixup_targets", labels),
        variants=tuple({labels: d} for d in (DType.INT64, DType.INT32)),
    )
    return [mix, targets]


def declarations() -> list[K.Kernel]:
    """Return this module's built-in kernel declarations (`forebay.kernels.aot` prebuilds them)."""
    return kernels(Mixup(num_classes=2))


_STAGES: dict[Mixup, KernelStage] = {}


_CPU_EXECS: dict[Mixup, _forebay.CpuMixupExec] = {}


def _cpu_exec(mx: Mixup) -> _forebay.CpuMixupExec | None:
    """`mx`'s CPU executor (forebay_augment; cached per spec), or None if the extension has none."""
    from forebay import _forebay

    if not hasattr(_forebay, "CpuMixupExec"):
        return None
    return once(_CPU_EXECS, mx, lambda: _forebay.CpuMixupExec(_native(mx)))


def apply(
    x: Array, labels: Array, mx: Mixup, draw_keys: Sequence[int] | NDArray
) -> tuple[Array, Array]:
    """Mix a batch and make its soft targets.

    On CUDA, the draws are made in Rust (`forebay_plan::augment`) and the two kernels are launched
    from Rust through `forebay.kernel`, the user kernel interface. For host arrays, such as NumPy or
    CPU PyTorch, the same draws and arithmetic run in Rust on the CPU, in
    `forebay._forebay.CpuMixupExec`. `apply_reference` is a PyTorch implementation to test against.

    Args:
        x: Float images, `[B, C, H, W]` or `[B, T, C, H, W]`, as float32, bfloat16 or float16.
        labels: `[B]` integer class labels.
        mx: The `Mixup` spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).

    Returns:
        `(mixed images, soft targets)`, where the soft targets are float32 `[B, num_classes]`.

    Raises:
        ValueError: The images or labels have an unsupported dtype or shape, or the number of
            draw_keys or labels is not the batch size.
    """
    from forebay._arrays import cuda_device, dtype_name, host_input, is_host, wrap_like
    from forebay.host import stage_pool

    dev = cuda_device(x)
    cx = _cpu_exec(mx) if dev is None and is_host(x) else None
    if cx is not None:
        pos = np.asarray(draw_keys, np.int64).reshape(-1)
        lab = (
            np.asarray(labels.cpu() if hasattr(labels, "cpu") else labels)
            .astype(np.int64)
            .reshape(-1)
        )
        if len(lab) != len(pos):
            raise ValueError(
                f"mixup: labels: {len(pos)} integers, got shape {list(np.shape(labels))}"
            )
        xo, t = cx.run(host_input(x), lab, pos, pool=stage_pool())
        return wrap_like(xo, x), wrap_like(t, x)
    if dev is None:
        return apply_reference(x, labels, mx, draw_keys)
    if dtype_name(x.dtype) not in ("float32", "bfloat16", "float16") or x.ndim not in (4, 5):
        raise ValueError(
            "mixup: float32 / bfloat16 / float16 images [B, (T,) C, H, W], got "
            f"{dtype_name(x.dtype)} {list(x.shape)}"
        )
    pos = np.asarray(draw_keys, np.int64).reshape(-1)
    if len(pos) != x.shape[0]:
        raise ValueError(f"mixup: {x.shape[0]} images for {len(pos)} draw_keys")
    if cuda_device(labels) is None:
        labels = np.ascontiguousarray(np.asarray(labels).astype(np.int64).reshape(-1))
    elif dtype_name(labels.dtype) not in ("int64", "int32"):
        raise ValueError(f"mixup: device labels are int64 / int32, got {dtype_name(labels.dtype)}")
    if int(np.prod(labels.shape)) != len(pos):
        raise ValueError(f"mixup: labels: {len(pos)} integers, got shape {list(labels.shape)}")
    d = params(mx, pos, x.shape[-2], x.shape[-1])
    from forebay.kernel import KernelStage

    st = once(_STAGES, mx, lambda: KernelStage(kernels(mx)))
    out = st(
        {
            "x": x,
            "labels": labels,
            "_lam": d["lam"].astype(np.float32),
            "_cut": d["cutmix"].astype(np.int32),
            "_box": np.ascontiguousarray(d["box"], np.int64),
        }
    )
    return out[mx.column], out[mx.key]


def apply_reference(
    x: torch.Tensor, labels: Array, mx: Mixup, draw_keys: Sequence[int] | NDArray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Mixup / CutMix in torch (one slice per CutMix sample), on `params_reference`'s draws.

    Args:
        x: Float images `[B, ...]`.
        labels: `[B]` integer class labels.
        mx: The Mixup spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).

    Returns:
        `(mixed images, soft targets [B, num_classes] float32)`.
    """
    import torch

    pr = params_reference(mx, draw_keys, x.shape[-2], x.shape[-1])
    B = x.shape[0]
    # Partner of i is B - 1 - i.
    src = x.flip(0)
    lam = torch.as_tensor(pr["lam"], device=x.device, dtype=torch.float32)
    shape = (B,) + (1,) * (x.ndim - 1)
    blend = ~torch.as_tensor(pr["cutmix"], device=x.device)
    out = torch.where(
        blend.view(shape),
        x * lam.view(shape).to(x.dtype) + src * (1 - lam).view(shape).to(x.dtype),
        x,
    )
    for i in np.flatnonzero(pr["cutmix"]):
        yl, yh, xl, xh = (int(v) for v in pr["box"][i])
        out[i, ..., yl:yh, xl:xh] = src[i, ..., yl:yh, xl:xh]
    s, C = mx.label_smoothing, mx.num_classes
    y = torch.as_tensor(labels, device=x.device).long().view(-1)
    y1 = torch.full((B, C), s / C, device=x.device).scatter_(1, y[:, None], 1.0 - s + s / C)
    return out, y1 * lam[:, None] + y1.flip(0) * (1 - lam[:, None])


class MixupStage:
    """The pipeline map stage: `batch[column]` mixed, `batch[out]` the soft targets.

    Args:
        mx: The Mixup spec.
    """

    def __init__(self, mx: Mixup) -> None:
        self.mx = mx

    def writes(self) -> tuple[str, ...]:
        """The keys the stage adds to the batch: the mixed targets."""
        return (self.mx.key,)

    def _native(
        self,
        dtypes: dict[str, str],
        columns: Mapping[str, tuple[int | None, str | None]],
        device: int,
    ) -> _forebay.DeliveryStage:
        """The stage for the image engine's delivery thread.

        `dtypes` are the batch's columns there, to which the targets are added, and `columns` says
        where each is (`_forebay.DeliveryStage`)."""
        from forebay import _forebay
        from forebay.kernel import KernelStage

        mx = self.mx
        st = KernelStage(kernels(mx))
        # (the order in which the Rust stage passes them)
        assert [v for _, v in st.inputs] == ["x", "_lam", "_cut", "_box", "labels"]
        names = (dtypes[mx.column], "float32", "int32", "int64", dtypes[mx.label])
        dtypes[mx.key] = "float32"
        ex = st._prepare(names, device)
        at = columns[mx.column], columns[mx.label]
        return _forebay.DeliveryStage.mixup(ex, _native(mx), *at, mx.key)

    def __call__(self, batch: Batch) -> Batch:
        """Mix the batch's image column and write the soft targets.

        Args:
            batch: Column name to array; needs `batch["draw"]` (or `batch["position"]`), the image
                and label columns.

        Returns:
            A new batch with the mixed images and the soft targets.

        Raises:
            ValueError: The batch has no label column."""
        if self.mx.label not in batch:
            raise ValueError(
                f"forebay.Mixup: the batch has no {self.mx.label!r} to make targets from; read the "
                f"classes with forebay.Fields({self.mx.label!r}) in the Pipeline, or name their "
                "key with Mixup(label=)"
            )
        from forebay._arrays import dtype_name
        from forebay.augment import fused

        out = dict(batch)
        x, draws = batch[self.mx.column], batch_draws(batch)
        if dtype_name(x.dtype) == "uint8":
            # (blended values are fractions of a level)
            x = fused(x, (), draws)
        x, t = apply(x, batch[self.mx.label], self.mx, draws)
        out[self.mx.column], out[self.mx.key] = x, t
        return out

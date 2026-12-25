"""YOLO (ultralytics) Mosaic + RandomPerspective as a batch stage on the GPU.

Used by [`Pipeline.mosaic`][forebay.Pipeline.mosaic].

Each output image is a mosaic of its own image and 3 partners from the batch on a 2s x 2s canvas
(fill 114), the four pinned at a centre (xc, yc) ~ U[s/2, 3s/2) (ultralytics Mosaic._mosaic4
quadrant arithmetic), then warped back to s x s by RandomPerspective's matrix M = T S R C (centre to
the origin, rotation U(-degrees, degrees) with scale U(1 - scale, 1 + scale), shear, translation to
s x U(0.5 - t, 0.5 + t)) with cv2.warpAffine semantics (bilinear, border 114). Boxes follow (their
corners through M, clipped to the image) and are kept by ultralytics' box_candidates (w, h > 2 px,
area > 10% of the scaled original, aspect < 100). Partners come from the batch (ultralytics: a
buffer of recently loaded images); draws keyed by the sample's draw key: deterministic, resumable.

Input: the engine's images resized with the long side `s`, top-left on the canvas
(`.transform(forebay.ResizeShortestEdge(s, max_size=s), forebay.Pad(multiple_of=s))`:
`batch["image_size"]` each `(h, w)`), `batch[boxes]`: per image a float tensor `[n, 4]`
`(x1, y1, x2, y2)` in those pixels and `batch[cls]` `[n]`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from forebay._checks import fields, fraction, not_negative, one_or_more
from forebay._once import once
from forebay._typing import F64, Array, Batch, NDArray
from forebay.geometric import Params
from forebay.random import batch_draws, uniform
from forebay.options import DType

from forebay._forebay import DrawOp as _D  # noqa: E402

if TYPE_CHECKING:
    import torch

    from forebay import _forebay
    from forebay import kernel as K
    from forebay.kernel import KernelStage

_OP = int(_D.Mosaic)


@dataclass(frozen=True)
class Mosaic:
    """Apply ultralytics YOLO's Mosaic, RandomPerspective, RandomHSV and horizontal flip to a batch.

    Each output image is a mosaic of its own image and 3 partners from the batch, laid out on a
    `2s x 2s` canvas and warped back to `s x s`; the `forebay.mosaic` module describes the steps.
    The stage reads the `image` column, `uint8 [B, 3, s, s]` with the long side letterboxed at the
    top left, along with `batch["image_size"]` and the image's boxes and classes, and transforms the
    boxes and classes with the images.

    Args:
        imgsz: The output side `s`, in pixels.
        p: The probability of building a mosaic for a sample. Otherwise the sample's own `s x s`
            image goes through the warp alone.
        degrees: The rotation, drawn from `U(-degrees, degrees)`, in degrees.
        translate: The translation, as a fraction of `s`: the image's centre lands at
            `s x U(0.5 - translate, 0.5 + translate)` on each axis.
        scale: The scale, drawn from `U(1 - scale, 1 + scale)`.
        shear: The shear, drawn from `U(-shear, shear)` degrees on each axis.
        fill: The value, from 0 to 255, of the canvas and the warp's border. ultralytics uses 114.
        hsv: The gains `(h, s, v)` of ultralytics' RandomHSV, applied after the warp; `None` turns
            it off. It uses OpenCV's 8-bit HSV conversion, with fixed-point tables, and one lookup
            table per image.
        fliplr: The probability of flipping an image and its boxes horizontally, as ultralytics'
            RandomFlip.

    `Pipeline.mosaic` finds the boxes and classes by role: the image's `BOXES` follower and its
    first companion.

    Raises:
        ValueError: `p`, `fliplr` or `scale` is not from 0 to 1, `degrees`, `translate` or `shear`
            is negative, or `imgsz` is below 1.
    """

    imgsz: int = 640
    _: KW_ONLY
    p: float = 1.0
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    fill: int = 114
    hsv: tuple[float, float, float] | None = (0.015, 0.7, 0.4)
    fliplr: float = 0.5

    def __post_init__(self) -> None:
        fields(fraction, self, "p fliplr scale")
        fields(not_negative, self, "degrees translate shear")
        fields(one_or_more, self, "imgsz")


def _native(m: Mosaic) -> _forebay.MosaicSpec:
    """`m` as forebay_plan::augment's spec (forebay._forebay.MosaicSpec, defined in Rust)."""
    from forebay import _forebay as F

    hsv = None if not m.hsv else (float(m.hsv[0]), float(m.hsv[1]), float(m.hsv[2]))
    return F.MosaicSpec(
        imgsz=int(m.imgsz),
        p=float(m.p),
        degrees=float(m.degrees),
        translate=float(m.translate),
        scale=float(m.scale),
        shear=float(m.shear),
        fill=int(m.fill),
        hsv=hsv,
        fliplr=float(m.fliplr),
    )


def params(m: Mosaic, draw_keys: Sequence[int] | NDArray) -> Params:
    """Make the Mosaic draws, per output, in Rust.

    Made by `forebay_plan::augment::mosaic_params`; `params_reference` is the same draws in Python.

    Args:
        m: The Mosaic spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).

    Returns:
        Per output: `on` (applied), the 3 `partners` slots (0..B-1, not itself), centre `(yc,
        xc)`, the `3 x 3` matrix `M` (canvas -> output pixels, cv2 convention), the drawn
        `scale`, RandomHSV `gains`, `flip`.
    """
    from forebay import _forebay
    from forebay.geometric import _from_native

    pos = np.asarray(draw_keys, np.int64).reshape(-1)
    return _from_native(_forebay.mosaic_draws(_native(m), pos))


def params_reference(m: Mosaic, draw_keys: Sequence[int] | NDArray) -> Params:
    """Make `params` in Python (numpy).

    Args:
        m: The Mosaic spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).

    Returns:
        The draws, as `params`.
    """
    pos = np.asarray(draw_keys, np.int64)
    B = len(pos)
    u: Callable[[int], F64] = lambda k: uniform(pos, _OP, k)  # noqa: E731
    s = m.imgsz
    on = u(0) <= m.p
    partners = np.stack(
        [np.minimum((u(1 + j) * (B - 1)).astype(np.int64), B - 2) for j in range(3)], 1
    )
    # Skip itself.
    partners = partners + (partners >= np.arange(B)[:, None])
    # int(random.uniform(s / 2, 3 s / 2)).
    yc = (s / 2 + u(4) * s).astype(np.int64)
    xc = (s / 2 + u(5) * s).astype(np.int64)
    M = np.zeros((B, 3, 3))
    scale = np.ones(B)
    for i in range(B):
        # Without the mosaic: the s x s letterboxed image itself.
        size = 2 * s if on[i] else s
        C = np.eye(3)
        C[0, 2] = C[1, 2] = -size / 2
        a = -m.degrees + 2 * m.degrees * u(6)[i]
        sc = (1 - m.scale) + 2 * m.scale * u(7)[i]
        R = np.eye(3)
        ca, sa = math.cos(math.radians(a)) * sc, math.sin(math.radians(a)) * sc
        # cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=sc).
        R[:2, :2] = [
            [ca, sa],
            [-sa, ca],
        ]
        S = np.eye(3)
        S[0, 1] = math.tan(math.radians(-m.shear + 2 * m.shear * u(8)[i]))
        S[1, 0] = math.tan(math.radians(-m.shear + 2 * m.shear * u(9)[i]))
        T = np.eye(3)
        T[0, 2] = ((0.5 - m.translate) + 2 * m.translate * u(10)[i]) * s
        T[1, 2] = ((0.5 - m.translate) + 2 * m.translate * u(11)[i]) * s
        M[i] = T @ S @ R @ C
        scale[i] = sc
    gains = np.stack([2 * u(12 + k) - 1 for k in range(3)], 1) * (
        np.asarray(m.hsv) if m.hsv else 0.0
    )
    flip = u(15) < m.fliplr
    return dict(on=on, partners=partners, yc=yc, xc=xc, M=M, scale=scale, gains=gains, flip=flip)


_SH = 12
_SDIV = np.array([0] + [int(round((255 << _SH) / i)) for i in range(1, 256)], np.int64)
_HDIV = np.array([0] + [int(round((180 << _SH) / (6.0 * i))) for i in range(1, 256)], np.int64)
# OpenCV's sector_data ((b, g, r) entries of {v, p, q, t}) reordered to (r, g, b).
_SECT = np.array([[0, 3, 1], [2, 0, 1], [1, 0, 3], [1, 2, 0], [3, 1, 0], [0, 1, 2]])


def _rgb2hsv(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """OpenCV's 8-bit RGB -> HSV (H 0..179; hsv_shift 12 tables): x uint8 [B, 3, H, W] -> int64."""
    import torch

    dev = x.device
    sdiv, hdiv = torch.as_tensor(_SDIV, device=dev), torch.as_tensor(_HDIV, device=dev)
    r, g, b = (x[:, k].long() for k in range(3))
    v = torch.maximum(torch.maximum(r, g), b)
    diff = v - torch.minimum(torch.minimum(r, g), b)
    vr = torch.where(v == r, -1, 0)
    vg = torch.where(v == g, -1, 0)
    sat = (diff * sdiv[v] + (1 << (_SH - 1))) >> _SH
    h = (vr & (g - b)) + (~vr & ((vg & (b - r + 2 * diff)) + ((~vg) & (r - g + 4 * diff))))
    h = (h * hdiv[diff] + (1 << (_SH - 1))) >> _SH
    h = h + torch.where(h < 0, 180, 0)
    return h, sat, v


def _hsv2rgb(h: torch.Tensor, sat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """OpenCV's 8-bit HSV -> RGB (float32: h x 6/180 as a float32 constant, truncation).

    Within one level of cv2 on 0.02% of pixels (float evaluation order).
    """
    import torch

    f32 = torch.float32
    hh = h.to(f32) * float(np.float32(6.0 / 180))
    ss = sat.to(f32) * float(np.float32(1.0 / 255))
    vv = v.to(f32) * float(np.float32(1.0 / 255))
    hh = torch.where(hh >= 6, hh - 6, hh)
    sector = torch.floor(hh).long()
    f = hh - sector.to(f32)
    sector = torch.where(sector >= 6, 0, sector)
    tab = torch.stack([vv, vv * (1 - ss), vv * (1 - ss * f), vv * (1 - ss * (1 - f))], -1)
    idx = torch.as_tensor(_SECT, device=h.device)[sector]
    out = torch.gather(tab, -1, idx)
    out = torch.where((sat == 0)[..., None], vv[..., None], out)
    return torch.trunc(out * 255).clamp(0, 255).to(torch.uint8).permute(0, 3, 1, 2)


def hsv_jitter(x: torch.Tensor, gains: NDArray) -> torch.Tensor:
    """Apply ultralytics RandomHSV with per-image gains.

    Args:
        x: `uint8 [B, 3, H, W]` RGB images.
        gains: `[B, 3]` gains `r in U(-1, 1) x (hgain, sgain, vgain)`.

    Returns:
        The jittered `uint8 [B, 3, H, W]` images.
    """
    import torch

    from forebay.geometric import to_device

    xs = np.arange(256, dtype=np.float64)
    luts = np.zeros((len(gains), 3, 256), np.int64)
    for i, r in enumerate(gains):
        luts[i, 0] = ((xs + r[0] * 180) % 180).astype(np.uint8)
        luts[i, 1] = np.clip(xs * (r[1] + 1), 0, 255).astype(np.uint8)
        luts[i, 2] = np.clip(xs * (r[2] + 1), 0, 255).astype(np.uint8)
        luts[i, 1, 0] = 0
    lut = to_device(luts, x.device)
    h, sat, v = _rgb2hsv(x)
    B = x.shape[0]
    g: Callable[[int, torch.Tensor], torch.Tensor] = lambda c, t: torch.gather(
        lut[:, c], 1, t.reshape(B, -1)
    ).reshape(t.shape)  # noqa: E731
    return _hsv2rgb(g(0, h), g(1, sat), g(2, v))


def layout(
    s: int, xc: int, yc: int, sizes: Sequence[tuple[int, int]]
) -> list[tuple[int, int, int, int, int, int, int, int, int, int]]:
    """Return ultralytics `Mosaic._mosaic4`'s placement of four patches on the canvas.

    Args:
        s: Output side (the canvas is `2s`).
        xc: Mosaic centre x.
        yc: Mosaic centre y.
        sizes: `(h, w)` of the 4 patches.

    Returns:
        Per patch `(x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b, padw, padh)`: the canvas rectangle,
        the source rectangle, and the box offsets.
    """
    out: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    for i, (h, w) in enumerate(sizes):
        if i == 0:
            x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
            x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
        elif i == 1:
            x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
            x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
        elif i == 2:
            x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
        else:
            x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
            x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)
        out.append((x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b, x1a - x1b, y1a - y1b))
    return out


def inv3(m: npt.ArrayLike) -> F64:
    """Invert `[..., 3, 3]` matrices by `forebay_plan::augment::inv3`'s closed form.

    The same float64 steps, so the kernel's float32 coordinates match bit for bit, where
    `np.linalg.inv`'s last bits differ.

    Args:
        m: Matrices `[..., 3, 3]`.

    Returns:
        The float64 inverses.
    """
    m = np.asarray(m, np.float64)
    a, b, c = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    d, e, f = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    g, h, i = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    ca, cb, cc = e * i - f * h, f * g - d * i, d * h - e * g
    r = 1.0 / (a * ca + b * cb + c * cc)
    return np.stack(
        [
            np.stack([ca * r, (c * h - b * i) * r, (b * f - c * e) * r], -1),
            np.stack([cb * r, (a * i - c * g) * r, (c * d - a * f) * r], -1),
            np.stack([cc * r, (b * g - a * h) * r, (a * e - b * d) * r], -1),
        ],
        -2,
    )


def warp(canvas: torch.Tensor, M: npt.ArrayLike, s: int, fill: float) -> torch.Tensor:
    """Apply `cv2.warpAffine(canvas, M[:2], (s, s), INTER_LINEAR, borderValue=fill)` to a batch.

    Args:
        canvas: Float `[B, 3, H, W]` canvases.
        M: `[B, 3, 3]` matrices (canvas -> output pixels).
        s: Output side.
        fill: Border value.

    Returns:
        Float `[B, 3, s, s]`.
    """
    import torch

    B, _, H, W = canvas.shape
    dev = canvas.device
    # (float32 coordinates, as the kernel: the inverse matrix rounded to float32, then x, y)
    Minv = torch.as_tensor(inv3(M), dtype=torch.float32, device=dev)
    yy, xx = torch.meshgrid(
        torch.arange(s, device=dev, dtype=torch.float32),
        torch.arange(s, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    sx = Minv[:, 0, 0, None, None] * xx + Minv[:, 0, 1, None, None] * yy + Minv[:, 0, 2, None, None]
    sy = Minv[:, 1, 0, None, None] * xx + Minv[:, 1, 1, None, None] * yy + Minv[:, 1, 2, None, None]
    grid = torch.stack([(2 * sx + 1) / W - 1, (2 * sy + 1) / H - 1], -1)
    out = torch.nn.functional.grid_sample(
        canvas - fill, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return out + fill


def box_candidates(
    b1: F64,
    b2: F64,
    wh_thr: float = 2,
    ar_thr: float = 100,
    area_thr: float = 0.1,
    eps: float = 1e-16,
) -> npt.NDArray[np.bool_]:
    """Select the boxes that survive the warp (ultralytics `box_candidates`).

    Args:
        b1: Boxes before the warp (already scaled), xyxy `[n, 4]`.
        b2: The same boxes after the warp, xyxy `[n, 4]`.
        wh_thr: Minimum width and height in pixels after the warp.
        ar_thr: Maximum aspect ratio (either way).
        area_thr: Minimum area ratio after / before.
        eps: Division guard.

    Returns:
        `[n]` bool, kept.
    """
    w1, h1 = b1[:, 2] - b1[:, 0], b1[:, 3] - b1[:, 1]
    w2, h2 = b2[:, 2] - b2[:, 0], b2[:, 3] - b2[:, 1]
    ar = np.maximum(w2 / (h2 + eps), h2 / (w2 + eps))
    return (w2 > wh_thr) & (h2 > wh_thr) & (w2 * h2 / (w1 * h1 + eps) > area_thr) & (ar < ar_thr)


#: Kernel block size of the compose kernel.
BLOCK = 256


def kernels(m: Mosaic, x: str = "x", key: str = "image") -> list[K.Kernel]:
    """Build the Mosaic composition as a `forebay.kernel.Kernel` declaration (prebuilt).

    Composes the `uint8 [B, 3, s, s]` column `x` into `key`, from the per-batch tables `_prm`,
    `_rect`, `_lut`, `_tabs`, `_flip` that `forebay_plan::augment::mosaic_tables` makes.

    Args:
        m: The Mosaic spec.
        x: Name of the input image column.
        key: Name of the output image column.

    Returns:
        The compose kernel.
    """
    from forebay import kernel as K

    B, S = K.dim(x, 0), K.dim(x, -1)
    return [
        K.Kernel(
            "forebay.kernels.mosaic:mosaic_compose",
            args={
                "img": K.In(x, DType.UINT8),
                "out": K.Out(key, DType.UINT8, K.like(x)),
                "prm": K.In("_prm", DType.FLOAT64),
                "rect": K.In("_rect", DType.INT32),
                "lut": K.In("_lut", DType.UINT8),
                "tabs": K.In("_tabs", DType.INT32),
                "flip": K.In("_flip", DType.INT32),
                "S": S,
                "CW": 2 * S,
                "fill": float(m.fill),
                "HSV": int(m.hsv is not None),
            },
            grid=(B, K.cdiv(S * S, BLOCK)),
            constexprs={"BLOCK": BLOCK},
            name="mosaic_compose",
            variants=({x: DType.UINT8},),
        )
    ]


def declarations() -> list[K.Kernel]:
    """Return this module's built-in kernel declarations (`forebay.kernels.aot` prebuilds them)."""
    return kernels(Mosaic())


_STAGES: dict[Mosaic, KernelStage] = {}


_CPU_EXECS: dict[Mosaic, _forebay.CpuMosaicExec] = {}


def _cpu_exec(m: Mosaic) -> _forebay.CpuMosaicExec | None:
    """The CPU executor of `m` (forebay_augment; cached per spec), or None if there is none."""
    from forebay import _forebay

    if not hasattr(_forebay, "CpuMosaicExec"):
        return None
    return once(_CPU_EXECS, m, lambda: _forebay.CpuMosaicExec(_native(m)))


def apply(
    images: Array,
    sizes: npt.ArrayLike,
    boxes: Sequence[Array],
    cls: Sequence[Array],
    m: Mosaic,
    draw_keys: Sequence[int] | NDArray,
) -> tuple[Array, list[Array], list[Array]]:
    """Build the mosaics of a batch.

    On CUDA the draws and boxes are made on the host in Rust
    (`forebay_plan::augment::mosaic_tables`) and the images composed by one kernel launched from
    Rust (`forebay.kernel`, the user kernel interface); on host arrays (NumPy, CPU PyTorch) the same
    tables and composition run in Rust on the CPU (`forebay._forebay.CpuMosaicExec`);
    `apply_reference` is the torch implementation. Boxes and classes come back as host arrays of the
    images' library.

    Args:
        images: `uint8 [B, 3, s, s]` images.
        sizes: `[B, 2]` `(h, w)` of each image's content.
        boxes: Per image, xyxy boxes `[n, 4]`.
        cls: Per image, class ids `[n]`.
        m: The Mosaic spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).

    Returns:
        `(images uint8 [B, 3, s, s], boxes: list of [n, 4] float32, cls: list of [n] int64)`.

    Raises:
        ValueError: On the GPU, images that are not `uint8 [B, 3, s, s]`.
    """
    from forebay import _forebay
    from forebay._arrays import cuda_device, dtype_name, host_input, is_host, wrap_like
    from forebay.host import stage_pool

    # Reads a flat contiguous array through its buffer.
    def host(a: Array, dt: npt.DTypeLike) -> NDArray:
        return np.ascontiguousarray(np.asarray(a.cpu() if hasattr(a, "cpu") else a, dt).reshape(-1))

    pos = host(draw_keys, np.int64)
    hw = host(sizes, np.int64)
    dev = cuda_device(images)
    cx = _cpu_exec(m) if dev is None and is_host(images) else None
    if cx is not None:
        img, packed = cx.run(
            host_input(images),
            pos,
            hw,
            [host(b, np.float64) for b in boxes],
            [host(c, np.int64) for c in cls],
            pool=stage_pool(),
        )
        return (wrap_like(img, images), *_per_image(packed, images))
    if dev is None:
        return apply_reference(images, sizes, boxes, cls, m, draw_keys)
    s = int(m.imgsz)
    if dtype_name(images.dtype) != "uint8" or tuple(images.shape[1:]) != (3, s, s):
        raise ValueError(
            f"mosaic: uint8 images [B, 3, {s}, {s}] on the GPU expected, got "
            f"{dtype_name(images.dtype)} {list(images.shape)}"
        )
    t, packed = _forebay.mosaic_tables(
        _native(m), pos, hw, [host(b, np.float64) for b in boxes], [host(c, np.int64) for c in cls]
    )
    from forebay.geometric import _from_native

    t = _from_native(t)
    from forebay.kernel import KernelStage

    st = once(_STAGES, m, lambda: KernelStage(kernels(m)))
    out = st({"x": images, **{"_" + k: np.ascontiguousarray(v) for k, v in t.items()}})["image"]
    return (wrap_like(out, images), *_per_image(packed, images))


def _per_image(
    packed: tuple[bytearray, bytearray, list[int]], like: Array
) -> tuple[list[Array], list[Array]]:
    """Return packed boxes `[m, 4]` and classes `[m]` as per-image host arrays of `like`'s library.

    One array each is split into views (PyTorch, NumPy); other libraries get each piece wrapped."""
    from forebay._arrays import library, wrap_like

    b, c, counts = packed
    boxes, cls = np.frombuffer(b, np.float32).reshape(-1, 4), np.frombuffer(c, np.int64)
    lib = library(like)
    if lib == "torch":
        import torch

        tb: Any = torch.from_numpy(boxes)
        tc: Any = torch.from_numpy(cls)
        return list(tb.split(counts)), list(tc.split(counts))
    cut = np.cumsum(counts)[:-1]
    bs, cs = np.split(boxes, cut), np.split(cls, cut)
    if lib in ("numpy", "forebay"):
        return list(bs), list(cs)
    return [wrap_like(x, like) for x in bs], [wrap_like(x, like) for x in cs]


def apply_reference(
    images: torch.Tensor,
    sizes: npt.ArrayLike,
    boxes: Sequence[npt.ArrayLike],
    cls: Sequence[npt.ArrayLike],
    m: Mosaic,
    draw_keys: Sequence[int] | NDArray,
    draws: Params | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Build the mosaics in torch (canvases, grid_sample, the HSV tables).

    Args:
        images: `uint8 [B, 3, s, s]` images.
        sizes: `[B, 2]` `(h, w)` of each image's content.
        boxes: Per image, xyxy boxes `[n, 4]`.
        cls: Per image, class ids `[n]`.
        m: The Mosaic spec.
        draw_keys: Each sample's draw key (`batch["draw"]`).
        draws: Draws to use instead of `params_reference`'s, e.g. `params()`'s, to test the
            composition alone: the two agree to 1e-12, and float32 coordinates can turn that
            into a rounding flip the HSV step amplifies.

    Returns:
        `(images, boxes, cls)`, as `apply`.
    """
    import torch

    pr = params_reference(m, draw_keys) if draws is None else draws
    B = images.shape[0]
    s = m.imgsz
    dev = images.device
    sizes = np.asarray(sizes, np.int64)
    canvases = torch.full((B, 3, 2 * s, 2 * s), float(m.fill), device=dev)
    out_boxes, out_cls = [], []
    for i in range(B):
        if not pr["on"][i]:
            # Warped as an s x s image.
            canvases[i, :, :s, :s] = images[i].float()
            bx = [np.asarray(boxes[i], np.float64).reshape(-1, 4)]
            cl = [np.asarray(cls[i]).reshape(-1)]
        else:
            idx = [i, *pr["partners"][i].tolist()]
            lay = layout(s, int(pr["xc"][i]), int(pr["yc"][i]), [tuple(sizes[j]) for j in idx])
            bx, cl = [], []
            for j, (x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b, pw, ph) in zip(idx, lay):
                if x2a > x1a and y2a > y1a:
                    canvases[i, :, y1a:y2a, x1a:x2a] = images[j, :, y1b:y2b, x1b:x2b].float()
                b = np.asarray(boxes[j], np.float64).reshape(-1, 4) + [pw, ph, pw, ph]
                bx.append(b)
                cl.append(np.asarray(cls[j]).reshape(-1))
        b = np.concatenate(bx) if bx else np.zeros((0, 4))
        c = np.concatenate(cl) if cl else np.zeros(0, np.int64)
        # ultralytics _cat_labels: clip to the mosaic, drop zero-area boxes.
        if pr["on"][i]:
            b = np.clip(b, 0, 2 * s)
            keep = ((b[:, 2] - b[:, 0]) > 0) & ((b[:, 3] - b[:, 1]) > 0)
            b, c = b[keep], c[keep]
        # RandomPerspective boxes: the corners through M, clipped; box_candidates vs the scaled box.
        M = pr["M"][i]
        n = len(b)
        if n:
            xy = np.ones((n * 4, 3))
            xy[:, :2] = b[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(n * 4, 2)
            xy = (xy @ M.T)[:, :2].reshape(n, 8)
            x, y = xy[:, [0, 2, 4, 6]], xy[:, [1, 3, 5, 7]]
            nb = np.stack([x.min(1), y.min(1), x.max(1), y.max(1)], 1)
            nb[:, [0, 2]] = nb[:, [0, 2]].clip(0, s)
            nb[:, [1, 3]] = nb[:, [1, 3]].clip(0, s)
            keep = box_candidates(b * pr["scale"][i], nb)
            nb, c = nb[keep], c[keep]
        else:
            nb = np.zeros((0, 4))
        out_boxes.append(torch.as_tensor(nb, dtype=torch.float32))
        out_cls.append(torch.as_tensor(c, dtype=torch.int64))
    out = warp(canvases, pr["M"], s, float(m.fill)).round().clamp(0, 255).to(torch.uint8)
    if m.hsv:
        out = hsv_jitter(out, pr["gains"])
    # RandomFlip (horizontal): image and boxes.
    for fi in np.flatnonzero(pr["flip"]):
        out[fi] = out[fi].flip(-1)
        fb = out_boxes[fi].clone()
        out_boxes[fi][:, 0], out_boxes[fi][:, 2] = s - fb[:, 2], s - fb[:, 0]
    return out, out_boxes, out_cls


class MosaicStage:
    """The pipeline map stage: the image, the boxes and class columns replaced by their mosaics.

    The boxes and their companions come per image, as lists of arrays (keys a `.map` adds), ragged,
    as every image's rows end to end beside `forebay.keys.offsets_of(key)`, or padded, `(B, n, ...)`
    beside `forebay.keys.length_of(key)` (a `Tensor` source's, `pad=n`); each is delivered as it
    came, a padded one padded to `n` or to the longest image's rows when a mosaic holds more.

    Args:
        m: The Mosaic spec.
        boxes: The key of each image's `[n, 4]` boxes, as `(x0, y0, x1, y1)`.
        cls: The key of each image's `[n]` class ids.
        companions: More columns with one element per box (per image, like the classes), moved with
            the boxes.
        kept: The batch key of where each kept box comes from (`None`: not written): per image,
            int64 `[n, 2]`, the slot of the batch whose boxes it was (a mosaic takes boxes from four
            images) and its index in them.
        image: The key of the images.
    """

    def __init__(
        self,
        m: Mosaic,
        boxes: str,
        cls: str,
        companions: tuple[str, ...] = (),
        kept: str | None = None,
        image: str = "image",
    ) -> None:
        self.m, self.boxes, self.cls, self.companions, self.kept = (
            m,
            boxes,
            cls,
            tuple(companions),
            kept,
        )
        self.image = image

    def writes(self) -> tuple[str, ...]:
        """The keys the stage adds to the batch: the kept boxes' sources, when asked for.

        It replaces the image, boxes, class and companion columns."""
        return () if self.kept is None else (self.kept,)

    def _native(
        self, columns: Mapping[str, tuple[int | None, str | None]], device: int
    ) -> _forebay.DeliveryStage:
        """The stage for a delivery thread, of padded boxes and companions.

        `columns` says where each batch column is (`_forebay.DeliveryStage`)."""
        from forebay import _forebay
        from forebay.kernel import KernelStage
        from forebay.keys import length_of

        st = KernelStage(kernels(self.m))
        # (the order in which the Rust stage passes them)
        assert [v for _, v in st.inputs] == ["x", "_prm", "_rect", "_lut", "_tabs", "_flip"]
        ex = st._prepare(("uint8", "float64", "int32", "uint8", "int32", "int32"), device)
        boxes, *carried = (
            (c, (columns[c], columns[length_of(c)]))
            for c in (self.boxes, self.cls, *self.companions)
        )
        return _forebay.DeliveryStage.mosaic(
            ex, _native(self.m), columns[self.image], boxes[1], carried, self.kept
        )

    def __call__(self, batch: Batch) -> Batch:
        """Build the batch's mosaics.

        Args:
            batch: Column name to array; needs the image, `image_size`, `position` and the boxes /
                class columns.

        Returns:
            A new batch with the image, boxes and class columns replaced.
        """
        from forebay.keys import length_of, offsets_of

        out = dict(batch)
        cols = (self.boxes, self.cls, *self.companions)
        ragged = {c for c in cols if offsets_of(c) in batch}
        padded = {c for c in cols if c not in ragged and length_of(c) in batch}
        per = {
            c: _split(batch[c], batch[offsets_of(c)])
            if c in ragged
            else _unpad(batch[c], batch[length_of(c)])
            if c in padded
            else batch[c]
            for c in cols
        }
        if not self.companions and self.kept is None:
            img, bx, cl = apply(
                batch[self.image],
                np.asarray(batch["image_size"]),
                per[self.boxes],
                per[self.cls],
                self.m,
                batch_draws(batch),
            )
            out[self.image], got = img, {self.boxes: bx, self.cls: cl}
        else:
            # One selection for all companions: the boxes carry their batch-wide index through the
            # mosaic in place of the classes, and each companion is gathered at the kept indices.
            counts = [len(b) for b in per[self.boxes]]
            first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
            ids = [np.arange(first[i], first[i + 1], dtype=np.int64) for i in range(len(counts))]
            img, bx, kept = apply(
                batch[self.image],
                np.asarray(batch["image_size"]),
                per[self.boxes],
                ids,
                self.m,
                batch_draws(batch),
            )
            out[self.image], got = img, {self.boxes: bx}
            at = [np.asarray(k, np.int64) for k in kept]
            for c in (self.cls, *self.companions):
                col = per[c]
                if len(col) != len(counts) or any(len(v) != n for v, n in zip(col, counts)):
                    raise ValueError(
                        f"Mosaic: companion {c!r} does not have one element per box of "
                        f"{self.boxes!r} in every image"
                    )
                flat = np.concatenate([_host(v) for v in col]) if counts else np.zeros(0)
                got[c] = [_like(flat[k], col[0] if len(col) else None) for k in at]
            if self.kept is not None:
                owner = np.repeat(np.arange(len(counts)), counts)
                out[self.kept] = [
                    np.stack([owner[k], k - first[owner[k]]], 1).astype(np.int64) for k in at
                ]
        for c, v in got.items():
            if c in padded:
                out[c], out[length_of(c)] = _padded(v, batch[c], batch[length_of(c)])
                continue
            if c not in ragged:
                out[c] = v
                continue
            values, offsets = _joined(v, batch[c], batch[offsets_of(c)])
            out[c], out[offsets_of(c)] = values, offsets
            if length_of(c) in batch:
                out[length_of(c)] = offsets[1:] - offsets[:-1]
        return out


def _host(v: Any) -> np.ndarray:
    """A host array of `v` (a NumPy array or a torch tensor)."""
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)


def _split(values: Any, offsets: Any) -> list[Any]:
    """A ragged column's rows per image."""
    o = _host(offsets).astype(np.int64)
    return [values[int(o[i]) : int(o[i + 1])] for i in range(len(o) - 1)]


def _unpad(values: Any, lengths: Any) -> list[Any]:
    """A padded column's rows per image."""
    n = _host(lengths).astype(np.int64)
    return [values[i, : int(n[i])] for i in range(len(n))]


def _padded(parts: list[Any], like: Any, like_lengths: Any) -> tuple[Any, Any]:
    """Per-image rows as a padded column, `(values, lengths)`, in the library and device of `like`.

    Padded with zeros to `like`'s rows, or to the longest image's."""
    host = [_host(p) for p in parts]
    n = np.asarray([len(p) for p in host], np.int64)
    first = _host(like[:1])
    out = np.zeros(
        (len(host), max(first.shape[1], int(n.max(initial=0))), *first.shape[2:]), first.dtype
    )
    for i, p in enumerate(host):
        out[i, : len(p)] = p
    if type(like).__module__.startswith("torch"):
        import torch

        return torch.as_tensor(out, device=like.device), torch.as_tensor(
            n, device=like_lengths.device
        ).to(like_lengths.dtype)
    return out, n.astype(np.asarray(like_lengths).dtype)


def _joined(parts: list[Any], like: Any, like_offsets: Any) -> tuple[Any, Any]:
    """Per-image rows as a ragged column, `(values, offsets)`, in `like`'s library and device."""
    host = [_host(p) for p in parts]
    o = np.concatenate([[0], np.cumsum([len(p) for p in host])]).astype(np.int64)
    flat = np.concatenate(host) if host else _host(like)[:0]
    if type(like).__module__.startswith("torch"):
        import torch

        return (
            torch.as_tensor(flat.astype(_host(like[:0]).dtype), device=like.device),
            torch.as_tensor(o, device=like_offsets.device),
        )
    return flat.astype(np.asarray(like).dtype), o.astype(np.asarray(like_offsets).dtype)


def _like(a: np.ndarray, like: object) -> Any:
    """Host array `a` in `like`'s array library (a CPU torch tensor for one, else NumPy)."""
    if like is not None and type(like).__module__.startswith("torch"):
        import torch

        return torch.from_numpy(np.ascontiguousarray(a))
    return a

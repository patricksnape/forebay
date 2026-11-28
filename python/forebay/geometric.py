"""Typed joint geometric transforms on the GPU: one draw per sample, applied consistently to every
target column by its role (forebay.kinds):

- image: resampled (bilinear), stays uint8; mask: nearest; depth: bilinear, values kept;
- vector_field (optical flow, normals): resampled, then each component scaled by the resize and
  negated by a flip;
- points [B, N, 2] / boxes [B, N, 4] (x, y in source pixels; pixel i spans [i, i + 1)): mapped.

    pipe = (fb.Pipeline(plan).image(column="img1", ...).image(column="img2", ...)
            .tensor("flow", "float32", (436, 1024, 2))
            .geometric(fb.RandomScaleCrop((368, 768), scale=(-0.2, 0.6)), fb.HFlip(0.5), fb.VFlip(0.1)))

Draws are a pure function of (plan seed, the sample's global stream position, op): the same for any
rank layout, thread count or resume. RandomScaleCrop, HFlip and VFlip follow RAFT's FlowAugmentor
(scale 2^U(lo, hi) with p `p`, per-axis stretch 2^U(-s, s) with p `stretch_p`, scaled size at
least crop + margin, random crop; flips after the resize, before the crop). Layouts: image lanes
give [B, C, H, W]; raw tensors [B, H, W, C] (C = 2 for flow); masks / depth may be [B, H, W].
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast, overload

import numpy as np
import numpy.typing as npt

from forebay._forebay import DrawOp as _D  # (the draw op ids, defined in Rust)
from forebay._typing import F64, U8, Batch, NDArray
from forebay.options import Coords, Dist, Role

if TYPE_CHECKING:
    import torch

    from forebay import _forebay
    from forebay._forebay import _DrawValue
    from forebay import Dataset, Pack

#: The draws / maps of `params`: name -> numpy array, int or bool.
Params = dict[str, Any]  # (values mix arrays, ints and bools: one table per batch)


def to_device(a: npt.ArrayLike, dev: str | torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    """numpy / Python values -> a tensor on `dev` without blocking the host: a pinned staging copy
    and a non-blocking copy (a plain torch.as_tensor(..., device=cuda) from pageable memory waits for
    the stream's queued work, which serialised the augment stages against the GPU)."""
    import torch

    t = torch.as_tensor(np.ascontiguousarray(a))
    if dtype is not None:
        t = t.to(dtype)
    dev = torch.device(dev)
    if dev.type != "cuda":
        return t.to(dev)
    return t.pin_memory().to(dev, non_blocking=True)


_NP: dict[str, type[np.generic]] = {"float32": np.float32, "float64": np.float64, "int32": np.int32, "int64": np.int64, "uint8": np.uint8,
       "bool": np.bool_, "int16": np.int16, "float16": np.float16}


def to_device_many(items: Sequence[tuple[npt.ArrayLike, torch.dtype]], dev: str | torch.device) -> list[torch.Tensor]:
    """[(array, torch dtype)] -> tensors on `dev` from ONE pinned upload: each array cast and placed
    at an 8-byte aligned offset of a byte buffer, uploaded non-blocking, and viewed back typed
    (the augment stage made ~20 small uploads per batch, ~0.9 ms of host time)."""
    import torch

    dev = torch.device(dev)
    arrs: list[NDArray] = [np.ascontiguousarray(np.asarray(a), _NP[str(t).replace("torch.", "")]) for a, t in items]
    offs: list[int] = []
    n = 0
    for a in arrs:
        offs.append(n)
        n += -(-a.nbytes // 8) * 8
    host = np.zeros(max(n, 8), np.uint8)
    for a, o in zip(arrs, offs):
        host[o:o + a.nbytes] = a.reshape(-1).view(np.uint8)
    buf = torch.from_numpy(host)
    buf = buf.to(dev) if dev.type != "cuda" else buf.pin_memory().to(dev, non_blocking=True)
    return [buf[o:o + a.nbytes].view(t).reshape(a.shape) for a, o, (_, t) in zip(arrs, offs, items)]


@dataclass(frozen=True)
class RandomScaleCrop:
    size: tuple[int, int]
    scale: tuple[float, float] = (-0.2, 0.6)
    stretch: float = 0.2
    stretch_p: float = 0.8
    p: float = 0.8
    margin: int = 8


@dataclass(frozen=True)
class HFlip:
    """Horizontal flip with probability p. `pairs`: (i, j) index pairs of point targets swapped
    when flipped (left / right landmarks keep their meaning: 300W's 68-point mirror map, COCO
    keypoints' left / right joints)."""
    p: float = 0.5
    pairs: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class VFlip:
    p: float = 0.1


@dataclass(frozen=True)
class RandomAffine:
    """torchvision RandomAffine on the (cropped) output, about its centre: angle U(-degrees,
    degrees) (counter-clockwise), translation round(U(-t, t) x size) pixels per axis, scale U(lo,
    hi), shear U(-s, s) degrees along x (a 4-tuple: x and y ranges); applied with probability p.
    Pixels from outside the pre-affine image take `fill` (0-255 per channel; timm RandAugment
    uses the ImageNet mean (124, 116, 104)).

    dist=fb.Dist.NORMAL (face / pose alignment recipes, e.g. STAR): angle N(0, degrees), translation
    N(0, t) x size per axis (not rounded), scale N(1, scale) (`scale` a number: the sigma), no
    shear."""
    degrees: float | tuple[float, float] = 0.0
    translate: tuple[float, float] | None = None
    scale: float | tuple[float, float] | None = None
    shear: float | tuple[float, float] | tuple[float, float, float, float] | None = None
    p: float = 1.0
    fill: tuple[float, ...] = (0, 0, 0)
    dist: Dist = Dist.UNIFORM

    def __post_init__(self) -> None:
        object.__setattr__(self, "dist", Dist.of(self.dist, "RandomAffine(dist=)"))


GeometricOp: TypeAlias = "RandomScaleCrop | HFlip | VFlip | RandomAffine"


def _range(v: float | Sequence[float] | None, name: str) -> tuple[float, float]:
    if v is None:
        return (0.0, 0.0)
    if isinstance(v, (int, float)):
        if v < 0:
            raise ValueError(f"{name}: a non-negative number or a range")
        return (-float(v), float(v))
    lo, hi = (float(x) for x in v)
    return (lo, hi)


def _sigma(v: float | tuple[float, ...] | None, name: str) -> float:
    """A number (dist=NORMAL's sigma; None: 0)."""
    if v is None:
        return 0.0
    if not isinstance(v, (int, float)):
        raise TypeError(f"RandomAffine(dist=NORMAL): {name} is a number (the sigma), got {v!r}")
    return float(v)


def _shear(sh: float | tuple[float, ...] | None) -> tuple[tuple[float, float], tuple[float, float]]:
    """RandomAffine.shear as (x range, y range)."""
    if sh is None:
        return (0.0, 0.0), (0.0, 0.0)
    if isinstance(sh, (int, float)):
        return _range(sh, "shear"), (0.0, 0.0)
    if len(sh) == 2:
        return (float(sh[0]), float(sh[1])), (0.0, 0.0)
    return (float(sh[0]), float(sh[1])), (float(sh[2]), float(sh[3]))


def _affine_inverse(angle: F64, tx: F64, ty: F64, scale: F64, shx: F64, shy: F64) -> F64:
    """torchvision _get_inverse_affine_matrix (centre 0) per sample: [n, 3, 3] mapping output
    coordinates relative to the centre to input coordinates relative to the centre."""
    rot = np.radians(angle)
    sx, sy = np.radians(shx), np.radians(shy)
    a = np.cos(rot - sy) / np.cos(sy)
    b = -np.cos(rot - sy) * np.tan(sx) / np.cos(sy) - np.sin(rot)
    c = np.sin(rot - sy) / np.cos(sy)
    d = -np.sin(rot - sy) * np.tan(sx) / np.cos(sy) + np.cos(rot)
    m = np.zeros((len(angle), 3, 3))
    m[:, 0, 0], m[:, 0, 1] = d / scale, -b / scale
    m[:, 1, 0], m[:, 1, 1] = -c / scale, a / scale
    m[:, 0, 2] = m[:, 0, 0] * -tx + m[:, 0, 1] * -ty
    m[:, 1, 2] = m[:, 1, 0] * -tx + m[:, 1, 1] * -ty
    m[:, 2, 2] = 1.0
    return m


_M = np.uint64(0xFFFFFFFFFFFFFFFF)
_G, _C1, _C2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)


def _mix(x: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    """splitmix64's finaliser on a uint64 array (array arithmetic wraps mod 2^64 silently)."""
    x = x + _G
    x = (x ^ (x >> _S30)) * _C1
    x = (x ^ (x >> _S27)) * _C2
    return x ^ (x >> _S31)


def _mix_int(x: int) -> int:
    """_mix on a Python int (mod 2^64)."""
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


@overload
def uniform(seed: int, positions: int | np.integer[Any], op: int, k: int) -> float: ...
@overload
def uniform(seed: int, positions: Sequence[int] | NDArray, op: int, k: int) -> F64: ...
def uniform(seed: int, positions: int | np.integer[Any] | Sequence[int] | NDArray, op: int, k: int) -> float | F64:
    """U[0, 1) per position, keyed by (seed, position, op, k) (splitmix64). (Called ~80 times per
    batch by the augment stages: constants are prebuilt and no errstate context is entered, which
    took it from 59 to a few us per call.)"""
    key = (op << 8 | k) * 0x632BE59BD9B4E019 & 0xFFFFFFFFFFFFFFFF
    sd = seed & 0xFFFFFFFFFFFFFFFF
    if isinstance(positions, (int, np.integer)) or not np.ndim(positions):
        pos0 = int(cast("int", positions))  # (an int, or a 0-d array)
        return (_mix_int(sd ^ _mix_int(pos0 ^ key)) >> 11) / float(1 << 53)
    if len(positions) <= 16:  # (a batch: Python ints beat numpy's per-ufunc cost on a few values)
        return np.array([(_mix_int(sd ^ _mix_int(int(q) ^ key)) >> 11) / float(1 << 53) for q in positions],
                        np.float64)
    p = np.asarray(positions, np.uint64).reshape(-1)
    x = _mix(np.uint64(sd) ^ _mix(p ^ np.uint64(key)))
    return (x >> _S11).astype(np.float64) / float(1 << 53)


def _native_geo(ops: Sequence[GeometricOp]) -> list[_forebay.GeoOp]:
    """The geometric ops as forebay_plan::augment's spec ([forebay._forebay.GeoOp], defined in Rust)."""
    from forebay._forebay import GeoOp

    spec: list[GeoOp] = []
    for o in ops:
        if isinstance(o, RandomScaleCrop):
            spec.append(GeoOp.ScaleCrop(size=(int(o.size[0]), int(o.size[1])), scale=(float(o.scale[0]), float(o.scale[1])),
                                        stretch=float(o.stretch), stretch_p=float(o.stretch_p), p=float(o.p),
                                        margin=float(o.margin)))
        elif isinstance(o, HFlip):
            spec.append(GeoOp.HFlip(p=float(o.p), pairs=[(int(i), int(j)) for i, j in o.pairs]))
        elif isinstance(o, VFlip):
            spec.append(GeoOp.VFlip(p=float(o.p)))
        elif isinstance(o, RandomAffine):
            tr = o.translate or (0.0, 0.0)
            if o.dist is Dist.NORMAL:
                dg, sc = (_sigma(o.degrees, "degrees"), 0.0), (_sigma(o.scale, "scale"), 0.0)
                shx, shy = (0.0, 0.0), (0.0, 0.0)
            else:
                dg = _range(o.degrees, "degrees")
                sc_ = o.scale or (1.0, 1.0)
                if isinstance(sc_, (int, float)):
                    raise TypeError(f"RandomAffine: scale is a (lo, hi) range unless dist=NORMAL, got {sc_!r}")
                sc = sc_
                shx, shy = _shear(o.shear)
            f2: Callable[[Sequence[float]], tuple[float, float]] = lambda v: (float(v[0]), float(v[1]))  # noqa: E731
            spec.append(GeoOp.Affine(normal=o.dist is Dist.NORMAL, degrees=f2(dg), translate=f2(tr), scale=f2(sc),
                                     shear_x=f2(shx), shear_y=f2(shy), fill=[float(v) for v in o.fill], p=float(o.p)))
        else:
            raise TypeError(f"unknown geometric op {o!r}")
    return spec


def _from_native(d: Mapping[str, _DrawValue]) -> Params:
    """forebay_plan::augment's (bytes, dtype, shape) arrays as numpy arrays (other values as is)."""
    return {k: (np.frombuffer(v[0], v[1]).reshape(v[2]).copy() if isinstance(v, tuple) and isinstance(v[0], bytes) else v) for k, v in d.items()}


def params(ops: Sequence[GeometricOp], seed: int, positions: Sequence[int] | NDArray, H: int, W: int) -> Params:
    """The geometric draws, made in Rust (forebay_plan::augment): one call per batch with the GIL
    released; params_reference is the same draws in Python."""
    from forebay import _forebay

    pos = np.asarray(positions, np.int64).reshape(-1)
    d = _from_native(_forebay.augment_draws(_native_geo(ops), None, int(seed) & 0xFFFFFFFFFFFFFFFF,
                                           pos.tolist(), int(H), int(W)))
    d["ch"], d["cw"] = int(d["ch"]), int(d["cw"])
    return d


def params_reference(ops: Sequence[GeometricOp], seed: int, positions: Sequence[int] | NDArray, H: int,
                     W: int) -> Params:
    """Per-sample sx, sy (resize factors), fx, fy (+-1 flips), scaled size sh, sw, crop origin
    y0, x0 and output size (ch, cw); and the maps in continuous pixel coordinates (pixel i spans
    [i, i + 1)): crop [n, 3, 3] (source <- pre-affine output), affine_inv [n, 3, 3] (pre-affine
    output <- output; identity without RandomAffine), inv = crop @ affine_inv (source <- output),
    fwd (output <- source), fill (r, g, b) and `affine` (any RandomAffine)."""
    n = len(positions)
    u: Callable[[_D, int], F64] = lambda op, k: uniform(seed, positions, int(op), k)  # noqa: E731 (op: a DrawOp)
    sx = np.ones(n)
    sy = np.ones(n)
    fx = np.ones(n)
    fy = np.ones(n)
    ch, cw = H, W
    aff: RandomAffine | None = None
    for o in ops:
        if isinstance(o, RandomScaleCrop):
            ch, cw = o.size
            min_s = max((ch + o.margin) / H, (cw + o.margin) / W)
            s = 2 ** (o.scale[0] + (o.scale[1] - o.scale[0]) * u(_D.ScaleCrop, 0))
            st = u(_D.ScaleCrop, 1) < o.stretch_p
            ax = np.where(st, s * 2 ** (-o.stretch + 2 * o.stretch * u(_D.ScaleCrop, 2)), s)
            ay = np.where(st, s * 2 ** (-o.stretch + 2 * o.stretch * u(_D.ScaleCrop, 3)), s)
            ax, ay = np.maximum(ax, min_s), np.maximum(ay, min_s)
            on = u(_D.ScaleCrop, 4) < o.p
            sx, sy = np.where(on, ax, 1.0), np.where(on, ay, 1.0)
        elif isinstance(o, HFlip):
            fx = np.where(u(_D.HFlip, 0) < o.p, -1.0, 1.0)
        elif isinstance(o, VFlip):
            fy = np.where(u(_D.VFlip, 0) < o.p, -1.0, 1.0)
        elif isinstance(o, RandomAffine):
            aff = o
        else:
            raise TypeError(f"unknown geometric op {o!r}")
    sh, sw = np.round(H * sy), np.round(W * sx)
    if (sh < ch).any() or (sw < cw).any():
        raise ValueError(f"crop {(ch, cw)} larger than the (scaled) input {(H, W)}")
    y0 = np.floor(u(_D.Crop, 0) * (sh - ch)).astype(np.int64)  # RAFT: randint(0, scaled - crop)
    x0 = np.floor(u(_D.Crop, 1) * (sw - cw)).astype(np.int64)
    # Crop map: source x = (W / sw) * (x0 + o) (flipped: sw - x0 - o), per axis.
    crop = np.zeros((n, 3, 3))
    kx, ky = W / sw, H / sh
    crop[:, 0, 0] = fx * kx
    crop[:, 0, 2] = kx * np.where(fx < 0, sw - x0, x0)
    crop[:, 1, 1] = fy * ky
    crop[:, 1, 2] = ky * np.where(fy < 0, sh - y0, y0)
    crop[:, 2, 2] = 1.0
    ainv = np.tile(np.eye(3), (n, 1, 1))
    fill: tuple[float, ...] = (0.0, 0.0, 0.0)
    if aff is not None:
        on = u(_D.Affine, 0) < aff.p
        tr = aff.translate or (0.0, 0.0)
        if aff.dist is Dist.NORMAL:
            def z(k: int) -> F64:  # Box-Muller of two keyed uniforms
                return np.sqrt(-2 * np.log(np.maximum(u(_D.Affine, k), 1e-300))) * np.cos(2 * np.pi * u(_D.Affine, k + 1))

            angle = _sigma(aff.degrees, "degrees") * z(10)
            tx, ty = tr[0] * cw * z(12), tr[1] * ch * z(14)
            scale = 1.0 + _sigma(aff.scale, "scale") * z(16)
            sh_ = None
        else:
            dg, sc, sh_ = _range(aff.degrees, "degrees"), aff.scale or (1.0, 1.0), aff.shear
            if isinstance(sc, (int, float)):
                raise TypeError(f"RandomAffine: scale is a (lo, hi) range unless dist=NORMAL, got {sc!r}")
            angle = dg[0] + (dg[1] - dg[0]) * u(_D.Affine, 1)
            tx = np.round((2 * u(_D.Affine, 2) - 1) * tr[0] * cw)
            ty = np.round((2 * u(_D.Affine, 3) - 1) * tr[1] * ch)
            scale = sc[0] + (sc[1] - sc[0]) * u(_D.Affine, 4)
        shx_r, shy_r = _shear(sh_)
        shx = shx_r[0] + (shx_r[1] - shx_r[0]) * u(_D.Affine, 5)
        shy = shy_r[0] + (shy_r[1] - shy_r[0]) * u(_D.Affine, 6)
        m = _affine_inverse(np.where(on, angle, 0.0), np.where(on, tx, 0.0), np.where(on, ty, 0.0),
                            np.where(on, scale, 1.0), np.where(on, shx, 0.0), np.where(on, shy, 0.0))
        # About the output centre: q = C m C^-1 o.
        c = np.array([[1.0, 0, cw / 2], [0, 1.0, ch / 2], [0, 0, 1.0]])
        ci = np.array([[1.0, 0, -cw / 2], [0, 1.0, -ch / 2], [0, 0, 1.0]])
        ainv = c @ m @ ci
        fill = tuple(float(v) for v in aff.fill)
    inv = crop @ ainv
    return dict(sx=sx, sy=sy, fx=fx, fy=fy, sh=sh, sw=sw, y0=y0, x0=x0, ch=ch, cw=cw, crop=crop,
                affine_inv=ainv, inv=inv, fwd=np.linalg.inv(inv), fill=fill, affine=aff is not None)


@overload
def _grid(pr: Params, dev: torch.device, H: int, W: int, with_mask: Literal[False] = False) -> torch.Tensor: ...
@overload
def _grid(pr: Params, dev: torch.device, H: int, W: int, with_mask: Literal[True]
          ) -> tuple[torch.Tensor, torch.Tensor]: ...
def _grid(pr: Params, dev: torch.device, H: int, W: int, with_mask: bool = False
          ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """grid_sample grid [B, ch, cw, 2] (align_corners False) of the maps in `pr`; with_mask also
    [B, ch, cw] bool: the output pixel comes from inside the pre-affine image."""
    import torch

    T: Callable[[npt.ArrayLike], torch.Tensor] = lambda z: to_device(np.asarray(z, np.float64), dev)  # noqa: E731
    ch, cw = pr["ch"], pr["cw"]
    oy, ox = torch.meshgrid(torch.arange(ch, device=dev, dtype=torch.float64) + 0.5,
                            torch.arange(cw, device=dev, dtype=torch.float64) + 0.5, indexing="ij")
    inv = T(pr["inv"])
    sx = inv[:, 0, 0, None, None] * ox + inv[:, 0, 1, None, None] * oy + inv[:, 0, 2, None, None]
    sy = inv[:, 1, 0, None, None] * ox + inv[:, 1, 1, None, None] * oy + inv[:, 1, 2, None, None]
    grid = torch.stack([sx / W * 2 - 1, sy / H * 2 - 1], -1).float()
    if not with_mask:
        return grid
    a = T(pr["affine_inv"])
    qx = a[:, 0, 0, None, None] * ox + a[:, 0, 1, None, None] * oy + a[:, 0, 2, None, None]
    qy = a[:, 1, 0, None, None] * ox + a[:, 1, 1, None, None] * oy + a[:, 1, 2, None, None]
    return grid, (qx >= 0) & (qx < cw) & (qy >= 0) & (qy < ch)


def _nchw(x: torch.Tensor, role: Role) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
    """(tensor as [B, C, H, W], restore function)."""
    if x.ndim == 3:  # [B, H, W]
        return x[:, None], lambda y: y[:, 0]
    if role is Role.VECTOR_FIELD:
        if x.shape[-1] in (2, 3):
            return x.permute(0, 3, 1, 2), lambda y: y.permute(0, 2, 3, 1).contiguous()
        return x, lambda y: y
    if x.shape[1] in (1, 3, 4) and x.shape[-1] not in (1, 3, 4):
        return x, lambda y: y
    if x.shape[-1] in (1, 3, 4):
        return x.permute(0, 3, 1, 2), lambda y: y.permute(0, 2, 3, 1).contiguous()
    return x, lambda y: y


def _spatial(x: torch.Tensor, role: Role) -> tuple[int, int]:
    if x.ndim == 5:  # video [B, T, C, H, W]
        return x.shape[3], x.shape[4]
    t, _ = _nchw(x, role)
    return t.shape[2], t.shape[3]


_DENSE = (Role.IMAGE, Role.MASK, Role.DEPTH, Role.VECTOR_FIELD)


def _targets_of(targets: Mapping[str, Role | str]) -> dict[str, Role]:
    """{column: fb.Role} (strings raise, naming the member)."""
    return {c: Role.of(r, f"geometric targets[{c!r}]") for c, r in targets.items()}


def _input_size(batch: Batch, targets: Mapping[str, Role], size: tuple[int, int] | None) -> tuple[int, int]:
    """The input (H, W) every dense target shares (or `size`)."""
    spatial = [c for c, r in targets.items() if r in _DENSE and c in batch]
    if not spatial and size is None:
        raise ValueError(f"geometric: no image / mask / depth / vector_field target among {sorted(targets)}")
    H, W = size if size is not None else _spatial(batch[spatial[0]], targets[spatial[0]])
    for c in spatial[1:]:
        if _spatial(batch[c], targets[c]) != (H, W):
            raise ValueError(f"geometric: {c} is {_spatial(batch[c], targets[c])}, {spatial[0]} is {(H, W)}")
    return H, W


_EXECS: dict[tuple[tuple[GeometricOp, ...], int, int], _forebay.GeometricExec] = {}


def _exec(ops: Sequence[GeometricOp], seed: int, device: int) -> _forebay.GeometricExec | None:
    """The Rust executor of `ops` (cached per ops, seed and device), or None without CUDA."""
    from forebay import _forebay

    if not hasattr(_forebay, "GeometricExec"):
        return None
    key = (tuple(ops), int(seed), int(device))
    if key not in _EXECS:
        from forebay.kernels import ensure_compiled

        ensure_compiled(device)
        _EXECS[key] = _forebay.GeometricExec(_native_geo(ops), int(seed) & 0xFFFFFFFFFFFFFFFF, device=int(device))
    return _EXECS[key]


def _role(role: Role) -> _forebay.Role:
    """An fb.Role as the Rust Role (VECTOR_FIELD -> Role.VectorField)."""
    from forebay import _forebay

    native: _forebay.Role = getattr(_forebay.Role, "".join(w.capitalize() for w in role.value.split("_")))
    return native


def apply(batch: Batch, ops: Sequence[GeometricOp], targets: Mapping[str, Role | str], seed: int,
          positions: Sequence[int] | NDArray | None = None, size: tuple[int, int] | None = None) -> Batch:
    """The transformed batch: every target column by its role, one draw per sample (the draws the
    augment stage makes for the same ops, seed and positions). size: the input (H, W) when no
    image-like target gives it (points / boxes only). On CUDA it runs in Rust
    (forebay._forebay.GeometricExec: draws, one upload, one kernel per target); apply_reference is
    the torch implementation (CPU, and the tests' oracle)."""
    from forebay.arrays import cuda_device, wrap_like

    pos = np.asarray(batch["position"] if positions is None else positions, np.int64)
    targets = _targets_of(targets)
    _input_size(batch, targets, size)
    live = [c for c, r in targets.items() if c in batch and r is not Role.NONE]
    dev = cuda_device(batch[live[0]]) if live else None
    ex = _exec(ops, seed, dev) if dev is not None else None
    if ex is None:
        return apply_reference(batch, ops, targets, seed, pos, size)
    outs = ex.run([(_role(targets[c]), batch[c]) for c in live], pos.tolist(),
                  None if size is None else (int(size[0]), int(size[1])))
    out = dict(batch)
    out.update({c: wrap_like(t, batch[c]) for c, t in zip(live, outs)})
    return out


def apply_reference(batch: Batch, ops: Sequence[GeometricOp], targets: Mapping[str, Role | str], seed: int,
                    positions: Sequence[int] | NDArray | None = None, size: tuple[int, int] | None = None) -> Batch:
    """apply in torch: grid_sample for dense targets, the forward matrices for points, boxes and
    intrinsics (CPU, and the native path's oracle)."""
    import torch
    import torch.nn.functional as F

    pos = np.asarray(batch["position"] if positions is None else positions, np.int64)
    targets = _targets_of(targets)
    H, W = _input_size(batch, targets, size)
    spatial = [c for c, r in targets.items() if r in _DENSE and c in batch]
    pr = params(ops, seed, pos, H, W)
    dev = batch[spatial[0]].device if spatial else next(batch[c] for c in targets if c in batch).device
    grid, inside = _grid(pr, dev, H, W, with_mask=True) if spatial else (None, None)
    out = dict(batch)
    for c, role in targets.items():
        if c not in batch or role is Role.NONE:
            continue
        x = batch[c]
        if role in _DENSE and x.ndim == 5:
            # Video clips: one draw per clip, every frame through the same grid.
            B, T = x.shape[:2]
            g = apply_reference({"position": pos, c: x.reshape(B * T, *x.shape[2:])}, ops, {c: role}, seed,
                                np.repeat(pos, T))
            out[c] = g[c].reshape(B, T, *g[c].shape[1:])
            continue
        if role in _DENSE:
            assert grid is not None and inside is not None  # (a dense target is in `spatial`)
            t, back = _nchw(x, role)
            mode = "nearest" if role is Role.MASK else "bilinear"
            y = F.grid_sample(t.float(), grid, mode=mode, align_corners=False)
            if role is Role.VECTOR_FIELD:
                # Vectors through the forward linear map: the drawn scale and flips (RAFT scales
                # flow by the draw, not the rounded size), then the affine's rotation / shear / scale.
                sf = np.zeros((len(pos), 2, 2))
                sf[:, 0, 0], sf[:, 1, 1] = pr["sx"] * pr["fx"], pr["sy"] * pr["fy"]
                L = to_device(np.linalg.inv(pr["affine_inv"])[:, :2, :2] @ sf, dev, torch.float32)
                u0, u1 = y[:, 0].clone(), y[:, 1]
                y[:, 0] = L[:, 0, 0, None, None] * u0 + L[:, 0, 1, None, None] * u1
                y[:, 1] = L[:, 1, 0, None, None] * u0 + L[:, 1, 1, None, None] * u1
            if pr["affine"]:
                fill = torch.zeros(y.shape[1], device=dev)
                if role is Role.IMAGE and y.shape[1] == 3:
                    fill = to_device(np.asarray(pr["fill"], np.float32), dev)
                    if t.dtype != torch.uint8:
                        fill = fill / 255
                y = torch.where(inside[:, None], y, fill[None, :, None, None])
            if t.dtype == torch.uint8:
                y = y.round_().clamp_(0, 255).to(torch.uint8)
            elif t.dtype != torch.float32:
                y = y.to(t.dtype)
            out[c] = back(y)
        elif role in (Role.POINTS, Role.POINTS_INDEX, Role.BOXES):
            f = to_device(pr["fwd"], x.device, torch.float32)  # output <- source

            def m(px: torch.Tensor, py: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                ex = (None,) * (px.ndim - 1)
                k: Callable[[int, int], torch.Tensor] = lambda i, j: f[(slice(None), i, j) + ex]  # noqa: E731
                return k(0, 0) * px + k(0, 1) * py + k(0, 2), k(1, 0) * px + k(1, 1) * py + k(1, 2)

            p = x.float().clone()
            if role in (Role.POINTS, Role.POINTS_INDEX):
                h = 0.5 if role is Role.POINTS_INDEX else 0.0  # (pixel-index coordinates: centres at integers)
                p[..., 0], p[..., 1] = m(p[..., 0] + h, p[..., 1] + h)
                p[..., 0] -= h
                p[..., 1] -= h
                pairs = [q for o in ops if isinstance(o, HFlip) for q in o.pairs]
                if pairs and bool((pr["fx"] < 0).any()):  # (host draws: no device sync)
                    flipped = to_device(pr["fx"] < 0, x.device)
                    pn = np.arange(p.shape[-2])
                    for i, j in pairs:
                        pn[i], pn[j] = j, i
                    perm = to_device(pn, x.device)
                    fl = flipped.view((-1,) + (1,) * (p.ndim - 1))
                    p = torch.where(fl, p[..., perm, :], p)
            else:  # the box's four corners, then their enclosing box
                xs = [m(p[..., 0], p[..., 1]), m(p[..., 2], p[..., 1]), m(p[..., 0], p[..., 3]),
                      m(p[..., 2], p[..., 3])]
                X = torch.stack([q[0] for q in xs], -1)
                Y = torch.stack([q[1] for q in xs], -1)
                p[..., 0], p[..., 2] = X.min(-1).values, X.max(-1).values
                p[..., 1], p[..., 3] = Y.min(-1).values, Y.max(-1).values
            out[c] = p
        elif role is Role.INTRINSICS:
            # Camera matrices [B, 3, 3] (OpenCV: pixel centres at integer coordinates) follow the
            # image: K' = T(-1/2) F T(1/2) K, F the forward map in forebay's continuous coordinates.
            f = to_device(pr["fwd"], x.device, torch.float64)
            t = torch.eye(3, dtype=torch.float64, device=x.device)
            tp, tm = t.clone(), t.clone()
            tp[0, 2] = tp[1, 2] = 0.5
            tm[0, 2] = tm[1, 2] = -0.5
            out[c] = (tm @ f @ tp @ x.to(torch.float64)).to(x.dtype)
        else:
            raise ValueError(f"geometric: role {role!r} of {c}")
    return out


def crop_points(points: npt.ArrayLike, crop: npt.ArrayLike, size: int | Sequence[int], coords: Coords = Coords.INDEX,
                flip: npt.ArrayLike | None = None) -> F64:
    """Points of a source image placed into a lane's output: `crop` (..., 4) the source rectangle
    (x, y, w, h) the output covers, as lanes report it (batch["crop"], continuous coordinates; a
    3-wide (x, y, side) square also works), `size` the output side or (h, w), `flip` (...) bool:
    the item was mirrored (batch["flip"]). coords fb.Coords.INDEX: pixel-index points (an integer is a pixel
    centre: 300W, WFLW, STAR, COCO keypoints), in and out; CONTINUOUS: pixel centres at +0.5
    (boxes, polygons)."""
    import numpy as np

    coords = Coords.of(coords, "crop_points(coords=)")
    c = np.asarray(crop, np.float64)
    h = 0.5 if coords is Coords.INDEX else 0.0
    oh, ow = (size, size) if isinstance(size, (int, np.integer)) else size
    cw = c[..., 2]
    ch = c[..., 3] if c.shape[-1] > 3 else c[..., 2]
    p = np.asarray(points, np.float64) + h
    x = (p[..., 0] - c[..., None, 0]) * (ow / cw)[..., None]
    y = (p[..., 1] - c[..., None, 1]) * (oh / ch)[..., None]
    if flip is not None:
        f = np.asarray(flip, bool)[..., None]
        x = np.where(f, ow - x, x)
    return np.stack([x, y], -1) - h


def crop_boxes(boxes: npt.ArrayLike, crop: npt.ArrayLike, size: int | Sequence[int],
               flip: npt.ArrayLike | None = None) -> F64:
    """xyxy boxes (..., n, 4) of a source image into a lane's output (see crop_points; continuous
    coordinates): a flipped box's x0 / x1 swap."""
    import numpy as np

    b = np.asarray(boxes, np.float64)
    p = crop_points(b.reshape(*b.shape[:-1], 2, 2).reshape(*b.shape[:-2], -1, 2), crop, size, Coords.CONTINUOUS, flip)
    p = p.reshape(*b.shape[:-1], 2, 2)
    lo, hi = np.minimum(p[..., 0, :], p[..., 1, :]), np.maximum(p[..., 0, :], p[..., 1, :])
    return np.concatenate([lo, hi], -1)


def crop_intrinsics(K: npt.ArrayLike | torch.Tensor, crop: npt.ArrayLike | torch.Tensor, size: Sequence[int]
                    ) -> torch.Tensor:
    """Camera matrices after a lane's crop + resize: K [B, 3, 3] (OpenCV convention), crop [B, 4]
    (x, y, w, h: the source box, batch["crop"]), size (h, w) of the output. Flips are not in a
    lane's crop box (use .geometric / .augment flips, which map intrinsics themselves)."""
    import torch

    K = torch.as_tensor(K, dtype=torch.float64)
    cr = torch.as_tensor(crop, dtype=torch.float64, device=K.device)
    sx, sy = size[1] / cr[:, 2], size[0] / cr[:, 3]
    A = torch.zeros(len(cr), 3, 3, dtype=torch.float64, device=K.device)
    A[:, 0, 0], A[:, 1, 1], A[:, 2, 2] = sx, sy, 1.0
    # x_cv' = (x_cv + 1/2 - x0) sx - 1/2
    A[:, 0, 2] = (0.5 - cr[:, 0]) * sx - 0.5
    A[:, 1, 2] = (0.5 - cr[:, 1]) * sy - 0.5
    return A @ K


class Geometric:
    """A pipeline map stage (Pipeline.geometric): targets {column: role} (default: the dataset's
    kinds; a plain `image` column is an image)."""

    def __init__(self, ops: Sequence[GeometricOp], targets: Mapping[str, Role | str] | None, seed: int,
                 source: Dataset | Pack | None) -> None:
        self.ops, self.targets, self.seed, self.source = tuple(ops), targets, seed, source

    def _targets(self, batch: Batch) -> dict[str, Role]:
        if self.targets is not None:
            resolved = _targets_of(self.targets)
            self.targets = resolved
            return resolved
        from forebay.kinds import kinds

        if self.source is None:
            raise ValueError("geometric: no targets given and no dataset to read the column kinds from")
        ks = kinds(self.source)
        t = {c: ks[c].role for c in batch if c in ks and ks[c].role is not Role.NONE}
        if "image" in batch and "image" not in t:
            t["image"] = Role.IMAGE
        self.targets = t
        return t

    def __call__(self, batch: Batch) -> Batch:
        return apply(batch, self.ops, self._targets(batch), self.seed)

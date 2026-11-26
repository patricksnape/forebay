"""Photometric augmentation on the GPU, fused with the geometric resample in Triton kernels.

    pipe = (fb.Pipeline(plan).image(size=(256, 256))
            .augment(fb.RandomScaleCrop((224, 224), scale=(0.0, 0.5)), fb.HFlip(0.5),
                     fb.ColorJitter(0.4, 0.4, 0.4, 0.1, p=0.8), fb.RandomGrayscale(0.2),
                     fb.GaussianBlur(23, (0.1, 2.0), p=0.5),
                     fb.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                     fb.RandomErasing(0.25)))

One pass over uint8 [B, 3, H, W] (images) or [B, T, 3, H, W] (video: one draw per clip) writes the
float output: the geometric resample (forebay.geometric's RandomScaleCrop / HFlip / VFlip, bilinear
as grid_sample, no uint8 rounding in between), ColorJitter (brightness, contrast, saturation, hue in
a per-sample random order, as torchvision), RandomGrayscale, RandomGamma, Normalize and
RandomErasing, all per pixel in registers. Contrast blends with each image's mean grey after the
ops before it, so a first launch computes per-block partial sums (no atomics: the result is
bitwise reproducible). GaussianBlur is a neighbourhood op: with it the pass stops before Normalize,
two separable Triton passes blur (reflect padding, torchvision's kernel), and a last pass
normalises / erases.

Semantics are torchvision.transforms.v2.functional's on float images (adjust_brightness,
adjust_contrast, adjust_saturation, adjust_hue, rgb_to_grayscale, adjust_gamma, gaussian_blur,
normalize, erase; RandomErasing's 10-attempt box draw), with forebay's draws: every random number
is a pure function of (plan seed, the sample's stream position, op), like forebay.geometric, so
batches are the same for any rank layout, thread count or resume. `reference()` runs the same
draws through torchvision op by op (the correctness oracle: allclose to the fused path).

Ops apply in this order (pass them in it): geometric ops, ColorJitter, RandomGrayscale,
RandomGamma, GaussianBlur, Normalize, RandomErasing. Other spatial targets of the batch (masks,
depth, flow, points, boxes by forebay.kinds) get the geometric ops through forebay.geometric with
the same draws; photometric ops touch only the augmented columns.
"""
from __future__ import annotations


import math
from dataclasses import dataclass

import numpy as np

from forebay.geometric import HFlip, RandomAffine, RandomScaleCrop, VFlip, uniform
from forebay.geometric import _params_py as _geometric_params_py
from forebay.geometric import params as geometric_params

_GEOMETRIC = (RandomScaleCrop, HFlip, VFlip, RandomAffine)


@dataclass(frozen=True)
class ColorJitter:
    """torchvision ColorJitter: factors U[max(0, 1 - x), 1 + x] (hue U[-h, h]); 0 skips an op;
    applied with probability p (RandomApply); random_order: the four ops in a per-sample random
    order (torchvision), else brightness, contrast, saturation, hue."""
    brightness: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    hue: float = 0.0
    p: float = 1.0
    random_order: bool = True
    #: Probability that the columns get independent draws (RAFT: 0.2, "asymmetric colour
    #: augmentation"); otherwise every column of a sample gets the same jitter.
    asymmetric: float = 0.0


@dataclass(frozen=True)
class RandomGrayscale:
    p: float = 0.1


@dataclass(frozen=True)
class RandomGamma:
    """x ** gamma, gamma ~ U[lo, hi], with probability p."""
    gamma: tuple = (0.8, 1.25)
    p: float = 1.0


@dataclass(frozen=True)
class GaussianBlur:
    """torchvision GaussianBlur (odd kernel_size, sigma ~ U[lo, hi]) with probability p."""
    kernel_size: int = 23
    sigma: tuple = (0.1, 2.0)
    p: float = 0.5


@dataclass(frozen=True)
class Normalize:
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class RandomErasing:
    """torchvision / timm RandomErasing (on the normalised image when after Normalize): with
    probability p a box of area U[scale] x the image and aspect exp(U[log ratio]) (10 attempts)
    is filled: mode "const" with `value` (a number or one per channel), "rand" with one N(0, 1)
    colour per box (timm 'rand'), "pixel" with N(0, 1) noise per pixel and channel (timm
    'pixel', create_transform's default: RandomErasing(0.25, (0.02, 1/3), (0.3, 1/0.3),
    mode="pixel")). Noise is keyed by (seed, position): deterministic."""
    p: float = 0.5
    scale: tuple = (0.02, 0.33)
    ratio: tuple = (0.3, 3.3)
    value: object = 0.0
    mode: str = "const"


@dataclass(frozen=True)
class Occlude:
    """RAFT's eraser: with probability p, `count` (uniform in [lo, hi]) boxes of side sizes uniform
    in [size[0], size[1]) at uniform top-left corners (clipped at the edges), filled with the
    image's mean colour, only in `columns` (default: all augmented columns; RAFT: the second
    frame)."""
    p: float = 0.5
    count: tuple = (1, 2)
    size: tuple = (50, 100)
    columns: tuple | None = None


from forebay.randaugment import RandAugment  # noqa: E402

_ORDER = (_GEOMETRIC, (RandAugment,), (ColorJitter,), (RandomGrayscale,), (RandomGamma,), (GaussianBlur,), (Normalize,),
          (RandomErasing,), (Occlude,))
# Draw op ids (forebay.geometric uses 1-4).
_OP_CJ, _OP_GRAY, _OP_GAMMA, _OP_BLUR, _OP_ERASE, _OP_OCCLUDE = 16, 17, 18, 19, 20, 21
#: Draw-op offset of column k's own ColorJitter draws (asymmetric).
_COLUMN_SALT = 1000
#: ColorJitter op codes in the order table (4: not applied).
_B, _C, _S, _H, _NONE = 0, 1, 2, 3, 4


def _check(ops):
    rank = []
    for o in ops:
        r = next((i for i, ts in enumerate(_ORDER) if isinstance(o, ts)), None)
        if r is None:
            raise TypeError(f"augment: unknown op {o!r}")
        rank.append(r)
    if rank != sorted(rank):
        raise ValueError("augment: ops apply in the order geometric, RandAugment, ColorJitter, RandomGrayscale, RandomGamma, "
                         "GaussianBlur, Normalize, RandomErasing, Occlude; pass them in that order")
    for ts in _ORDER[1:]:
        if sum(isinstance(o, ts) for o in ops) > 1:
            raise ValueError(f"augment: at most one {ts[0].__name__}")
    if any(isinstance(o, RandAugment) for o in ops) and any(isinstance(o, _GEOMETRIC) for o in ops):
        raise ValueError("augment: RandAugment works on the lane's uint8 output; do the crop / flip in the "
                         "image lane (timm: RandomResizedCrop + flip, then RandAugment), not augment's geometric ops")
    for o in ops:
        if isinstance(o, GaussianBlur) and o.kernel_size % 2 == 0:
            raise ValueError("GaussianBlur: kernel_size must be odd")
        if isinstance(o, ColorJitter) and not 0 <= o.hue <= 0.5:
            raise ValueError("ColorJitter: hue in [0, 0.5]")


def _one(ops, t):
    return next((o for o in ops if isinstance(o, t)), None)


def _native_aug(ops):
    """The photometric ops as forebay_plan::augment's spec (forebay._forebay.AugSpec, defined in Rust)."""
    from forebay import _forebay as F

    f2 = lambda v: (float(v[0]), float(v[1]))  # noqa: E731
    cj, gr, gm = _one(ops, ColorJitter), _one(ops, RandomGrayscale), _one(ops, RandomGamma)
    bl, er, oc, nm = _one(ops, GaussianBlur), _one(ops, RandomErasing), _one(ops, Occlude), _one(ops, Normalize)
    if er is not None and er.mode not in ("const", "rand", "pixel"):
        raise ValueError("RandomErasing.mode: 'const', 'rand' or 'pixel'")
    return F.AugSpec(
        jitter=None if cj is None else F.Jitter(brightness=float(cj.brightness), contrast=float(cj.contrast),
                                                saturation=float(cj.saturation), hue=float(cj.hue), p=float(cj.p),
                                                random_order=bool(cj.random_order), asymmetric=float(cj.asymmetric)),
        gray_p=None if gr is None else float(gr.p),
        gamma=None if gm is None else F.Gamma(gamma=f2(gm.gamma), p=float(gm.p)),
        blur=None if bl is None else F.Blur(sigma=f2(bl.sigma), p=float(bl.p), kernel_size=int(bl.kernel_size)),
        erase=None if er is None else F.Erase(p=float(er.p), scale=f2(er.scale), ratio=f2(er.ratio),
                                              mode=getattr(F.EraseMode, er.mode.capitalize()), value=_value3(er)),
        occlude=None if oc is None else F.Occlude(p=float(oc.p), count=(int(oc.count[0]), int(oc.count[1])),
                                                  size=(int(oc.size[0]), int(oc.size[1]))),
        normalize=None if nm is None else F.Normalize(mean=[float(v) for v in nm.mean], std=[float(v) for v in nm.std]))


def params(ops, seed: int, positions, H: int, W: int, column: int = 0, geo: dict | None = None) -> dict:
    """Every draw, per sample (see _params_py, the reference), made in Rust (forebay_plan::augment):
    one call per batch with the GIL released (~80 numpy calls per batch before: 1-2 ms of
    GIL-holding host time). geo: the geometric draws when already made (shared by the columns)."""
    from forebay import _forebay
    from forebay.geometric import _from_native, _native_geo

    _check(ops)
    pos = np.asarray(positions, np.int64).reshape(-1)
    gops = [o for o in ops if isinstance(o, _GEOMETRIC)]
    d = _from_native(_forebay.augment_draws([] if (geo is not None or not gops) else _native_geo(gops),
                                           _native_aug(ops), int(seed) & 0xFFFFFFFFFFFFFFFF, pos.tolist(),
                                           int(H) if geo is None else int(geo["ch"]),
                                           int(W) if geo is None else int(geo["cw"]), int(column)))
    keys = ("sx", "sy", "fx", "fy", "sh", "sw", "y0", "x0", "ch", "cw", "crop", "affine_inv", "inv", "fwd", "fill",
            "affine")
    if geo is not None:
        g = geo
    elif gops:
        g = {k: d.pop(k) for k in keys}
        g["ch"], g["cw"] = int(g["ch"]), int(g["cw"])
    else:
        g = None
    ch, cw = (g["ch"], g["cw"]) if g is not None else (H, W)
    return dict(geometric=g, ch=int(ch), cw=int(cw), **d)


def _params_py(ops, seed: int, positions, H: int, W: int, column: int = 0, geo: dict | None = None) -> dict:
    """Every draw, per sample (numpy): geometric (forebay.geometric.params, or None), ColorJitter
    factors [n, 4] and order codes [n, 4], grayscale [n], gamma [n], blur on / sigma [n], erase box
    [n, 4] (i, j, h, w; h = 0: none), occlusion boxes, output size (ch, cw). `column`: which
    augmented column (ColorJitter(asymmetric=) gives columns > 0 their own jitter draws). geo: the
    geometric draws (forebay.geometric.params of the geometric ops) when already made: they are
    the same for every column of a batch."""
    _check(ops)
    pos = np.asarray(positions, np.int64)
    n = len(pos)
    u = lambda op, k: uniform(seed, pos, op, k)  # noqa: E731
    geo_pr = geo
    geo = [o for o in ops if isinstance(o, _GEOMETRIC)]
    g = geo_pr if geo_pr is not None else (_geometric_params_py(geo, seed, pos, H, W) if geo else None)
    ch, cw = (g["ch"], g["cw"]) if g is not None else (H, W)
    out = dict(geometric=g, ch=int(ch), cw=int(cw))
    cj = _one(ops, ColorJitter)
    fac = np.ones((n, 4))
    order = np.full((n, 4), _NONE, np.int32)
    if cj is not None:
        # Asymmetric samples: column k draws from its own op ids (the decision is shared).
        own = (u(_OP_CJ, 15) < cj.asymmetric) if column > 0 and cj.asymmetric > 0 else np.zeros(n, bool)

        def ucj(k):
            return np.where(own, uniform(seed, pos, _OP_CJ + _COLUMN_SALT * column, k), u(_OP_CJ, k))

        on = ucj(0) < cj.p
        for k, x in enumerate((cj.brightness, cj.contrast, cj.saturation)):
            lo, hi = max(0.0, 1 - x), 1 + x
            fac[:, k] = lo + (hi - lo) * ucj(1 + k)
        fac[:, 3] = -cj.hue + 2 * cj.hue * ucj(4)
        if cj.random_order:
            perm = np.argsort(np.stack([ucj(5 + k) for k in range(4)], 1), axis=1, kind="stable")
        else:
            perm = np.tile(np.arange(4), (n, 1))
        active = np.array([cj.brightness > 0, cj.contrast > 0, cj.saturation > 0, cj.hue > 0])
        order = np.where(active[perm] & on[:, None], perm, _NONE).astype(np.int32)
    out.update(cj_factors=fac, cj_order=order)
    gr = _one(ops, RandomGrayscale)
    out["gray"] = (u(_OP_GRAY, 0) < gr.p) if gr is not None else np.zeros(n, bool)
    gm = _one(ops, RandomGamma)
    out["gamma"] = (np.where(u(_OP_GAMMA, 0) < gm.p, gm.gamma[0] + (gm.gamma[1] - gm.gamma[0]) * u(_OP_GAMMA, 1), 1.0)
                    if gm is not None else np.ones(n))
    bl = _one(ops, GaussianBlur)
    out["blur_on"] = (u(_OP_BLUR, 0) < bl.p) if bl is not None else np.zeros(n, bool)
    out["sigma"] = (bl.sigma[0] + (bl.sigma[1] - bl.sigma[0]) * u(_OP_BLUR, 1)) if bl is not None else np.ones(n)
    er = _one(ops, RandomErasing)
    box = np.zeros((n, 4), np.int64)
    if er is not None:
        area = ch * cw
        lr = (math.log(er.ratio[0]), math.log(er.ratio[1]))
        done = ~(u(_OP_ERASE, 0) < er.p)  # not applied: nothing to find
        for t in range(10):
            ea = area * (er.scale[0] + (er.scale[1] - er.scale[0]) * u(_OP_ERASE, 1 + 4 * t))
            ar = np.exp(lr[0] + (lr[1] - lr[0]) * u(_OP_ERASE, 2 + 4 * t))
            h = np.rint(np.sqrt(ea * ar)).astype(np.int64)
            w = np.rint(np.sqrt(ea / ar)).astype(np.int64)
            ok = ~done & (h < ch) & (w < cw)
            i = np.floor(u(_OP_ERASE, 3 + 4 * t) * (ch - h + 1)).astype(np.int64)
            j = np.floor(u(_OP_ERASE, 4 + 4 * t) * (cw - w + 1)).astype(np.int64)
            box[ok] = np.stack([i, j, h, w], 1)[ok]
            done |= ok
    out["erase"] = box
    # Fill: a colour per sample (const / rand) or per-pixel noise from a key (pixel).
    ev = np.zeros((n, 3))
    key = np.zeros(n, np.int64)
    if er is not None:
        if er.mode not in ("const", "rand", "pixel"):
            raise ValueError("RandomErasing.mode: 'const', 'rand' or 'pixel'")
        if er.mode == "const":
            ev[:] = _value3(er)
        elif er.mode == "rand":
            for c in range(3):
                u1, u2 = np.maximum(u(_OP_ERASE, 60 + 2 * c), 1e-300), u(_OP_ERASE, 61 + 2 * c)
                ev[:, c] = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
        key = np.floor(u(_OP_ERASE, 59) * 2.0**32).astype(np.int64)
    out["erase_value"], out["erase_key"] = ev, key
    oc = _one(ops, Occlude)
    boxes = np.zeros((n, max(oc.count) if oc is not None else 0, 4), np.int64)  # y0, x0, h, w (h 0: none)
    if oc is not None:
        on = u(_OP_OCCLUDE, 0) < oc.p
        cnt = oc.count[0] + np.floor(u(_OP_OCCLUDE, 1) * (oc.count[1] - oc.count[0] + 1)).astype(np.int64)
        for t in range(boxes.shape[1]):
            use = on & (t < cnt)
            x0 = np.floor(u(_OP_OCCLUDE, 2 + 4 * t) * cw).astype(np.int64)
            y0 = np.floor(u(_OP_OCCLUDE, 3 + 4 * t) * ch).astype(np.int64)
            dx = oc.size[0] + np.floor(u(_OP_OCCLUDE, 4 + 4 * t) * (oc.size[1] - oc.size[0])).astype(np.int64)
            dy = oc.size[0] + np.floor(u(_OP_OCCLUDE, 5 + 4 * t) * (oc.size[1] - oc.size[0])).astype(np.int64)
            boxes[:, t] = np.where(use[:, None], np.stack([y0, x0, dy, dx], 1), 0)
    out["occlude"] = boxes
    return out


def _occlude(y, boxes, frames: int = 1):
    """Fill each image's boxes ([n, k, 4] y0, x0, h, w) with its mean colour (per channel), in place:
    one fused kernel on CUDA (forebay.warp.fill_boxes), else _occlude_py (the reference)."""
    if y.is_cuda:
        from forebay.warp import fill_boxes

        return fill_boxes(y, boxes, frames)
    return _occlude_py(y, boxes, frames)


def _occlude_py(y, boxes, frames: int = 1):
    """Fill each image's boxes ([n, k, 4] y0, x0, h, w) with its mean colour (per channel), in place."""

    if boxes.size == 0 or not (boxes[..., 2] > 0).any():
        return y
    mean = y.float().mean(dim=(2, 3))  # [N, C], before any box is filled (RAFT)
    H, W = y.shape[2], y.shape[3]
    for i in range(y.shape[0]):
        for y0, x0, h, w in boxes[i // frames]:
            if h > 0:
                y[i, :, y0:min(y0 + h, H), x0:min(x0 + w, W)] = mean[i].to(y.dtype)[:, None, None]
    return y


def _h32_ref(x):
    """lowbias32 on int64 tensors holding uint32 values (the kernel's _h32)."""
    M = 0xFFFFFFFF
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & M
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & M
    return x ^ (x >> 16)


def _noise_ref(key: int, idx):
    """N(0, 1) per index (Box-Muller of two hashed uniforms), as the kernel's _normal."""
    import torch

    i = idx.to(torch.int64) * 2
    a = _h32_ref(key ^ _h32_ref(i))
    b = _h32_ref(key ^ _h32_ref(i + 1))
    u1 = ((a >> 8).to(torch.float32) + 0.5) * (1.0 / 16777216.0)
    u2 = (b >> 8).to(torch.float32) * (1.0 / 16777216.0)
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(6.283185307179586 * u2)


def _value3(er) -> list:
    v = er.value
    return [float(v)] * 3 if np.isscalar(v) else [float(x) for x in v]


# ---------------------------------------------------------------------------------------------
# Reference: torchvision op by op (the oracle).

def _resample_float(x, g, T, dev):
    """x uint8 [N, 3, H, W] -> float [N, 3, ch, cw] in [0, 1] (bilinear, as forebay.geometric,
    without its uint8 rounding)."""
    import torch
    import torch.nn.functional as F

    from forebay.geometric import _grid

    xf = x.float() / 255
    if g is None:
        return xf
    grid, inside = _grid(g, dev, x.shape[2], x.shape[3], with_mask=True)
    y = F.grid_sample(xf, grid.repeat_interleave(T, 0), mode="bilinear", align_corners=False)
    if g["affine"]:
        from forebay.geometric import to_device

        fill = to_device(np.asarray(g["fill"], np.float32), dev) / 255
        y = torch.where(inside.repeat_interleave(T, 0)[:, None], y, fill[None, :, None, None])
    return y


def reference(x, ops, seed: int, positions, frames: int = 1, column: int = 0, occlude: bool = True):
    """The augmented float32 batch by torchvision.transforms.v2.functional, per sample, with the
    same draws (x uint8 [N, 3, H, W], N = len(positions) x frames; `column`: as in params;
    `occlude`: apply Occlude, if any)."""
    import torch
    import torchvision.transforms.v2.functional as TF

    N, _, H, W = x.shape
    ra = _one(ops, RandAugment)
    if ra is not None:  # uint8, op by op (PIL semantics), before the float photometric ops
        from forebay.randaugment import apply as ra_apply

        x = ra_apply(x, ra, seed, positions, frames)
    pr = params(ops, seed, positions, H, W, column)
    y = _resample_float(x, pr["geometric"], frames, x.device)
    nm, er, bl = _one(ops, Normalize), _one(ops, RandomErasing), _one(ops, GaussianBlur)
    out = torch.empty_like(y)
    for k in range(N):
        s = k // frames
        img = y[k]
        f = pr["cj_factors"][s]
        for code in pr["cj_order"][s]:
            if code == _B:
                img = TF.adjust_brightness(img, float(f[0]))
            elif code == _C:
                img = TF.adjust_contrast(img, float(f[1]))
            elif code == _S:
                img = TF.adjust_saturation(img, float(f[2]))
            elif code == _H:
                img = TF.adjust_hue(img, float(f[3]))
        if pr["gray"][s]:
            img = TF.rgb_to_grayscale(img, num_output_channels=3)
        if pr["gamma"][s] != 1.0:
            img = TF.adjust_gamma(img, float(pr["gamma"][s]))
        if bl is not None and pr["blur_on"][s]:
            sg = float(pr["sigma"][s])
            img = TF.gaussian_blur(img, [bl.kernel_size, bl.kernel_size], [sg, sg])
        if nm is not None:
            img = TF.normalize(img, list(nm.mean), list(nm.std))
        if er is not None and pr["erase"][s][2] > 0:
            i, j, h, w = (int(v) for v in pr["erase"][s])
            if er.mode == "pixel":
                fr = k % frames
                yy, xx = torch.meshgrid(torch.arange(i, i + h, device=img.device), torch.arange(j, j + w, device=img.device),
                                        indexing="ij")
                pix = yy * img.shape[2] + xx
                v = torch.stack([_noise_ref(int(pr["erase_key"][s]), (fr * 3 + c) * img.shape[1] * img.shape[2] + pix)
                                 for c in range(3)]).to(img.dtype)
            else:
                v = torch.tensor(pr["erase_value"][s], device=img.device, dtype=img.dtype)[:, None, None]
            img = TF.erase(img, i, j, h, w, v)
        out[k] = img
    if occlude:
        _occlude(out, pr["occlude"], frames)
    return out


# ---------------------------------------------------------------------------------------------
# Fused Triton path.

_KERNELS = None


def _kernels():
    """The fused augment kernels (forebay.kernels.augment: one Triton source, also launched from
    Rust)."""
    global _KERNELS
    if _KERNELS is None:
        from forebay.kernels import augment as K

        _KERNELS = dict(main=K.augment_main, blur=K.augment_blur, post=K.augment_post)
    return _KERNELS


BLOCK = 1024


_EXECS: dict = {}


def _exec(ops, seed: int, dtype, device: int):
    """The Rust executor of `ops` (cached per ops, seed, output dtype and device), or None when the
    extension has no CUDA."""
    from forebay import _forebay

    if not hasattr(_forebay, "AugmentExec"):
        return None
    import torch

    dt = str(dtype or torch.float32).removeprefix("torch.")
    key = (tuple(ops), int(seed), dt, int(device))
    ex = _EXECS.get(key)
    if ex is None:
        from forebay.geometric import _native_geo
        from forebay.kernels import ensure_compiled

        ensure_compiled(device)  # (the kernels for this GPU before the executor loads them)
        from forebay.randaugment import _native_ra

        gops = [o for o in ops if isinstance(o, _GEOMETRIC)]
        ra = _one(ops, RandAugment)
        ex = _forebay.AugmentExec(_native_geo(gops), _native_aug(ops), int(seed) & 0xFFFFFFFFFFFFFFFF, device=int(device),
                                  out_dtype=dt, ra=None if ra is None else _native_ra(ra))
        _EXECS[key] = ex
    return ex


def fused(x, ops, seed: int, positions, frames: int = 1, dtype=None, pr: dict | None = None, column: int = 0,
          occlude: bool = True, geo: dict | None = None):
    """The augmented batch (x uint8 [N, 3, H, W] contiguous on a CUDA device, N = len(positions) x
    frames); float32, or `dtype` (torch.bfloat16 / float16). Runs in Rust (forebay._forebay.AugmentExec:
    draws, one upload and the Triton kernels on the current stream, one call); _fused_py is the
    reference (the same kernels launched from Python)."""
    import torch

    ex = _exec(ops, seed, dtype, x.device.index or 0) if x.is_cuda else None
    if ex is None or pr is not None:
        return _fused_py(x, ops, seed, positions, frames, dtype, pr, column, occlude, geo)
    x = x.contiguous()  # (RandAugment runs inside the executor)
    N, _, H, W = x.shape
    ch, cw = ex.out_size(H, W)
    out = torch.empty((N, 3, ch, cw), device=x.device, dtype=dtype or torch.float32)
    pos = np.asarray(positions, np.int64).reshape(-1)
    boxes, m = ex.run(x.data_ptr(), int(frames), H, W, pos.tolist(), int(column), out.data_ptr(),
                      torch.cuda.current_stream(x.device).cuda_stream)
    if occlude and m:
        from forebay.warp import fill_boxes

        fill_boxes(out, np.frombuffer(boxes, np.int64).reshape(len(pos), m, 4), frames)
    return out


def _fused_py(x, ops, seed: int, positions, frames: int = 1, dtype=None, pr: dict | None = None, column: int = 0,
              occlude: bool = True, geo: dict | None = None):
    """fused's reference: the same Triton kernels launched from Python."""
    import torch
    import triton

    k = _kernels()
    N, C, H, W = x.shape
    if C != 3 or x.dtype != torch.uint8:
        raise ValueError(f"augment: uint8 [N, 3, H, W] images, got {x.dtype} {tuple(x.shape)}")
    x = x.contiguous()
    ra = _one(ops, RandAugment)
    if ra is not None:
        from forebay.randaugment import apply_fused as ra_fused

        x = ra_fused(x, ra, seed, positions, frames)
    pr = pr or params(ops, seed, positions, H, W, column, geo=geo)
    dev = x.device
    ch, cw = pr["ch"], pr["cw"]
    n = len(positions)
    g = pr["geometric"]
    if g is not None:
        geo = np.concatenate([g["inv"][:, :2].reshape(n, 6), g["affine_inv"][:, :2].reshape(n, 6),
                              np.tile(np.asarray(g["fill"]) / 255, (n, 1))], 1)
    else:
        geo = np.zeros((n, 15))
    nm, er, bl = _one(ops, Normalize), _one(ops, RandomErasing), _one(ops, GaussianBlur)
    from forebay.geometric import to_device_many

    # One pinned upload for every per-sample parameter (they were 9 separate uploads per call).
    geo, fac, order, gray, gam, box, ev, key, norm, on, sig = to_device_many([
        (geo, torch.float32), (pr["cj_factors"], torch.float32), (pr["cj_order"], torch.int32),
        (pr["gray"], torch.int32), (pr["gamma"], torch.float32), (pr["erase"], torch.int32),
        (pr["erase_value"], torch.float32), (pr["erase_key"], torch.int64),
        (list(nm.mean if nm else (0, 0, 0)) + list(nm.std if nm else (1, 1, 1))
         + (_value3(er) if er else [0.0] * 3), torch.float32),
        (pr["blur_on"], torch.int32), (pr["sigma"], torch.float32)], dev)
    nb = triton.cdiv(ch * cw, BLOCK)
    epix = er is not None and er.mode == "pixel"
    from forebay._forebay import AugFlag as Flag

    flags = 0
    if g is not None:
        flags |= int(Flag.Geom) | (int(Flag.Affine) if g["affine"] else 0)
    if _one(ops, ColorJitter) is not None:
        flags |= int(Flag.Cj)
    if pr["gray"].any():
        flags |= int(Flag.Gray)
    if (pr["gamma"] != 1.0).any():
        flags |= int(Flag.Gamma)
    blur = bl is not None and bool(pr["blur_on"].any())
    mean = torch.zeros(N, device=dev, dtype=torch.float32)
    if flags & int(Flag.Cj) and (pr["cj_order"] == _C).any():
        part = torch.zeros((N, nb), device=dev, dtype=torch.float32)
        k["main"][(N, nb)](x, x, part, mean, geo, fac, order, gray, gam, box, norm, ev, key, H, W, ch, cw, frames, nb,
                           flags, MODE=0, BLOCK=BLOCK)
        from forebay.kernels.augment import augment_mean

        augment_mean[(N,)](part, mean, nb, 1.0 / (ch * cw), num_warps=1)  # (fixed order, shared with Rust)
    final = dtype or torch.float32
    out = torch.empty((N, 3, ch, cw), device=dev, dtype=torch.float32 if blur else final)
    f1 = flags
    if nm is not None and not blur:
        f1 |= int(Flag.Norm)
    if er is not None and not blur:
        f1 |= int(Flag.Erase)
    if epix:
        f1 |= int(Flag.Epix)
    k["main"][(N, nb)](x, out, mean, mean, geo, fac, order, gray, gam, box, norm, ev, key, H, W, ch, cw, frames, nb,
                       f1, MODE=1, BLOCK=BLOCK)
    if not blur:
        return _occlude(out, pr["occlude"], frames) if occlude else out
    tmp = torch.empty_like(out)
    grid = (N * 3, nb)
    k["blur"][grid](out, tmp, on, sig, ch, cw, frames, 0, bl.kernel_size, BLOCK=BLOCK)
    k["blur"][grid](tmp, out, on, sig, ch, cw, frames, 1, bl.kernel_size, BLOCK=BLOCK)
    res = torch.empty((N, 3, ch, cw), device=dev, dtype=final)
    pf = ((int(Flag.Norm) if nm is not None else 0) | (int(Flag.Erase) if er is not None else 0)
          | (int(Flag.Epix) if epix else 0))
    k["post"][(N, nb)](out, res, box, norm, ev, key, ch, cw, frames, pf, BLOCK=BLOCK)
    return _occlude(res, pr["occlude"], frames) if occlude else res


class Augment:
    """A pipeline map stage (Pipeline.augment): `columns` (uint8 [B, 3, H, W] images or
    [B, T, 3, H, W] video) through the fused kernels; the batch's other spatial targets through
    forebay.geometric with the same geometric draws."""

    def __init__(self, ops, columns, seed, source, targets=None, dtype=None):
        _check(ops)
        self.ops, self.columns, self.seed, self.source, self.dtype = tuple(ops), tuple(columns), seed, source, dtype
        self.targets = targets
        self._geo = tuple(o for o in self.ops if isinstance(o, _GEOMETRIC))

    def _others(self, batch):
        from forebay.geometric import Geometric

        if self.targets is None and self.source is None:
            return {}
        t = Geometric(self._geo, self.targets, self.seed, self.source)._targets(batch)
        keep = ("image", "mask", "depth", "vector_field", "points", "boxes", "intrinsics")
        return {c: r for c, r in t.items() if c not in self.columns and r in keep and c in batch}

    def __call__(self, batch):
        pos = np.asarray(batch["position"], np.int64)
        out = dict(batch)
        cols = [c for c in self.columns if c in batch]
        if not cols:
            raise ValueError(f"augment: none of {self.columns} in the batch ({sorted(batch)})")
        oc = _one(self.ops, Occlude)
        # The geometric draws are the same for every column and target of the batch: made once
        # (they were redrawn per column and again for the targets: a third of the stage's host time).
        geo = {}

        def geo_for(H, W):
            if not self._geo:
                return None
            if (H, W) not in geo:
                geo[(H, W)] = geometric_params(list(self._geo), self.seed, pos, H, W)
            return geo[(H, W)]
        for k, c in enumerate(cols):
            x = batch[c]
            occ = oc is not None and (oc.columns is None or c in oc.columns)
            if x.ndim == 5:  # video [B, T, 3, H, W]: one draw per clip
                B, T = x.shape[:2]
                y = fused(x.reshape(B * T, *x.shape[2:]), self.ops, self.seed, pos, T, self.dtype, column=k,
                          occlude=occ, geo=geo_for(*x.shape[-2:]))
                out[c] = y.reshape(B, T, *y.shape[1:])
            else:
                out[c] = fused(x, self.ops, self.seed, pos, 1, self.dtype, column=k, occlude=occ,
                               geo=geo_for(*x.shape[-2:]))
        others = self._others(batch) if self._geo else {}
        if others:
            from forebay.geometric import apply

            from forebay.geometric import _spatial

            tg = dict(others)
            size = _spatial(batch[cols[0]], "image")  # the augmented column's input size
            g = apply(dict(batch), self._geo, tg, self.seed, pos, size=size, pr=geo_for(*size) if size else None)
            out.update({k: g[k] for k in others})
        return out

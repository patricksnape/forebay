"""timm RandAugment on the GPU (rand-m9-mstd0.5-inc1 and friends), applied to uint8 [N, 3, H, W]
batches with PIL's exact arithmetic op by op (each op's result rounded to uint8, as timm's PIL
pipeline), draws keyed by (seed, the sample's stream position, op) like forebay.augment.

    pipe.augment(fb.RandAugment(m=9, mstd=0.5), fb.Normalize(MEAN, STD), fb.RandomErasing(0.25))

Ops (timm _RAND_INCREASING_TRANSFORMS): AutoContrast, Equalize, Invert, Rotate,
PosterizeIncreasing, SolarizeIncreasing, SolarizeAdd, ColorIncreasing, ContrastIncreasing,
BrightnessIncreasing, SharpnessIncreasing, ShearX, ShearY, TranslateXRel, TranslateYRel. Per image:
`n` ops chosen uniformly with replacement; each applied with probability `p`; magnitude
N(m, mstd) clipped to [0, mmax]; signed ops negated with probability 1/2. Geometric ops are PIL
affine transforms (bilinear; timm picks bilinear or bicubic at random, forebay bilinear) with
`fill` outside the image (timm: the ImageNet mean).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from forebay.geometric import uniform

NAMES = ("AutoContrast", "Equalize", "Invert", "Rotate", "PosterizeIncreasing", "SolarizeIncreasing",
         "SolarizeAdd", "ColorIncreasing", "ContrastIncreasing", "BrightnessIncreasing", "SharpnessIncreasing",
         "ShearX", "ShearY", "TranslateXRel", "TranslateYRel")
GEOMETRIC = {"Rotate", "ShearX", "ShearY", "TranslateXRel", "TranslateYRel"}
_OP = 32  # draw op ids 32.. (augment uses 16-21, geometric 1-5)


@dataclass(frozen=True)
class RandAugment:
    m: float = 9.0
    n: int = 2
    mstd: float = 0.5
    p: float = 0.5
    mmax: float = 10.0
    ops: tuple = NAMES
    fill: tuple = (124, 116, 104)
    translate_pct: float = 0.45


def decisions(ra: RandAugment, seed: int, positions):
    """Per sample and layer: the chosen op index (chosen even when not applied), applied (bool),
    the magnitude after the N(m, mstd) draw and clipping, and the sign (-1 / +1) for signed ops."""
    pos = np.asarray(positions, np.int64)
    u = lambda k: uniform(seed, pos, _OP, k)  # noqa: E731
    L, n = ra.n, len(pos)
    chosen = np.zeros((n, L), np.int64)
    applied = np.zeros((n, L), bool)
    mags = np.zeros((n, L))
    sign = np.ones((n, L))
    for j in range(L):
        k = 8 * j
        chosen[:, j] = np.minimum((u(k) * len(ra.ops)).astype(np.int64), len(ra.ops) - 1)
        applied[:, j] = u(k + 1) <= ra.p
        mag = np.full(n, float(ra.m))
        if ra.mstd == float("inf"):
            mag = u(k + 2) * ra.m
        elif ra.mstd > 0:  # Box-Muller
            z = np.sqrt(-2 * np.log(np.maximum(u(k + 2), 1e-300))) * np.cos(2 * np.pi * u(k + 3))
            mag = ra.m + ra.mstd * z
        mags[:, j] = np.clip(mag, 0.0, ra.mmax)
        sign[:, j] = np.where(u(k + 4) > 0.5, -1.0, 1.0)
    return chosen, applied, mags, sign


def draws(ra: RandAugment, seed: int, positions):
    """Per sample and layer: op index into ra.ops (-1: skipped) and its argument (timm level_fn
    of the drawn magnitude, signs included). Returns (ops [n, L] int, args [n, L] float)."""
    chosen, applied, mags, sign = decisions(ra, seed, positions)
    args = np.zeros(chosen.shape)
    for (i, j), oi in np.ndenumerate(chosen):
        name, s, lv = ra.ops[oi], sign[i, j], mags[i, j] / 10.0
        if name == "Rotate":
            a = s * lv * 30.0
        elif name == "PosterizeIncreasing":
            a = 4 - int(lv * 4)
        elif name == "SolarizeIncreasing":
            a = 256 - min(256, int(lv * 256))
        elif name == "SolarizeAdd":
            a = min(128, int(lv * 110))
        elif name.endswith("Increasing") and name[:-10] in ("Color", "Contrast", "Brightness", "Sharpness"):
            a = max(0.1, 1.0 + s * lv * 0.9)
        elif name in ("ShearX", "ShearY"):
            a = s * lv * 0.3
        elif name in ("TranslateXRel", "TranslateYRel"):
            a = s * lv * ra.translate_pct
        else:
            a = 0.0
        args[i, j] = a
    return np.where(applied, chosen, -1), args


# ---------------------------------------------------------------------------------------------
# PIL arithmetic on uint8 tensors (the reference; one image [3, H, W] at a time).

def _gray(x):
    """PIL convert('L'): (19595 R + 38470 G + 7471 B + 0x8000) >> 16."""
    import torch

    x = x.to(torch.int64)
    return ((x[0] * 19595 + x[1] * 38470 + x[2] * 7471 + 0x8000) >> 16)


def _blend(a, b, f):
    """PIL Image.blend(a, b, f): a + f (b - a) in float, truncated to int, clipped (CLIP8((int)v))."""
    import torch

    v = a.float() + f * (b.float() - a.float())
    return v.trunc().clamp(0, 255).to(torch.uint8)


def _lut(x, lut):
    """lut [3, 256] per channel."""
    import torch

    return torch.stack([lut[c][x[c].long()] for c in range(3)]).to(torch.uint8)


def pil_op(x, name: str, arg: float, fill=(124, 116, 104)):
    """One timm op on one uint8 image [3, H, W] (torch, any device), PIL semantics."""
    import torch

    dev = x.device
    if name == "Invert":
        return 255 - x
    if name == "PosterizeIncreasing":
        bits = int(arg)
        if bits >= 8:
            return x
        return x & (~((1 << (8 - bits)) - 1) & 0xFF)
    if name == "SolarizeIncreasing":
        return torch.where(x >= int(arg), 255 - x, x)
    if name == "SolarizeAdd":
        return torch.where(x < 128, (x.to(torch.int32) + int(arg)).clamp(max=255), x.to(torch.int32)).to(torch.uint8)
    if name == "BrightnessIncreasing":
        return _blend(torch.zeros_like(x), x, arg)
    if name == "ColorIncreasing":
        g = _gray(x).to(torch.uint8)
        return _blend(g.expand(3, -1, -1), x, arg)
    if name == "ContrastIncreasing":
        g = _gray(x)
        mean = int(g.double().mean().item() + 0.5)
        return _blend(torch.full_like(x, mean), x, arg)
    if name == "SharpnessIncreasing":
        k = torch.tensor([[1, 1, 1], [1, 5, 1], [1, 1, 1]], dtype=torch.float32, device=dev)
        xf = x.float()[:, None]
        sm = torch.nn.functional.conv2d(xf, k[None, None]) / 13.0  # [3, 1, H-2, W-2]
        deg = x.clone()
        deg[:, 1:-1, 1:-1] = (sm[:, 0] + 0.5).floor().clamp(0, 255).to(torch.uint8)
        return _blend(deg, x, arg)
    if name == "AutoContrast":
        lut = torch.arange(256, device=dev).repeat(3, 1)
        for c in range(3):
            h = torch.bincount(x[c].reshape(-1).long(), minlength=256)
            nz = torch.nonzero(h).reshape(-1)
            lo, hi = int(nz[0]), int(nz[-1])
            if hi <= lo:
                continue
            scale = 255.0 / (hi - lo)
            offset = -lo * scale
            v = (torch.arange(256, device=dev).double() * scale + offset).trunc().clamp(0, 255)
            lut[c] = v.long()
        return _lut(x, lut)
    if name == "Equalize":
        lut = torch.arange(256, device=dev).repeat(3, 1)
        for c in range(3):
            h = torch.bincount(x[c].reshape(-1).long(), minlength=256)
            nz = h[h > 0]
            if len(nz) <= 1:
                continue
            step = (int(h.sum()) - int(nz[-1])) // 255
            if not step:
                continue
            n = step // 2
            cum = torch.cumsum(h, 0) - h  # sum of h[:i]
            lut[c] = ((n + cum) // step).clamp(max=255)
        return _lut(x, lut)
    if name in GEOMETRIC:
        return pil_affine(x, _geo_matrix(name, arg, x.shape[2], x.shape[1]), fill)
    raise ValueError(f"RandAugment: unknown op {name!r}")


def _geo_matrix(name, arg, w, h):
    """PIL's (a, b, c, d, e, f): output (x, y) -> input (a x + b y + c, d x + e y + f)."""
    if name == "ShearX":
        return (1.0, arg, 0.0, 0.0, 1.0, 0.0)
    if name == "ShearY":
        return (1.0, 0.0, 0.0, arg, 1.0, 0.0)
    if name == "TranslateXRel":
        return (1.0, 0.0, arg * w, 0.0, 1.0, 0.0)
    if name == "TranslateYRel":
        return (1.0, 0.0, 0.0, 0.0, 1.0, arg * h)
    # Rotate (PIL Image.rotate, about the centre, counter-clockwise degrees).
    ang = -math.radians(arg)
    m = [round(math.cos(ang), 15), round(math.sin(ang), 15), 0.0, round(-math.sin(ang), 15),
         round(math.cos(ang), 15), 0.0]
    cx, cy = w / 2.0, h / 2.0
    m[2] = m[0] * -cx + m[1] * -cy + cx
    m[5] = m[3] * -cx + m[4] * -cy + cy
    return tuple(m)


def pil_affine(x, m, fill):
    """PIL Image.transform(AFFINE, m, BILINEAR, fillcolor) on uint8 [3, H, W]: the matrix at pixel
    centres, bilinear taps clamped to the edge, `fill` where the sample point leaves
    [-0.5, size - 0.5), truncated to uint8 (measured against Pillow 13: equal, or 1 level on
    <= 0.15% of pixels)."""
    import torch

    _, H, W = x.shape
    dev = x.device
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64) + 0.5,
                            torch.arange(W, device=dev, dtype=torch.float64) + 0.5, indexing="ij")
    a, b, c, d, e, f = m
    sx = a * xx + b * yy + c - 0.5
    sy = d * xx + e * yy + f - 0.5
    x0, y0 = torch.floor(sx), torch.floor(sy)
    fx, fy = sx - x0, sy - y0
    x0, y0 = x0.long(), y0.long()
    xf = x.double()
    fl = torch.as_tensor(fill, device=dev, dtype=torch.float64)[:, None, None]

    def tap(yi, xi):
        return xf[:, yi.clamp(0, H - 1), xi.clamp(0, W - 1)]

    v00, v01 = tap(y0, x0), tap(y0, x0 + 1)
    v10, v11 = tap(y0 + 1, x0), tap(y0 + 1, x0 + 1)
    out = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy
    inside = (sx >= -0.5) & (sx < W - 0.5) & (sy >= -0.5) & (sy < H - 0.5)
    out = torch.where(inside[None], out, fl)
    return out.trunc().clamp(0, 255).to(torch.uint8)


# ---------------------------------------------------------------------------------------------
# Batched (the pipeline path): per layer, the images of each op together.

def _hist(x):
    """Per image and channel 256-bin histograms [n, 3, 256] (int64)."""
    import torch

    n = x.shape[0]
    h = torch.zeros(n, 3, 256, dtype=torch.int64, device=x.device)
    return h.scatter_add_(2, x.reshape(n, 3, -1).long(), torch.ones(1, 1, 1, dtype=torch.int64,
                                                                    device=x.device).expand(n, 3, x[0, 0].numel()))


def _gray_b(x):
    import torch

    x = x.to(torch.int64)
    return (x[:, 0] * 19595 + x[:, 1] * 38470 + x[:, 2] * 7471 + 0x8000) >> 16


def _blend_b(a, b, f):
    import torch

    f = f.to(torch.float32)[:, None, None, None]
    return (a.float() + f * (b.float() - a.float())).trunc().clamp(0, 255).to(torch.uint8)


def _lut_b(x, lut):
    """lut [n, 3, 256]."""
    import torch

    n = x.shape[0]
    return torch.gather(lut, 2, x.reshape(n, 3, -1).long()).reshape(x.shape).to(torch.uint8)


def _affine_b(x, m, fill):
    """pil_affine for a batch; m [n, 6] float64."""
    import torch

    n, _, H, W = x.shape
    dev = x.device
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float64) + 0.5,
                            torch.arange(W, device=dev, dtype=torch.float64) + 0.5, indexing="ij")
    M = m[:, :, None, None]
    sx = M[:, 0] * xx + M[:, 1] * yy + M[:, 2] - 0.5
    sy = M[:, 3] * xx + M[:, 4] * yy + M[:, 5] - 0.5
    x0f, y0f = torch.floor(sx), torch.floor(sy)
    # float64 like pil_affine: a 1-level difference here is amplified by a following Solarize /
    # Equalize (127 vs 128 at the threshold).
    fx, fy = (sx - x0f)[:, None], (sy - y0f)[:, None]
    x0, y0 = x0f.long(), y0f.long()
    flat = x.reshape(n, 3, H * W).double()

    def tap(yi, xi):
        k = (yi.clamp(0, H - 1) * W + xi.clamp(0, W - 1)).reshape(n, 1, -1).expand(n, 3, -1)
        return torch.gather(flat, 2, k).reshape(n, 3, H, W)

    out = ((tap(y0, x0) * (1 - fx) + tap(y0, x0 + 1) * fx) * (1 - fy)
           + (tap(y0 + 1, x0) * (1 - fx) + tap(y0 + 1, x0 + 1) * fx) * fy)
    inside = ((sx >= -0.5) & (sx < W - 0.5) & (sy >= -0.5) & (sy < H - 0.5))[:, None]
    fl = torch.as_tensor(fill, device=dev, dtype=torch.float64)[None, :, None, None]
    return torch.where(inside, out, fl).trunc().clamp(0, 255).to(torch.uint8)


def _op_b(x, name, a, fill):
    """One op on images x [k, 3, H, W] with per-image args a [k] (float64 tensor)."""
    import torch

    dev = x.device
    k = x.shape[0]
    if name == "Invert":
        return 255 - x
    if name == "PosterizeIncreasing":
        bits = a.long().clamp(max=8)
        mask = (~((1 << (8 - bits)) - 1) & 0xFF).to(torch.uint8)
        return x & mask[:, None, None, None]
    if name == "SolarizeIncreasing":
        t = a.long()[:, None, None, None]
        return torch.where(x.long() >= t, 255 - x, x)
    if name == "SolarizeAdd":
        ad = a.long()[:, None, None, None]
        return torch.where(x < 128, (x.long() + ad).clamp(max=255), x.long()).to(torch.uint8)
    if name == "BrightnessIncreasing":
        return _blend_b(torch.zeros_like(x), x, a)
    if name == "ColorIncreasing":
        g = _gray_b(x).to(torch.uint8)[:, None].expand(-1, 3, -1, -1)
        return _blend_b(g, x, a)
    if name == "ContrastIncreasing":
        mean = (_gray_b(x).double().mean(dim=(1, 2)) + 0.5).floor().to(torch.uint8)
        return _blend_b(mean[:, None, None, None].expand_as(x), x, a)
    if name == "SharpnessIncreasing":
        kern = torch.tensor([[1, 1, 1], [1, 5, 1], [1, 1, 1]], dtype=torch.float32, device=dev)
        sm = torch.nn.functional.conv2d(x.float().reshape(k * 3, 1, *x.shape[2:]), kern[None, None]) / 13.0
        deg = x.clone()
        deg[:, :, 1:-1, 1:-1] = (sm.reshape(k, 3, *sm.shape[2:]) + 0.5).floor().clamp(0, 255).to(torch.uint8)
        return _blend_b(deg, x, a)
    if name == "AutoContrast":
        h = _hist(x)
        v = torch.arange(256, device=dev)
        nz = h > 0
        lo = torch.where(nz, v, 256).min(2).values
        hi = torch.where(nz, v, -1).max(2).values
        scale = 255.0 / (hi - lo).clamp(min=1).double()
        offset = -lo.double() * scale  # PIL: v * scale + offset, in this order
        lut = (v.double()[None, None] * scale[..., None] + offset[..., None]).trunc().clamp(0, 255)
        lut = torch.where((hi > lo)[..., None], lut.long(), v[None, None].expand(k, 3, 256))
        return _lut_b(x, lut)
    if name == "Equalize":
        h = _hist(x)
        v = torch.arange(256, device=dev)
        last = torch.where(h > 0, v, -1).max(2).values
        step = (h.sum(2) - torch.gather(h, 2, last.clamp(min=0)[..., None])[..., 0]) // 255
        cum = torch.cumsum(h, 2) - h
        lut = ((step[..., None] // 2 + cum) // step.clamp(min=1)[..., None]).clamp(max=255)
        ok = (step > 0) & ((h > 0).sum(2) > 1)
        lut = torch.where(ok[..., None], lut, v[None, None].expand(k, 3, 256))
        return _lut_b(x, lut)
    if name in GEOMETRIC:
        W, H = x.shape[3], x.shape[2]
        m = torch.tensor([_geo_matrix(name, float(v), W, H) for v in a.tolist()], dtype=torch.float64, device=dev)
        return _affine_b(x, m, fill)
    raise ValueError(f"RandAugment: unknown op {name!r}")


def apply(x, ra: RandAugment, seed: int, positions, frames: int = 1):
    """x uint8 [N, 3, H, W] (N = len(positions) x frames; a clip's frames share its draws) ->
    the augmented uint8 batch."""
    import torch

    ops, args = draws(ra, seed, positions)
    if frames > 1:
        ops, args = np.repeat(ops, frames, 0), np.repeat(args, frames, 0)
    y = x.contiguous().clone()
    for j in range(ops.shape[1]):
        for oi in np.unique(ops[:, j]):
            if oi < 0:
                continue
            idx = np.flatnonzero(ops[:, j] == oi)
            it = torch.as_tensor(idx, device=x.device)
            a = torch.as_tensor(args[idx, j], device=x.device, dtype=torch.float64)
            y[it] = _op_b(y[it], ra.ops[oi], a, ra.fill)
    return y


# ---------------------------------------------------------------------------------------------
# Fused (Triton): per layer one histogram pass (when needed) and one apply pass, op per image.

_LUT_OPS = ("AutoContrast", "Equalize", "Invert", "PosterizeIncreasing", "SolarizeIncreasing", "SolarizeAdd")
# Op kinds / LUT ops are defined once, in Rust (forebay_plan::augment::{RaKind, LutOp}); timm's op
# names map to them. The kernels read their values as constexprs.
from forebay._forebay import LutOp, RaKind  # noqa: E402

_BLEND = {"BrightnessIncreasing": RaKind.Brightness, "ColorIncreasing": RaKind.Color,
          "ContrastIncreasing": RaKind.Contrast, "SharpnessIncreasing": RaKind.Sharpness}
_KIND_LUT, _KIND_GEO = int(RaKind.Lut), int(RaKind.Geo)


def _consts():
    """The enums' values as Triton constexprs (kernels read module globals only as constexprs)."""
    import triton.language as tl

    g = globals()
    for name, v in (("K_NONE", RaKind.Skip),
                    ("K_BRIGHTNESS", RaKind.Brightness), ("K_COLOR", RaKind.Color), ("K_CONTRAST", RaKind.Contrast),
                    ("K_SHARPNESS", RaKind.Sharpness), ("K_LUT", RaKind.Lut), ("K_GEO", RaKind.Geo),
                    ("L_INVERT", LutOp.Invert), ("L_POSTERIZE", LutOp.Posterize), ("L_SOLARIZE", LutOp.Solarize),
                    ("L_SOLARIZE_ADD", LutOp.SolarizeAdd), ("L_AUTOCONTRAST", LutOp.AutoContrast),
                    ("L_EQUALIZE", LutOp.Equalize)):
        g[name] = tl.constexpr(int(v))
_K = None


def _kernels():
    global _K
    if _K is not None:
        return _K
    _consts()
    import triton
    import triton.language as tl

    @triton.jit
    def _hist_k(x_ptr, h_ptr, need_ptr, HW, BLOCK: tl.constexpr):
        img = tl.program_id(0).to(tl.int64)
        if tl.load(need_ptr + img) == 0:
            return
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = offs < HW
        base = x_ptr + img * 3 * HW
        r = tl.load(base + offs, mask=m, other=0).to(tl.int64)
        g = tl.load(base + HW + offs, mask=m, other=0).to(tl.int64)
        b = tl.load(base + 2 * HW + offs, mask=m, other=0).to(tl.int64)
        gray = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16
        hb = h_ptr + img * 4 * 256
        one = tl.full((BLOCK,), 1, tl.int32)
        tl.atomic_add(hb + r, one, mask=m)
        tl.atomic_add(hb + 256 + g, one, mask=m)
        tl.atomic_add(hb + 512 + b, one, mask=m)
        tl.atomic_add(hb + 768 + gray, one, mask=m)

    @triton.jit
    def _blendf(a, b, f):
        v = a + f * (b - a)
        v = tl.where(v < 0.0, tl.math.ceil(v), tl.math.floor(v))  # trunc
        return tl.minimum(tl.maximum(v, 0.0), 255.0)

    @triton.jit
    def _px(base, plane, W, xi, yi, m):
        return tl.load(base + plane + yi.to(tl.int64) * W + xi, mask=m, other=0).to(tl.float64)

    @triton.jit
    def _apply_k(x_ptr, out_ptr, kind_ptr, f_ptr, mean_ptr, lut_ptr, mat_ptr, fill_ptr, H, W,
                 BLOCK: tl.constexpr):
        img = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        HW = H * W
        m = offs < HW
        oy = offs // W
        ox = offs % W
        base = x_ptr + img * 3 * HW
        ob = out_ptr + img * 3 * HW
        kind = tl.load(kind_ptr + img)
        if kind == K_NONE:
            for c in tl.static_range(3):
                tl.store(ob + c * HW + offs, tl.load(base + c * HW + offs, mask=m, other=0), mask=m)
        elif kind == K_LUT:  # LUT
            lb = lut_ptr + img * 3 * 256
            for c in tl.static_range(3):
                vi = tl.load(base + c * HW + offs, mask=m, other=0).to(tl.int32)
                tl.store(ob + c * HW + offs, tl.load(lb + c * 256 + vi, mask=m, other=0), mask=m)
        elif kind == K_GEO:  # PIL affine, bilinear, edge-clamped taps, fill outside, truncated
            mb = mat_ptr + img * 6
            xx = ox.to(tl.float64) + 0.5
            yy = oy.to(tl.float64) + 0.5
            sx = tl.load(mb + 0) * xx + tl.load(mb + 1) * yy + tl.load(mb + 2) - 0.5
            sy = tl.load(mb + 3) * xx + tl.load(mb + 4) * yy + tl.load(mb + 5) - 0.5
            x0f = tl.math.floor(sx)
            y0f = tl.math.floor(sy)
            fx = sx - x0f
            fy = sy - y0f
            x0 = x0f.to(tl.int32)
            y0 = y0f.to(tl.int32)
            xa = tl.minimum(tl.maximum(x0, 0), W - 1)
            xb = tl.minimum(tl.maximum(x0 + 1, 0), W - 1)
            ya = tl.minimum(tl.maximum(y0, 0), H - 1)
            yb = tl.minimum(tl.maximum(y0 + 1, 0), H - 1)
            inside = (sx >= -0.5) & (sx < W - 0.5) & (sy >= -0.5) & (sy < H - 0.5)
            for c in tl.static_range(3):
                p = c * HW
                vg = ((_px(base, p, W, xa, ya, m) * (1.0 - fx) + _px(base, p, W, xb, ya, m) * fx) * (1.0 - fy)
                      + (_px(base, p, W, xa, yb, m) * (1.0 - fx) + _px(base, p, W, xb, yb, m) * fx) * fy)
                vg = tl.where(inside, vg, tl.load(fill_ptr + c).to(tl.float64))
                vg = tl.minimum(tl.maximum(tl.math.floor(vg), 0.0), 255.0)
                tl.store(ob + p + offs, vg.to(tl.uint8), mask=m)
        else:  # blends with a degenerate image (float32, PIL Image.blend)
            f = tl.load(f_ptr + img)
            r = tl.load(base + offs, mask=m, other=0).to(tl.int64)
            g = tl.load(base + HW + offs, mask=m, other=0).to(tl.int64)
            b = tl.load(base + 2 * HW + offs, mask=m, other=0).to(tl.int64)
            gray = ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16).to(tl.float32)
            mean = tl.load(mean_ptr + img).to(tl.float32)
            edge = (ox == 0) | (oy == 0) | (ox == W - 1) | (oy == H - 1)
            for c in tl.static_range(3):
                p = c * HW
                v = tl.load(base + p + offs, mask=m, other=0).to(tl.float32)
                if kind == K_BRIGHTNESS:
                    d = tl.zeros_like(v)
                elif kind == K_COLOR:
                    d = gray
                elif kind == K_CONTRAST:
                    d = tl.zeros_like(v) + mean
                else:  # SMOOTH 3x3 [1 1 1; 1 5 1; 1 1 1] / 13, edges unchanged
                    xl = tl.maximum(ox - 1, 0)
                    xr = tl.minimum(ox + 1, W - 1)
                    yu = tl.maximum(oy - 1, 0)
                    yd = tl.minimum(oy + 1, H - 1)
                    s = (tl.load(base + p + yu.to(tl.int64) * W + xl, mask=m, other=0).to(tl.float32)
                         + tl.load(base + p + yu.to(tl.int64) * W + ox, mask=m, other=0).to(tl.float32)
                         + tl.load(base + p + yu.to(tl.int64) * W + xr, mask=m, other=0).to(tl.float32)
                         + tl.load(base + p + oy.to(tl.int64) * W + xl, mask=m, other=0).to(tl.float32)
                         + 5.0 * v
                         + tl.load(base + p + oy.to(tl.int64) * W + xr, mask=m, other=0).to(tl.float32)
                         + tl.load(base + p + yd.to(tl.int64) * W + xl, mask=m, other=0).to(tl.float32)
                         + tl.load(base + p + yd.to(tl.int64) * W + ox, mask=m, other=0).to(tl.float32)
                         + tl.load(base + p + yd.to(tl.int64) * W + xr, mask=m, other=0).to(tl.float32))
                    sm = tl.math.floor(s / 13.0 + 0.5)
                    d = tl.where(edge, v, tl.minimum(tl.maximum(sm, 0.0), 255.0))
                tl.store(ob + p + offs, _blendf(d, v, f).to(tl.uint8), mask=m)

    _K = dict(hist=_hist_k, apply=_apply_k)
    return _K


def _up(a, dev, dtype=None):
    """Host array -> device without stalling on the GPU queue (pinned, non-blocking)."""
    import torch

    t = torch.from_numpy(np.ascontiguousarray(a))
    if dtype is not None:
        t = t.to(dtype)
    return t.pin_memory().to(dev, non_blocking=True) if dev.type == "cuda" else t.to(dev)


_LUT_CODE = {"Invert": LutOp.Invert, "PosterizeIncreasing": LutOp.Posterize, "SolarizeIncreasing": LutOp.Solarize,
             "SolarizeAdd": LutOp.SolarizeAdd, "AutoContrast": LutOp.AutoContrast, "Equalize": LutOp.Equalize}
_LUTK = None


def _lut_kernel():
    """One launch for every image's LUT (code per image, 0: identity), equal to _luts (the torch
    reference): one program per (image, channel) row of 256."""
    global _LUTK
    if _LUTK is not None:
        return _LUTK
    _consts()
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def lut_kernel(hist, code, arg, out):
        i = tl.program_id(0)
        c = tl.program_id(1)
        v = tl.arange(0, 256)
        k = tl.load(code + i)
        a = tl.load(arg + i).to(tl.int64)  # (the args as .long(): truncation)
        t = v.to(tl.int64)
        if k == L_INVERT:
            t = 255 - t
        elif k == L_POSTERIZE:
            bits = tl.minimum(a, 8)
            t = t & (~((1 << (8 - bits)) - 1) & 0xFF)
        elif k == L_SOLARIZE:
            t = tl.where(t >= a, 255 - t, t)
        elif k == L_SOLARIZE_ADD:
            t = tl.where(t < 128, tl.minimum(t + a, 255), t)
        elif k >= L_AUTOCONTRAST:
            hc = tl.load(hist + (i * 4 + c) * 256 + v).to(tl.int64)
            nz = hc > 0
            if k == L_AUTOCONTRAST:
                lo = tl.min(tl.where(nz, v, 256), 0)
                hi = tl.max(tl.where(nz, v, -1), 0)
                scale = 255.0 / tl.maximum(hi - lo, 1).to(tl.float64)
                offset = -lo.to(tl.float64) * scale
                # (two roundings, as torch: a fused multiply-add truncated to the other integer)
                r = libdevice.add_rn(libdevice.mul_rn(v.to(tl.float64), scale), offset)
                r = tl.where(r < 0, -tl.floor(-r), tl.floor(r))  # (trunc)
                r = tl.minimum(tl.maximum(r, 0.0), 255.0).to(tl.int64)
                t = tl.where(hi > lo, r, t)
            else:
                last = tl.max(tl.where(nz, v, -1), 0)
                total = tl.sum(hc, 0)
                at_last = tl.sum(tl.where(v == last, hc, 0), 0)
                step = (total - at_last) // 255
                cum = tl.cumsum(hc, 0) - hc
                r = tl.minimum((step // 2 + cum) // tl.maximum(step, 1), 255)
                ok = (step > 0) & (tl.sum(nz.to(tl.int32), 0) > 1)
                t = tl.where(ok, r, t)
        tl.store(out + (i * 3 + c) * 256 + v, t.to(tl.uint8))

    _LUTK = lut_kernel
    return _LUTK


def _luts_fused(h, names, args):
    """_luts in one launch: [n, 3, 256] uint8."""
    import torch

    from forebay.geometric import to_device_many

    n = h.shape[0]
    codes = np.asarray([int(_LUT_CODE.get(nm, LutOp.Identity)) for nm in names], np.int32)
    (cd,) = to_device_many([(codes, torch.int32)], h.device)
    out = torch.empty((n, 3, 256), dtype=torch.uint8, device=h.device)
    _lut_kernel()[(n, 3)](h.contiguous(), cd, args.contiguous(), out)
    return out


def _luts(h, names, args):
    """Per image [n, 3, 256] LUTs for the LUT ops (h: [n, 4, 256] histograms); each op's tables
    are built only for the images that chose it."""
    import torch

    n = h.shape[0]
    dev = h.device
    v = torch.arange(256, device=dev)
    lut = v[None, None].expand(n, 3, 256).clone()
    for name in set(names) & set(_LUT_OPS):
        idx = _up(np.asarray([i for i, nm in enumerate(names) if nm == name], np.int64), dev)
        k = len(idx)
        a = args[idx]
        V = v[None, None].expand(k, 3, 256)
        if name == "Invert":
            t = 255 - V
        elif name == "PosterizeIncreasing":
            bits = a.long().clamp(max=8)
            t = V & (~((1 << (8 - bits)) - 1) & 0xFF)[:, None, None]
        elif name == "SolarizeIncreasing":
            t = torch.where(V >= a.long()[:, None, None], 255 - V, V)
        elif name == "SolarizeAdd":
            t = torch.where(V < 128, (V + a.long()[:, None, None]).clamp(max=255), V)
        elif name == "AutoContrast":
            hc = h[idx, :3].long()
            nz = hc > 0
            lo = torch.where(nz, V, 256).min(2).values
            hi = torch.where(nz, V, -1).max(2).values
            scale = 255.0 / (hi - lo).clamp(min=1).double()
            offset = -lo.double() * scale
            t = (V.double() * scale[..., None] + offset[..., None]).trunc().clamp(0, 255).long()
            t = torch.where((hi > lo)[..., None], t, V)
        else:  # Equalize
            hc = h[idx, :3].long()
            last = torch.where(hc > 0, V, -1).max(2).values
            step = (hc.sum(2) - torch.gather(hc, 2, last.clamp(min=0)[..., None])[..., 0]) // 255
            cum = torch.cumsum(hc, 2) - hc
            t = ((step[..., None] // 2 + cum) // step.clamp(min=1)[..., None]).clamp(max=255)
            ok = (step > 0) & ((hc > 0).sum(2) > 1)
            t = torch.where(ok[..., None], t, V)
        lut[idx] = t
    return lut


def apply_fused(x, ra: RandAugment, seed: int, positions, frames: int = 1):
    """`apply` by the Triton kernels: bit-identical (tested), ~2 launches per layer."""
    import torch
    import triton

    k = _kernels()
    ops, args = draws(ra, seed, positions)
    if frames > 1:
        ops, args = np.repeat(ops, frames, 0), np.repeat(args, frames, 0)
    N, _, H, W = x.shape
    dev = x.device
    # Two private buffers: the input is never written (ping-pong from x would overwrite it).
    cur = x.contiguous()
    bufs = [torch.empty_like(cur), torch.empty_like(cur)]
    w = 0
    BLOCK = 1024
    nb = triton.cdiv(H * W, BLOCK)
    fill = _up(np.asarray(ra.fill, np.int32), dev)
    for j in range(ops.shape[1]):
        names = [ra.ops[o] if o >= 0 else "" for o in ops[:, j]]
        if not any(names):
            continue
        kind = np.zeros(N, np.int32)
        mats = np.zeros((N, 6))
        for i, nm in enumerate(names):
            if nm in _LUT_OPS:
                kind[i] = _KIND_LUT
            elif nm in _BLEND:
                kind[i] = int(_BLEND[nm])
            elif nm in GEOMETRIC:
                kind[i] = _KIND_GEO
                mats[i] = _geo_matrix(nm, float(args[i, j]), W, H)
        need = np.isin(names, ("AutoContrast", "Equalize", "ContrastIncreasing")).astype(np.int32)
        # One packed upload per layer (need, args, kind, matrices; were five).
        from forebay.geometric import to_device_many

        need_d, a, kind_d, mats_d = to_device_many([(need, torch.int32), (args[:, j].astype(np.float64), torch.float64),
                                                    (kind, torch.int32), (mats, torch.float64)], dev)
        h = torch.zeros(N, 4, 256, dtype=torch.int32, device=dev)
        if need.any():
            k["hist"][(N, nb)](cur, h, need_d, H * W, BLOCK=BLOCK)
        lut = _luts_fused(h, names, a) if (kind == _KIND_LUT).any() else torch.zeros(N, 3, 256, dtype=torch.uint8,
                                                                                       device=dev)
        hg = h[:, 3].double()
        mean = ((hg * torch.arange(256, device=dev)).sum(1) / (H * W) + 0.5).floor().to(torch.int32)
        nxt = bufs[w]
        k["apply"][(N, nb)](cur, nxt, kind_d, a.float(), mean, lut, mats_d, fill, H, W, BLOCK=BLOCK)
        cur, w = nxt, 1 - w
    return cur if cur.data_ptr() != x.data_ptr() else cur.clone()

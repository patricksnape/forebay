"""RandAugment's kernels (launched from Rust by the augment executor).

randaugment_hist (per image R / G / B / gray histograms, only for images whose op needs them),
randaugment_lut (every LUT op's tables in one launch), randaugment_mean (the gray mean PIL's
contrast blends with), randaugment_apply (one layer's op per image: LUT, PIL affine, or a blend with
a degenerate image). Op kinds / LUT ops are Rust enums (forebay_plan::augment::{RaKind, LutOp}),
read as constexprs."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from forebay._forebay import LutOp, RaKind
from forebay.kernels.sampling import mapped, within

K_NONE = tl.constexpr(int(RaKind.Skip))
K_BRIGHTNESS = tl.constexpr(int(RaKind.Brightness))
K_COLOR = tl.constexpr(int(RaKind.Color))
K_CONTRAST = tl.constexpr(int(RaKind.Contrast))
K_SHARPNESS = tl.constexpr(int(RaKind.Sharpness))
K_LUT = tl.constexpr(int(RaKind.Lut))
K_GEO = tl.constexpr(int(RaKind.Geo))
L_INVERT = tl.constexpr(int(LutOp.Invert))
L_POSTERIZE = tl.constexpr(int(LutOp.Posterize))
L_SOLARIZE = tl.constexpr(int(LutOp.Solarize))
L_SOLARIZE_ADD = tl.constexpr(int(LutOp.SolarizeAdd))
L_AUTOCONTRAST = tl.constexpr(int(LutOp.AutoContrast))
L_EQUALIZE = tl.constexpr(int(LutOp.Equalize))


@triton.jit
def randaugment_hist(x_ptr, h_ptr, need_ptr, HW, BLOCK: tl.constexpr):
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
    v = tl.where(v < 0.0, tl.math.ceil(v), tl.math.floor(v))
    return tl.minimum(tl.maximum(v, 0.0), 255.0)


@triton.jit
def _px(base, plane, W, xi, yi, m):
    return tl.load(base + plane + yi.to(tl.int64) * W + xi, mask=m, other=0).to(tl.float32)


@triton.jit
def randaugment_apply(
    x_ptr, out_ptr, kind_ptr, f_ptr, mean_ptr, lut_ptr, mat_ptr, fill_ptr, H, W, BLOCK: tl.constexpr
):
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
    elif kind == K_LUT:
        lb = lut_ptr + img * 3 * 256
        for c in tl.static_range(3):
            vi = tl.load(base + c * HW + offs, mask=m, other=0).to(tl.int32)
            tl.store(ob + c * HW + offs, tl.load(lb + c * 256 + vi, mask=m, other=0), mask=m)
    elif kind == K_GEO:
        # PIL's affine: bilinear, edge-clamped taps, fill outside, truncated. (The rounding is
        # spelled out, as in forebay.kernels.sampling.)
        xx = ox.to(tl.float32) + 0.5
        yy = oy.to(tl.float32) + 0.5
        ux, uy = mapped(mat_ptr + img * 6, xx, yy)
        inside = within(ux, uy, W, H)
        sx = libdevice.sub_rn(ux, 0.5)
        sy = libdevice.sub_rn(uy, 0.5)
        x0f = tl.math.floor(sx)
        y0f = tl.math.floor(sy)
        fx = libdevice.sub_rn(sx, x0f)
        fy = libdevice.sub_rn(sy, y0f)
        gx = libdevice.sub_rn(1.0, fx)
        gy = libdevice.sub_rn(1.0, fy)
        x0 = x0f.to(tl.int32)
        y0 = y0f.to(tl.int32)
        xa = tl.minimum(tl.maximum(x0, 0), W - 1)
        xb = tl.minimum(tl.maximum(x0 + 1, 0), W - 1)
        ya = tl.minimum(tl.maximum(y0, 0), H - 1)
        yb = tl.minimum(tl.maximum(y0 + 1, 0), H - 1)
        for c in tl.static_range(3):
            p = c * HW
            top = libdevice.mul_rn(_px(base, p, W, xb, ya, m), fx)
            top = tl.math.fma(_px(base, p, W, xa, ya, m), gx, top)
            bot = libdevice.mul_rn(_px(base, p, W, xb, yb, m), fx)
            bot = tl.math.fma(_px(base, p, W, xa, yb, m), gx, bot)
            vg = tl.math.fma(top, gy, libdevice.mul_rn(bot, fy))
            vg = tl.where(inside, vg, tl.load(fill_ptr + c).to(tl.float32))
            vg = tl.minimum(tl.maximum(tl.math.floor(vg), 0.0), 255.0)
            tl.store(ob + p + offs, vg.to(tl.uint8), mask=m)
    else:
        # Blends with a degenerate image (float32, PIL Image.blend).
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
            else:
                # SMOOTH: 3x3 [1 1 1; 1 5 1; 1 1 1] / 13, edges unchanged.
                xl = tl.maximum(ox - 1, 0)
                xr = tl.minimum(ox + 1, W - 1)
                yu = tl.maximum(oy - 1, 0)
                yd = tl.minimum(oy + 1, H - 1)
                s = (
                    tl.load(base + p + yu.to(tl.int64) * W + xl, mask=m, other=0).to(tl.float32)
                    + tl.load(base + p + yu.to(tl.int64) * W + ox, mask=m, other=0).to(tl.float32)
                    + tl.load(base + p + yu.to(tl.int64) * W + xr, mask=m, other=0).to(tl.float32)
                    + tl.load(base + p + oy.to(tl.int64) * W + xl, mask=m, other=0).to(tl.float32)
                    + 5.0 * v
                    + tl.load(base + p + oy.to(tl.int64) * W + xr, mask=m, other=0).to(tl.float32)
                    + tl.load(base + p + yd.to(tl.int64) * W + xl, mask=m, other=0).to(tl.float32)
                    + tl.load(base + p + yd.to(tl.int64) * W + ox, mask=m, other=0).to(tl.float32)
                    + tl.load(base + p + yd.to(tl.int64) * W + xr, mask=m, other=0).to(tl.float32)
                )
                sm = tl.math.floor(s / 13.0 + 0.5)
                d = tl.where(edge, v, tl.minimum(tl.maximum(sm, 0.0), 255.0))
            tl.store(ob + p + offs, _blendf(d, v, f).to(tl.uint8), mask=m)


@triton.jit
def randaugment_lut(hist, code, arg, out):
    i = tl.program_id(0)
    c = tl.program_id(1)
    v = tl.arange(0, 256)
    k = tl.load(code + i)
    # The args as .long(): truncation.
    a = tl.load(arg + i).to(tl.int64)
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
            r = tl.where(r < 0, -tl.floor(-r), tl.floor(r))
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


@triton.jit
def randaugment_mean(h_ptr, mean_ptr, HW):
    """Per image: floor(sum(v x gray histogram[v]) / HW + 0.5).

    The mean PIL's contrast blends
    with (an exact integer sum: equal to the float64 formula)."""
    img = tl.program_id(0).to(tl.int64)
    v = tl.arange(0, 256)
    hg = tl.load(h_ptr + (img * 4 + 3) * 256 + v).to(tl.int64)
    tot = tl.sum(hg * v.to(tl.int64), 0)
    tl.store(mean_ptr + img, tl.floor(tot.to(tl.float64) / HW + 0.5).to(tl.int32))

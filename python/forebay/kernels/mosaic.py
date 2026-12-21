"""YOLO Mosaic + RandomPerspective + RandomHSV + RandomFlip in one pass.

Declared in forebay.mosaic as a
forebay.Kernel, launched from Rust. Per output pixel: the flipped column's source point on the 2s x 2s
canvas through M^-1 (cv2.warpAffine's inverse map; float32), grid_sample's bilinear in PyTorch's corner
order over the canvas (each texel read from whichever of the 4 patches covers it, else the fill;
zero padding of canvas - fill), rounded half to even; then OpenCV's 8-bit RGB -> HSV (fixed-point
tables), the image's LUTs and OpenCV's float32 HSV -> RGB (truncation), as forebay.mosaic's
reference."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

# OpenCV's sector table (r, g, b entries of {v, p, q, t}).
_SECT = ((0, 3, 1), (2, 0, 1), (1, 0, 3), (1, 2, 0), (3, 1, 0), (0, 1, 2))


@triton.jit
def _texel(rect, b, xi, yi, S, CW, live):
    """Where canvas texel (xi, yi) comes from.

    Returns (inside the canvas, covered by a patch, the covering
    patch's offset of channel 0 in `img`). The 4 patches do not overlap: the last hit wins, as the
    reference composes them."""
    inside = live & (xi >= 0) & (xi < CW) & (yi >= 0) & (yi < CW)
    hit = tl.zeros(xi.shape, tl.int1)
    off = tl.zeros(xi.shape, tl.int64)
    for k in range(0, 4):
        r = rect + (b * 4 + k) * 7
        x1 = tl.load(r)
        y1 = tl.load(r + 1)
        x2 = tl.load(r + 2)
        y2 = tl.load(r + 3)
        src = tl.load(r + 4).to(tl.int64)
        h = inside & (xi >= x1) & (xi < x2) & (yi >= y1) & (yi < y2)
        o = (src * 3 * S + (yi + tl.load(r + 6))) * S + (xi + tl.load(r + 5))
        off = tl.where(h, o, off)
        hit = hit | h
    return inside, hit, off


@triton.jit
def _sample(img, inside, hit, off, c, S, fill):
    """Channel c of a texel located by _texel, minus the fill (0 outside the canvas: zero padding)."""
    v = tl.load(img + off + c * S * S, mask=hit, other=0).to(tl.float32)
    v = tl.where(hit, v, fill)
    return tl.where(inside, v - fill, 0.0)


@triton.jit
def _pick(e, t0, t1, t2, t3):
    return tl.where(e == 0, t0, tl.where(e == 1, t1, tl.where(e == 2, t2, t3)))


@triton.jit
def mosaic_compose(img, out, prm, rect, lut, tabs, flip, S, CW, fill, HSV, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < S * S
    yo = offs // S
    xo = offs % S
    xs = tl.where(tl.load(flip + b) != 0, S - 1 - xo, xo)
    p = prm + b * 6
    # The source point and grid_sample's normalised grid in float32 (IEEE-rounded steps, the
    # reference's operation order; float64 here ran at 1/32 rate on consumer GPUs for ~0.003 levels).
    xf = xs.to(tl.float32)
    yf = yo.to(tl.float32)
    a0 = tl.load(p).to(tl.float32)
    a1 = tl.load(p + 1).to(tl.float32)
    a2 = tl.load(p + 2).to(tl.float32)
    a3 = tl.load(p + 3).to(tl.float32)
    a4 = tl.load(p + 4).to(tl.float32)
    a5 = tl.load(p + 5).to(tl.float32)
    sx = libdevice.add_rn(libdevice.add_rn(libdevice.mul_rn(a0, xf), libdevice.mul_rn(a1, yf)), a2)
    sy = libdevice.add_rn(libdevice.add_rn(libdevice.mul_rn(a3, xf), libdevice.mul_rn(a4, yf)), a5)
    cwf = CW.to(tl.float32)
    gx = libdevice.sub_rn(libdevice.div_rn(libdevice.add_rn(2.0 * sx, 1.0), cwf), 1.0)
    gy = libdevice.sub_rn(libdevice.div_rn(libdevice.add_rn(2.0 * sy, 1.0), cwf), 1.0)
    W = CW.to(tl.float32)
    ix = ((gx + 1.0) * W - 1.0) / 2.0
    iy = ((gy + 1.0) * W - 1.0) / 2.0
    x0f = tl.floor(ix)
    y0f = tl.floor(iy)
    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)
    w_nw = (x0f + 1.0 - ix) * (y0f + 1.0 - iy)
    w_ne = (ix - x0f) * (y0f + 1.0 - iy)
    w_sw = (x0f + 1.0 - ix) * (iy - y0f)
    w_se = (ix - x0f) * (iy - y0f)
    rgb0 = tl.zeros([BLOCK], tl.int32)
    rgb1 = tl.zeros([BLOCK], tl.int32)
    rgb2 = tl.zeros([BLOCK], tl.int32)
    # The 4 taps' sources, located once for all channels.
    i00, h00, o00 = _texel(rect, b, x0, y0, S, CW, live)
    i10, h10, o10 = _texel(rect, b, x0 + 1, y0, S, CW, live)
    i01, h01, o01 = _texel(rect, b, x0, y0 + 1, S, CW, live)
    i11, h11, o11 = _texel(rect, b, x0 + 1, y0 + 1, S, CW, live)
    for c in range(0, 3):
        v = _sample(img, i00, h00, o00, c, S, fill) * w_nw
        v += _sample(img, i10, h10, o10, c, S, fill) * w_ne
        v += _sample(img, i01, h01, o01, c, S, fill) * w_sw
        v += _sample(img, i11, h11, o11, c, S, fill) * w_se
        q = tl.minimum(tl.maximum(libdevice.rint(v + fill), 0.0), 255.0).to(tl.int32)
        if c == 0:
            rgb0 = q
        elif c == 1:
            rgb1 = q
        else:
            rgb2 = q
    o = out + b * 3 * S * S + offs
    if HSV != 0:
        r = rgb0
        g = rgb1
        bb = rgb2
        v = tl.maximum(tl.maximum(r, g), bb)
        diff = v - tl.minimum(tl.minimum(r, g), bb)
        vr = tl.where(v == r, -1, 0)
        vg = tl.where(v == g, -1, 0)
        sat = (diff * tl.load(tabs + v, mask=live, other=0) + 2048) >> 12
        h = (vr & (g - bb)) + (~vr & ((vg & (bb - r + 2 * diff)) + (~vg & (r - g + 4 * diff))))
        h = (h * tl.load(tabs + 256 + diff, mask=live, other=0) + 2048) >> 12
        h = h + tl.where(h < 0, 180, 0)
        lb = lut + b * 768
        h2 = tl.load(lb + h, mask=live, other=0).to(tl.float32)
        s2 = tl.load(lb + 256 + sat, mask=live, other=0).to(tl.float32)
        v2 = tl.load(lb + 512 + v, mask=live, other=0).to(tl.float32)
        hh = libdevice.mul_rn(h2, 0.03333333333333333)
        ss = libdevice.mul_rn(s2, 0.00392156862745098)
        vv = libdevice.mul_rn(v2, 0.00392156862745098)
        hh = tl.where(hh >= 6.0, hh - 6.0, hh)
        sector = tl.floor(hh).to(tl.int32)
        f = hh - sector.to(tl.float32)
        sector = tl.where(sector >= 6, 0, sector)
        t0 = vv
        t1 = libdevice.mul_rn(vv, 1.0 - ss)
        t2 = libdevice.mul_rn(vv, 1.0 - libdevice.mul_rn(ss, f))
        t3 = libdevice.mul_rn(vv, 1.0 - libdevice.mul_rn(ss, 1.0 - f))
        er = tl.where(
            sector == 0,
            0,
            tl.where(
                sector == 1,
                2,
                tl.where(sector == 2, 1, tl.where(sector == 3, 1, tl.where(sector == 4, 3, 0))),
            ),
        )
        eg = tl.where(
            sector == 0,
            3,
            tl.where(
                sector == 1,
                0,
                tl.where(sector == 2, 0, tl.where(sector == 3, 2, tl.where(sector == 4, 1, 1))),
            ),
        )
        eb = tl.where(
            sector == 0,
            1,
            tl.where(
                sector == 1,
                1,
                tl.where(sector == 2, 3, tl.where(sector == 3, 0, tl.where(sector == 4, 0, 2))),
            ),
        )
        gray = s2 == 0.0
        for c in range(0, 3):
            e = er if c == 0 else (eg if c == 1 else eb)
            x = tl.where(gray, vv, _pick(e, t0, t1, t2, t3))
            y = tl.minimum(tl.maximum(libdevice.trunc(libdevice.mul_rn(x, 255.0)), 0.0), 255.0)
            tl.store(o + c * S * S, y.to(tl.uint8), mask=live)
    else:
        tl.store(o, rgb0.to(tl.uint8), mask=live)
        tl.store(o + S * S, rgb1.to(tl.uint8), mask=live)
        tl.store(o + 2 * S * S, rgb2.to(tl.uint8), mask=live)

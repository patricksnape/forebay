"""The image engine's kernels.

image_crop_resize: batched crop + resize: packed RGB images of different sizes in one staging buffer
-> planar uint8 [B, 3, dh, dw]. MODE 0: PIL's antialiased bilinear (a triangle, support the
downscale, normalised weights); MODE 1: PIL's antialiased bicubic (a = -0.5, support 2 x the
downscale). Past the image both repeat the edge pixel where the crop clamps and are black where it
pads, a pixel on the edge weighted by the share of its footprint inside. MODE 2: area averaging
(OpenCV's INTER_AREA): every source pixel under the footprint, weighted by its overlap, over the
footprint's area (past the image: black where the crop pads, the edge pixel where it clamps). MODE
3: nearest, the source pixel under the output pixel's centre, floor(c0 + (u + 1/2) s) in float32
with one fused multiply-add (the CPU path computes the same), so values such as mask labels never
blend. MODE 4: PIL's antialiased Lanczos (3 lobes, support 3 x the downscale), with MODE 1's edges.

descs: the CropDesc array (40 bytes each: u64 offset; i32 width, height; f32 x, y, w, h; i32 flip),
passed three times as int64 / int32 / float32 views."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _cubic(x):
    """Keys cubic (a = -0.5: PIL's bicubic)."""
    a = -0.5
    t = tl.abs(x)
    near = ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0
    far = ((a * t - 5.0 * a) * t + 8.0 * a) * t - 4.0 * a
    return tl.where(t < 1.0, near, tl.where(t < 2.0, far, 0.0))


@triton.jit
def _lanczos(x):
    """Lanczos with 3 lobes: sinc(x) sinc(x / 3)."""
    t = tl.abs(x)
    near = t < 1e-4
    d = tl.where(near, 1.0, t)
    # (3 / pi^2)
    v = 0.3039635509270133 * libdevice.sinpi(d) * libdevice.sinpi(d / 3.0) / (d * d)
    return tl.where(near, 1.0, tl.where(t < 3.0, v, 0.0))


@triton.jit
def _weight(x, MODE):
    """The filter at x, in downscaled source pixels: a triangle, Keys' cubic or Lanczos."""
    if MODE == 0:
        w = tl.maximum(1.0 - tl.abs(x), 0.0)
    elif MODE == 1:
        w = _cubic(x)
    else:
        w = _lanczos(x)
    return w


@triton.jit
def _pass(v, U8: tl.constexpr):
    """What one of PIL's passes (rows, then columns) stores: 8-bit images rounded and clipped.

    Exact halves are common, and round up whatever the float32 error (the 2^-12 past 0.5)."""
    if U8:
        v = tl.minimum(tl.maximum(libdevice.floor(v + 0.500244140625), 0.0), 255.0)
    return v


@triton.jit
def _covered(c0, s, u, n):
    """The share of an output pixel's footprint inside [0, n]: of clamp(ceil(s), 1, 4) samples."""
    k = tl.minimum(4, tl.maximum(1, tl.ceil(s).to(tl.int32)))
    inside = tl.zeros(u.shape, tl.float32)
    for i in range(0, k):
        x = c0 + (u + (i + 0.5) / k) * s
        inside += tl.where((x >= 0.0) & (x <= n), 1.0, 0.0)
    return inside / k


@triton.jit
def _load(p, take):
    """The samples at `p`, 0 where `take` is false (None: all, faster if few are skipped)."""
    if take is None:
        v = tl.load(p)
    else:
        v = tl.load(p, mask=take, other=0)
    return v.to(tl.float32)


@triton.jit
def _add(c0, c1, c2, wgt, p, take, RGB: tl.constexpr):
    """Add wgt x the source pixels at `p` to the channels' sums (the first alone without RGB)."""
    c0 += wgt * _load(p, take)
    if RGB:
        c1 += wgt * _load(p + 1, take)
        c2 += wgt * _load(p + 2, take)
    return c0, c1, c2


@triton.jit
def _store(o, v, live):
    """Store `v` at `o` in its element type: ints rounded and clamped to range, floats unchanged."""
    if o.dtype.element_ty == tl.uint8:
        tl.store(o, tl.minimum(tl.maximum(libdevice.rint(v), 0.0), 255.0).to(tl.uint8), mask=live)
    elif o.dtype.element_ty == tl.uint16:
        tl.store(
            o, tl.minimum(tl.maximum(libdevice.rint(v), 0.0), 65535.0).to(tl.uint16), mask=live
        )
    else:
        tl.store(o, v.to(o.dtype.element_ty), mask=live)


@triton.jit
def _crop_resize(
    staging, d64, d32, df, out, dw, dh, MODE, C, k, RGB: tl.constexpr, BLOCK: tl.constexpr
):
    """The body of both entry points: channel k of C, or with RGB all three from k = 0.

    Channels share a pixel's coordinates and weights."""
    b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < dw * dh
    dy = offs // dw
    dx = offs % dw
    U8: tl.constexpr = staging.dtype.element_ty == tl.uint8
    esz = staging.dtype.element_ty.primitive_bitwidth // 8
    base = tl.load(d64 + b * 5) // esz
    w = tl.load(d32 + b * 10 + 2)
    h = tl.load(d32 + b * 10 + 3)
    cx = tl.load(df + b * 10 + 4)
    cy = tl.load(df + b * 10 + 5)
    cw = tl.load(df + b * 10 + 6)
    chh = tl.load(df + b * 10 + 7)
    flip = tl.load(d32 + b * 10 + 8)
    sx = cw / dw.to(tl.float32)
    sy = chh / dh.to(tl.float32)
    ox = tl.where((flip & 1) != 0, dw - 1 - dx, dx)
    pad = (flip & 2) != 0
    img = staging + base + k
    c0 = tl.zeros([BLOCK], tl.float32)
    c1 = tl.zeros([BLOCK], tl.float32)
    c2 = tl.zeros([BLOCK], tl.float32)
    wf = w.to(tl.float32)
    hf = h.to(tl.float32)
    if (MODE <= 1) | (MODE == 4):
        # The taps within support x the downscale of the output pixel's centre, their weights
        # normalised over the image (per item: the tap counts are this program's scalars).
        support = tl.where(MODE == 0, 1.0, tl.where(MODE == 1, 2.0, 3.0))
        fsx = tl.maximum(sx, 1.0)
        fsy = tl.maximum(sy, 1.0)
        ifx = 1.0 / fsx
        ify = 1.0 / fsy
        rx = support * fsx
        ry = support * fsy
        # (taps [floor(c - r + 0.5), floor(c + r + 0.5)): never more than ceil(2r))
        ntx = tl.ceil(2.0 * rx).to(tl.int32)
        nty = tl.ceil(2.0 * ry).to(tl.int32)
        ux = ox.to(tl.float32)
        uy = dy.to(tl.float32)
        ccx = cx + (ux + 0.5) * sx
        ccy = cy + (uy + 0.5) * sy
        # The pixels there are: the image, extended to the box by its edge pixels where it clamps.
        lx = 0.0
        ly = 0.0
        hx = wf
        hy = hf
        cover = tl.zeros([BLOCK], tl.float32) + 1.0
        if pad:
            if MODE == 0:
                cover = _covered(cx, sx, ux, wf) * _covered(cy, sy, uy, hf)
            else:
                centre = (ccx >= 0.0) & (ccy >= 0.0) & (ccx <= wf) & (ccy <= hf)
                cover = tl.where(centre, 1.0, 0.0)
        else:
            lx = tl.minimum(tl.floor(cx), 0.0)
            ly = tl.minimum(tl.floor(cy), 0.0)
            hx = tl.maximum(tl.ceil(cx + cw), wf)
            hy = tl.maximum(tl.ceil(cy + chh), hf)
        bx0 = tl.maximum(libdevice.floor(ccx - rx + 0.5), lx)
        by0 = tl.maximum(libdevice.floor(ccy - ry + 0.5), ly)
        bx1 = tl.minimum(libdevice.floor(ccx + rx + 0.5), hx)
        by1 = tl.minimum(libdevice.floor(ccy + ry + 0.5), hy)
        sumx = tl.zeros([BLOCK], tl.float32)
        for i in range(0, ntx):
            xx = bx0 + i
            sumx += tl.where(xx < bx1, _weight((xx - ccx + 0.5) * ifx, MODE), 0.0)
        nx = tl.where(tl.abs(sumx) > 1e-6, 1.0 / sumx, 0.0)
        sumy = tl.zeros([BLOCK], tl.float32)
        for j in range(0, nty):
            yy = by0 + j
            wy = tl.where(yy < by1, _weight((yy - ccy + 0.5) * ify, MODE), 0.0)
            sumy += wy
            yi = tl.minimum(tl.maximum(yy.to(tl.int32), 0), h - 1)
            r0 = tl.zeros([BLOCK], tl.float32)
            r1 = tl.zeros([BLOCK], tl.float32)
            r2 = tl.zeros([BLOCK], tl.float32)
            for i in range(0, ntx):
                xx = bx0 + i
                wx = tl.where(xx < bx1, _weight((xx - ccx + 0.5) * ifx, MODE), 0.0)
                xi = tl.minimum(tl.maximum(xx.to(tl.int32), 0), w - 1)
                pp = img + (yi * w + xi).to(tl.int64) * C
                r0, r1, r2 = _add(r0, r1, r2, wx, pp, None, RGB)
            c0 += wy * _pass(r0 * nx, U8)
            if RGB:
                c1 += wy * _pass(r1 * nx, U8)
                c2 += wy * _pass(r2 * nx, U8)
        norm = tl.where(tl.abs(sumy) > 1e-6, cover / sumy, 0.0)
        c0 = _pass(c0 * norm, U8)
        c1 = _pass(c1 * norm, U8)
        c2 = _pass(c2 * norm, U8)
    if MODE == 2:
        # Area averaging: each source pixel in [x0, x0 + sx) x [y0, y0 + sy) weighs its overlap.
        fx0 = cx + ox.to(tl.float32) * sx
        fy0 = cy + dy.to(tl.float32) * sy
        ax0 = libdevice.floor(fx0)
        ay0 = libdevice.floor(fy0)
        ntx = tl.ceil(sx).to(tl.int32) + 1
        nty = tl.ceil(sy).to(tl.int32) + 1
        for j in range(0, nty):
            yy = ay0 + j
            wy = tl.maximum(tl.minimum(yy + 1.0, fy0 + sy) - tl.maximum(yy, fy0), 0.0)
            yin = (yy >= 0.0) & (yy < hf)
            yi = tl.minimum(tl.maximum(yy.to(tl.int32), 0), h - 1)
            for i in range(0, ntx):
                xx = ax0 + i
                wx = tl.maximum(tl.minimum(xx + 1.0, fx0 + sx) - tl.maximum(xx, fx0), 0.0)
                xin = (xx >= 0.0) & (xx < wf)
                xi = tl.minimum(tl.maximum(xx.to(tl.int32), 0), w - 1)
                take = live & (wx * wy > 0.0)
                if pad:
                    # Padded: black outside the image.
                    take = take & xin & yin
                wgt = tl.where(take, wx * wy, 0.0)
                pp = img + (yi * w + xi).to(tl.int64) * C
                c0, c1, c2 = _add(c0, c1, c2, wgt, pp, take, RGB)
        area = 1.0 / (sx * sy)
        c0, c1, c2 = c0 * area, c1 * area, c2 * area
    if MODE == 3:
        # Nearest: the source pixel under the output pixel's centre (black where the crop pads).
        xx = libdevice.floor(libdevice.fma(ox.to(tl.float32) + 0.5, sx, cx))
        yy = libdevice.floor(libdevice.fma(dy.to(tl.float32) + 0.5, sy, cy))
        take = live
        if pad:
            take = live & (xx >= 0.0) & (xx < wf) & (yy >= 0.0) & (yy < hf)
        xi = tl.minimum(tl.maximum(xx.to(tl.int32), 0), w - 1)
        yi = tl.minimum(tl.maximum(yy.to(tl.int32), 0), h - 1)
        pp = img + (yi * w + xi).to(tl.int64) * C
        c0, c1, c2 = _add(c0, c1, c2, 1.0, pp, take, RGB)
    plane = (dw * dh).to(tl.int64)
    o = out + (b.to(tl.int64) * C + k) * plane + offs
    _store(o, c0, live)
    if RGB:
        _store(o + plane, c1, live)
        _store(o + 2 * plane, c2, live)


@triton.jit
def image_crop_resize(staging, d64, d32, df, out, dw, dh, MODE, BLOCK: tl.constexpr):
    """8-bit RGB: one program per (item, pixel block) writes all three channels."""
    _crop_resize(staging, d64, d32, df, out, dw, dh, MODE, 3, 0, True, BLOCK)


@triton.jit
def image_crop_resize_px(staging, d64, d32, df, out, dw, dh, MODE, C, BLOCK: tl.constexpr):
    """Crop and resize, as image_crop_resize, for any sample layout.

    C interleaved channels of staging's element type (uint8, uint16, float32) -> planar [B, C, dh,
    dw] of the same type. One program per (item, pixel block, channel). Descriptor offsets are in
    bytes."""
    k = tl.program_id(2)
    _crop_resize(staging, d64, d32, df, out, dw, dh, MODE, C, k, False, BLOCK)


@triton.jit
def pixel_normalize(x, out, mean, istd, C, HW, SCALE, BLOCK: tl.constexpr):
    """`Normalize` for image layouts other than 8-bit RGB.

    out = (x * SCALE - mean[c]) * istd[c], float32, for x [B, C, H, W] of uint8, uint16 or float32
    (SCALE: 1 / the dtype's maximum, or 1 for floats). One program per (item and channel, pixel
    block)."""
    bc = tl.program_id(0)
    c = bc % C
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < HW
    at = bc.to(tl.int64) * HW + offs
    v = tl.load(x + at, mask=live, other=0).to(tl.float32)
    m = tl.load(mean + c)
    s = tl.load(istd + c)
    tl.store(out + at, (v * SCALE - m) * s, mask=live)

"""The image engine's kernels.

image_crop_resize: batched crop + resize (the Triton port of forebay-gpu's crop_resize.cu): packed RGB images of
different sizes in one staging buffer -> planar uint8 [B, 3, dh, dw]. MODE 0: downscaling averages
n x n bilinear samples over the output pixel's footprint (n = ceil(scale), capped at 4); MODE 1:
PIL / torchvision antialiased bicubic (a = -0.5, support 2 x the downscale, normalised weights); MODE 2: area
averaging (OpenCV's INTER_AREA): every source pixel under the footprint, weighted by its overlap, over the
footprint's area (past the image: black where the crop pads, the edge pixel where it clamps); MODE 3: nearest, the
source pixel under the output pixel's centre, floor(c0 + (u + 1/2) s) in float32 with one fused multiply-add (the
CPU path's nearest_into computes the same), so values such as mask labels never blend.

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
def image_crop_resize(staging, d64, d32, df, out, dw, dh, MODE, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < dw * dh
    dy = offs // dw
    dx = offs % dw
    base = tl.load(d64 + b * 5)
    w = tl.load(d32 + b * 10 + 2)
    h = tl.load(d32 + b * 10 + 3)
    cx = tl.load(df + b * 10 + 4)
    cy = tl.load(df + b * 10 + 5)
    cw = tl.load(df + b * 10 + 6)
    chh = tl.load(df + b * 10 + 7)
    flip = tl.load(d32 + b * 10 + 8)
    sx = cw / dw.to(tl.float32)
    sy = chh / dh.to(tl.float32)
    nx = tl.minimum(4, tl.maximum(1, tl.ceil(sx).to(tl.int32)))
    ny = tl.minimum(4, tl.maximum(1, tl.ceil(sy).to(tl.int32)))
    ox = tl.where((flip & 1) != 0, dw - 1 - dx, dx)
    pad = (flip & 2) != 0
    img = staging + base
    r = tl.zeros([BLOCK], tl.float32)
    g = tl.zeros([BLOCK], tl.float32)
    bl = tl.zeros([BLOCK], tl.float32)
    wf = w.to(tl.float32)
    hf = h.to(tl.float32)
    if MODE == 1:
        # PIL / torchvision antialiased bicubic: taps within support x the downscale around the
        # output pixel's centre, weights normalised over the taps inside the image (per item: the
        # tap counts are this program's scalars).
        fsx = tl.maximum(sx, 1.0)
        fsy = tl.maximum(sy, 1.0)
        # (taps [floor(c - 2f + 0.5), floor(c + 2f + 0.5)): never more than ceil(4f) of them;
        # the + 2 this had read 49 taps a pixel for CLIP's ~1.1x downscale, where 25 cover it)
        ntx = tl.minimum(tl.ceil(4.0 * fsx).to(tl.int32), 24)
        nty = tl.minimum(tl.ceil(4.0 * fsy).to(tl.int32), 24)
        ccx = cx + (ox.to(tl.float32) + 0.5) * sx
        ccy = cy + (dy.to(tl.float32) + 0.5) * sy
        bx0 = tl.maximum(libdevice.floor(ccx - 2.0 * fsx + 0.5), 0.0)
        by0 = tl.maximum(libdevice.floor(ccy - 2.0 * fsy + 0.5), 0.0)
        bx1 = tl.minimum(libdevice.floor(ccx + 2.0 * fsx + 0.5), wf)
        by1 = tl.minimum(libdevice.floor(ccy + 2.0 * fsy + 0.5), hf)
        inside = live
        if pad:
            inside = live & (ccx >= 0.0) & (ccy >= 0.0) & (ccx <= wf) & (ccy <= hf)
        sumx = tl.zeros([BLOCK], tl.float32)
        for i in range(0, ntx):
            xx = bx0 + i
            sumx += tl.where(xx < bx1, _cubic((xx - ccx + 0.5) / fsx), 0.0)
        sumy = tl.zeros([BLOCK], tl.float32)
        for j in range(0, nty):
            yy = by0 + j
            wy = tl.where(yy < by1, _cubic((yy - ccy + 0.5) / fsy), 0.0)
            sumy += wy
            for i in range(0, ntx):
                xx = bx0 + i
                wgt = wy * tl.where(xx < bx1, _cubic((xx - ccx + 0.5) / fsx), 0.0)
                take = inside & (xx < bx1) & (yy < by1)
                pp = img + (yy.to(tl.int32) * w + xx.to(tl.int32)).to(tl.int64) * 3
                r += wgt * tl.load(pp, mask=take, other=0).to(tl.float32)
                g += wgt * tl.load(pp + 1, mask=take, other=0).to(tl.float32)
                bl += wgt * tl.load(pp + 2, mask=take, other=0).to(tl.float32)
        norm = tl.where(inside, 1.0 / tl.maximum(sumx * sumy, 1e-12), 0.0)
        r = r * norm
        g = g * norm
        bl = bl * norm
    if MODE == 2:
        # Area averaging: the footprint [x0, x0 + sx) x [y0, y0 + sy) in source pixels; each source pixel it
        # touches weighs its overlap (per item: the tap counts are this program's scalars).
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
            yi = tl.minimum(tl.maximum(yy, 0.0), hf - 1.0).to(tl.int32)
            for i in range(0, ntx):
                xx = ax0 + i
                wx = tl.maximum(tl.minimum(xx + 1.0, fx0 + sx) - tl.maximum(xx, fx0), 0.0)
                xin = (xx >= 0.0) & (xx < wf)
                xi = tl.minimum(tl.maximum(xx, 0.0), wf - 1.0).to(tl.int32)
                take = live & (wx * wy > 0.0)
                if pad:
                    take = take & xin & yin  # (padded: black outside the image)
                wgt = tl.where(take, wx * wy, 0.0)
                pp = img + (yi * w + xi).to(tl.int64) * 3
                r += wgt * tl.load(pp, mask=take, other=0).to(tl.float32)
                g += wgt * tl.load(pp + 1, mask=take, other=0).to(tl.float32)
                bl += wgt * tl.load(pp + 2, mask=take, other=0).to(tl.float32)
        area = 1.0 / (sx * sy)
        r = r * area
        g = g * area
        bl = bl * area
    if MODE == 3:
        # Nearest: the source pixel under the output pixel's centre (black past the image where the crop pads).
        xx = libdevice.floor(libdevice.fma(ox.to(tl.float32) + 0.5, sx, cx))
        yy = libdevice.floor(libdevice.fma(dy.to(tl.float32) + 0.5, sy, cy))
        take = live
        if pad:
            take = live & (xx >= 0.0) & (xx < wf) & (yy >= 0.0) & (yy < hf)
        xi = tl.minimum(tl.maximum(xx, 0.0), wf - 1.0).to(tl.int32)
        yi = tl.minimum(tl.maximum(yy, 0.0), hf - 1.0).to(tl.int32)
        pp = img + (yi * w + xi).to(tl.int64) * 3
        r = tl.load(pp, mask=take, other=0).to(tl.float32)
        g = tl.load(pp + 1, mask=take, other=0).to(tl.float32)
        bl = tl.load(pp + 2, mask=take, other=0).to(tl.float32)
    nyb = tl.where(
        MODE == 0, ny, 0
    )  # (the bilinear footprint average: bicubic, area and nearest computed above)
    for j in range(0, nyb):
        for i in range(0, nx):
            x = cx + (ox.to(tl.float32) + (i + 0.5) / nx) * sx - 0.5
            y = cy + (dy.to(tl.float32) + (j + 0.5) / ny) * sy - 0.5
            take = live
            if pad:
                take = live & ~((x < -0.5) | (y < -0.5) | (x > wf - 0.5) | (y > hf - 0.5))
            xc = tl.minimum(tl.maximum(x, 0.0), wf - 1)
            yc = tl.minimum(tl.maximum(y, 0.0), hf - 1)
            x0 = xc.to(tl.int32)
            y0 = yc.to(tl.int32)
            x1 = tl.minimum(x0 + 1, w - 1)
            y1 = tl.minimum(y0 + 1, h - 1)
            fx = xc - x0.to(tl.float32)
            fy = yc - y0.to(tl.float32)
            pa = img + (y0 * w + x0).to(tl.int64) * 3
            pb = img + (y0 * w + x1).to(tl.int64) * 3
            pc = img + (y1 * w + x0).to(tl.int64) * 3
            pd = img + (y1 * w + x1).to(tl.int64) * 3
            for k in tl.static_range(3):
                a = tl.load(pa + k, mask=take, other=0).to(tl.float32)
                bb = tl.load(pb + k, mask=take, other=0).to(tl.float32)
                c = tl.load(pc + k, mask=take, other=0).to(tl.float32)
                d = tl.load(pd + k, mask=take, other=0).to(tl.float32)
                v = (a * (1.0 - fx) + bb * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy
                v = tl.where(take, v, 0.0)
                if k == 0:
                    r += v
                elif k == 1:
                    g += v
                else:
                    bl += v
    inv = tl.where(MODE == 0, 1.0 / (nx * ny).to(tl.float32), 1.0)
    plane = (dw * dh).to(tl.int64)
    o = out + b.to(tl.int64) * 3 * plane + offs
    tl.store(o, tl.minimum(tl.maximum(libdevice.rint(r * inv), 0.0), 255.0).to(tl.uint8), mask=live)
    tl.store(
        o + plane,
        tl.minimum(tl.maximum(libdevice.rint(g * inv), 0.0), 255.0).to(tl.uint8),
        mask=live,
    )
    tl.store(
        o + 2 * plane,
        tl.minimum(tl.maximum(libdevice.rint(bl * inv), 0.0), 255.0).to(tl.uint8),
        mask=live,
    )


@triton.jit
def _px_store(o, v, live):
    """Store `v` at `o` in its element type: integers rounded and clamped to their range, floats as they are."""
    if o.dtype.element_ty == tl.uint8:
        tl.store(o, tl.minimum(tl.maximum(libdevice.rint(v), 0.0), 255.0).to(tl.uint8), mask=live)
    elif o.dtype.element_ty == tl.uint16:
        tl.store(
            o, tl.minimum(tl.maximum(libdevice.rint(v), 0.0), 65535.0).to(tl.uint16), mask=live
        )
    else:
        tl.store(o, v.to(o.dtype.element_ty), mask=live)


@triton.jit
def image_crop_resize_px(staging, d64, d32, df, out, dw, dh, MODE, C, BLOCK: tl.constexpr):
    """Crop and resize, as image_crop_resize, for any sample layout.

    C interleaved channels of staging's element type (uint8, uint16, float32) -> planar [B, C, dh, dw] of the same
    type. One program per (item, pixel block, channel); the four modes compute what image_crop_resize computes,
    channel by channel. Descriptor offsets are in bytes."""
    b = tl.program_id(0)
    k = tl.program_id(2)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < dw * dh
    dy = offs // dw
    dx = offs % dw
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
    nx = tl.minimum(4, tl.maximum(1, tl.ceil(sx).to(tl.int32)))
    ny = tl.minimum(4, tl.maximum(1, tl.ceil(sy).to(tl.int32)))
    ox = tl.where((flip & 1) != 0, dw - 1 - dx, dx)
    pad = (flip & 2) != 0
    img = staging + base + k
    acc = tl.zeros([BLOCK], tl.float32)
    wf = w.to(tl.float32)
    hf = h.to(tl.float32)
    if MODE == 1:
        fsx = tl.maximum(sx, 1.0)
        fsy = tl.maximum(sy, 1.0)
        ntx = tl.minimum(tl.ceil(4.0 * fsx).to(tl.int32), 24)
        nty = tl.minimum(tl.ceil(4.0 * fsy).to(tl.int32), 24)
        ccx = cx + (ox.to(tl.float32) + 0.5) * sx
        ccy = cy + (dy.to(tl.float32) + 0.5) * sy
        bx0 = tl.maximum(libdevice.floor(ccx - 2.0 * fsx + 0.5), 0.0)
        by0 = tl.maximum(libdevice.floor(ccy - 2.0 * fsy + 0.5), 0.0)
        bx1 = tl.minimum(libdevice.floor(ccx + 2.0 * fsx + 0.5), wf)
        by1 = tl.minimum(libdevice.floor(ccy + 2.0 * fsy + 0.5), hf)
        inside = live
        if pad:
            inside = live & (ccx >= 0.0) & (ccy >= 0.0) & (ccx <= wf) & (ccy <= hf)
        sumx = tl.zeros([BLOCK], tl.float32)
        for i in range(0, ntx):
            xx = bx0 + i
            sumx += tl.where(xx < bx1, _cubic((xx - ccx + 0.5) / fsx), 0.0)
        sumy = tl.zeros([BLOCK], tl.float32)
        for j in range(0, nty):
            yy = by0 + j
            wy = tl.where(yy < by1, _cubic((yy - ccy + 0.5) / fsy), 0.0)
            sumy += wy
            for i in range(0, ntx):
                xx = bx0 + i
                wgt = wy * tl.where(xx < bx1, _cubic((xx - ccx + 0.5) / fsx), 0.0)
                take = inside & (xx < bx1) & (yy < by1)
                pp = img + (yy.to(tl.int32) * w + xx.to(tl.int32)).to(tl.int64) * C
                acc += wgt * tl.load(pp, mask=take, other=0).to(tl.float32)
        acc = acc * tl.where(inside, 1.0 / tl.maximum(sumx * sumy, 1e-12), 0.0)
    if MODE == 2:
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
            yi = tl.minimum(tl.maximum(yy, 0.0), hf - 1.0).to(tl.int32)
            for i in range(0, ntx):
                xx = ax0 + i
                wx = tl.maximum(tl.minimum(xx + 1.0, fx0 + sx) - tl.maximum(xx, fx0), 0.0)
                xin = (xx >= 0.0) & (xx < wf)
                xi = tl.minimum(tl.maximum(xx, 0.0), wf - 1.0).to(tl.int32)
                take = live & (wx * wy > 0.0)
                if pad:
                    take = take & xin & yin
                wgt = tl.where(take, wx * wy, 0.0)
                pp = img + (yi * w + xi).to(tl.int64) * C
                acc += wgt * tl.load(pp, mask=take, other=0).to(tl.float32)
        acc = acc * (1.0 / (sx * sy))
    if MODE == 3:
        xx = libdevice.floor(libdevice.fma(ox.to(tl.float32) + 0.5, sx, cx))
        yy = libdevice.floor(libdevice.fma(dy.to(tl.float32) + 0.5, sy, cy))
        take = live
        if pad:
            take = live & (xx >= 0.0) & (xx < wf) & (yy >= 0.0) & (yy < hf)
        xi = tl.minimum(tl.maximum(xx, 0.0), wf - 1.0).to(tl.int32)
        yi = tl.minimum(tl.maximum(yy, 0.0), hf - 1.0).to(tl.int32)
        acc = tl.load(img + (yi * w + xi).to(tl.int64) * C, mask=take, other=0).to(tl.float32)
    nyb = tl.where(MODE == 0, ny, 0)
    for j in range(0, nyb):
        for i in range(0, nx):
            x = cx + (ox.to(tl.float32) + (i + 0.5) / nx) * sx - 0.5
            y = cy + (dy.to(tl.float32) + (j + 0.5) / ny) * sy - 0.5
            take = live
            if pad:
                take = live & ~((x < -0.5) | (y < -0.5) | (x > wf - 0.5) | (y > hf - 0.5))
            xc = tl.minimum(tl.maximum(x, 0.0), wf - 1)
            yc = tl.minimum(tl.maximum(y, 0.0), hf - 1)
            x0 = xc.to(tl.int32)
            y0 = yc.to(tl.int32)
            x1 = tl.minimum(x0 + 1, w - 1)
            y1 = tl.minimum(y0 + 1, h - 1)
            fx = xc - x0.to(tl.float32)
            fy = yc - y0.to(tl.float32)
            a = tl.load(img + (y0 * w + x0).to(tl.int64) * C, mask=take, other=0).to(tl.float32)
            bb = tl.load(img + (y0 * w + x1).to(tl.int64) * C, mask=take, other=0).to(tl.float32)
            c = tl.load(img + (y1 * w + x0).to(tl.int64) * C, mask=take, other=0).to(tl.float32)
            d = tl.load(img + (y1 * w + x1).to(tl.int64) * C, mask=take, other=0).to(tl.float32)
            v = (a * (1.0 - fx) + bb * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy
            acc += tl.where(take, v, 0.0)
    acc = acc * tl.where(MODE == 0, 1.0 / (nx * ny).to(tl.float32), 1.0)
    plane = (dw * dh).to(tl.int64)
    _px_store(out + (b.to(tl.int64) * C + k) * plane + offs, acc, live)


@triton.jit
def pixel_normalize(x, out, mean, istd, C, HW, SCALE, BLOCK: tl.constexpr):
    """`Normalize` for image layouts other than 8-bit RGB.

    out = (x * SCALE - mean[c]) * istd[c], float32, for x [B, C, H, W] of uint8, uint16 or float32 (SCALE: 1 / the
    dtype's maximum, or 1 for floats). One program per (item and channel, pixel block)."""
    bc = tl.program_id(0)
    c = bc % C
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < HW
    at = bc.to(tl.int64) * HW + offs
    v = tl.load(x + at, mask=live, other=0).to(tl.float32)
    m = tl.load(mean + c)
    s = tl.load(istd + c)
    tl.store(out + at, (v * SCALE - m) * s, mask=live)

"""Decoded video frames -> RGB uint8 (the Triton port of forebay-gpu's nv12_to_rgb.cu).

Launched
from Rust by the NVDEC / CPU decoders and the video pool. One kernel for every former variant:
MODE 0 NV12 (pitched luma + interleaved chroma at half resolution), MODE 1 planar 4:4:4 (Y, U, V
planes); the source rectangle (rx, ry, rw, rh) in display pixels (the whole frame for a plain
resize; may extend past the frame: edge pixels repeat, or `pad` (0xRRGGBB, >= 0) fills outside);
bilinear at pixel centres (align_corners false), chroma at its own resolution; BT.601 / 709 /
2020 matrix from the colour parameters, `gbr` (4:4:4 only) for identity-matrix G, B, R planes;
planar [3, dh, dw] or packed [dh, dw, 3] output, where pixel (dx, dy) is stored at index
`at + dx * by_x + dy * by_y` of its plane, which turns the frame."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _sample(p, pitch, w, h, stride, comp, x, y, m):
    x = tl.minimum(tl.maximum(x, 0.0), (w - 1).to(tl.float32))
    y = tl.minimum(tl.maximum(y, 0.0), (h - 1).to(tl.float32))
    x0 = x.to(tl.int32)
    y0 = y.to(tl.int32)
    x1 = tl.minimum(x0 + 1, w - 1)
    y1 = tl.minimum(y0 + 1, h - 1)
    fx = x - x0.to(tl.float32)
    fy = y - y0.to(tl.float32)
    a = tl.load(p + y0.to(tl.int64) * pitch + x0 * stride + comp, mask=m, other=0).to(tl.float32)
    b = tl.load(p + y0.to(tl.int64) * pitch + x1 * stride + comp, mask=m, other=0).to(tl.float32)
    c = tl.load(p + y1.to(tl.int64) * pitch + x0 * stride + comp, mask=m, other=0).to(tl.float32)
    d = tl.load(p + y1.to(tl.int64) * pitch + x1 * stride + comp, mask=m, other=0).to(tl.float32)
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy


@triton.jit
def _u8(v):
    return tl.minimum(tl.maximum(libdevice.rint(v), 0.0), 255.0).to(tl.uint8)


@triton.jit
def color_convert(
    luma,
    chroma,
    pv,
    pitch,
    sw,
    sh,
    out,
    dw,
    dh,
    planar,
    y_off,
    y_scale,
    c_scale,
    r_cr,
    g_cb,
    g_cr,
    b_cb,
    gbr,
    pad,
    rx,
    ry,
    rw,
    rh,
    at,
    by_x,
    by_y,
    MODE,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < dw * dh
    dy = offs // dw
    dx = offs % dw
    sx = rx + (dx.to(tl.float32) + 0.5) * rw / dw.to(tl.float32) - 0.5
    sy = ry + (dy.to(tl.float32) + 0.5) * rh / dh.to(tl.float32) - 0.5
    if MODE == 0:
        Y = _sample(luma, pitch, sw, sh, 1, 0, sx, sy, live)
        cw = (sw + 1) // 2
        ch = (sh + 1) // 2
        cx = (sx + 0.5) * 0.5 - 0.5
        cy = (sy + 0.5) * 0.5 - 0.5
        U = _sample(chroma, pitch, cw, ch, 2, 0, cx, cy, live)
        V = _sample(chroma, pitch, cw, ch, 2, 1, cx, cy, live)
    else:
        Y = _sample(luma, pitch, sw, sh, 1, 0, sx, sy, live)
        U = _sample(chroma, pitch, sw, sh, 1, 0, sx, sy, live)
        V = _sample(pv, pitch, sw, sh, 1, 0, sx, sy, live)
    yy = (Y - y_off) * y_scale
    u = (U - 128.0) * c_scale
    v = (V - 128.0) * c_scale
    r = _u8(yy + r_cr * v)
    g = _u8(yy + g_cb * u + g_cr * v)
    b = _u8(yy + b_cb * u)
    if MODE == 1:
        if gbr != 0:
            r = _u8(V)
            g = _u8(Y)
            b = _u8(U)
    if pad >= 0:
        outside = (
            (sx < -0.5)
            | (sy < -0.5)
            | (sx > sw.to(tl.float32) - 0.5)
            | (sy > sh.to(tl.float32) - 0.5)
        )
        r = tl.where(outside, ((pad >> 16) & 255).to(tl.uint8), r)
        g = tl.where(outside, ((pad >> 8) & 255).to(tl.uint8), g)
        b = tl.where(outside, (pad & 255).to(tl.uint8), b)
    i = (at + dx * by_x + dy * by_y).to(tl.int64)
    if planar != 0:
        plane = (dw * dh).to(tl.int64)
        tl.store(out + i, r, mask=live)
        tl.store(out + plane + i, g, mask=live)
        tl.store(out + 2 * plane + i, b, mask=live)
    else:
        tl.store(out + 3 * i, r, mask=live)
        tl.store(out + 3 * i + 1, g, mask=live)
        tl.store(out + 3 * i + 2, b, mask=live)

"""JPEG planes (nvJPEG NVJPEG_OUTPUT_YUV: Y, Cb, Cr at their sampled sizes) -> interleaved RGB.

With libjpeg-turbo's default arithmetic (the Triton port of forebay-gpu's jpeg_ycc.cu): jdsample.c's
upsamplers (h2v1 / h2v2 / h1v2 fancy, replication otherwise, fullsize for 4:4:4) and jdcolor.c's
integer YCbCr -> RGB. Every layout then differs from the CPU decoder only by nvJPEG's IDCT."""

import triton
import triton.language as tl


@triton.jit
def _chroma(p, cp, cw, ch, hs, vs, x, y, m):
    if (hs == 1) & (vs == 1):
        v = tl.load(p + y.to(tl.int64) * cp + x, mask=m, other=0).to(tl.int32)
    elif (hs == 2) & (vs == 2) & (cw > 2):
        r = y >> 1
        r1 = tl.where((y & 1) != 0, tl.minimum(r + 1, ch - 1), tl.maximum(r - 1, 0))
        c = x >> 1
        a = p + r.to(tl.int64) * cp
        bb = p + r1.to(tl.int64) * cp
        t = tl.load(a + c, mask=m, other=0).to(tl.int32) * 3 + tl.load(bb + c, mask=m, other=0).to(
            tl.int32
        )
        cl = tl.maximum(c - 1, 0)
        cr = tl.minimum(c + 1, cw - 1)
        lft = tl.load(a + cl, mask=m, other=0).to(tl.int32) * 3 + tl.load(
            bb + cl, mask=m, other=0
        ).to(tl.int32)
        rgt = tl.load(a + cr, mask=m, other=0).to(tl.int32) * 3 + tl.load(
            bb + cr, mask=m, other=0
        ).to(tl.int32)
        even = (x & 1) == 0
        v_even = tl.where(c == 0, (t * 4 + 8) >> 4, (t * 3 + lft + 8) >> 4)
        v_odd = tl.where(c == cw - 1, (t * 4 + 7) >> 4, (t * 3 + rgt + 7) >> 4)
        v = tl.where(even, v_even, v_odd)
    elif (hs == 2) & (vs == 1) & (cw > 2):
        a = p + y.to(tl.int64) * cp
        c = x >> 1
        cv = tl.load(a + c, mask=m, other=0).to(tl.int32)
        lv = tl.load(a + tl.maximum(c - 1, 0), mask=m, other=0).to(tl.int32)
        rv = tl.load(a + tl.minimum(c + 1, cw - 1), mask=m, other=0).to(tl.int32)
        even = (x & 1) == 0
        v = tl.where(
            even,
            tl.where(c == 0, cv, (cv * 3 + lv + 1) >> 2),
            tl.where(c == cw - 1, cv, (cv * 3 + rv + 2) >> 2),
        )
    elif (hs == 1) & (vs == 2):
        r = y >> 1
        r1 = tl.where((y & 1) != 0, tl.minimum(r + 1, ch - 1), tl.maximum(r - 1, 0))
        t = tl.load(p + r.to(tl.int64) * cp + x, mask=m, other=0).to(tl.int32) * 3 + tl.load(
            p + r1.to(tl.int64) * cp + x, mask=m, other=0
        ).to(tl.int32)
        v = (t + tl.where((y & 1) != 0, 2, 1)) >> 2
    else:
        v = tl.load(
            p + tl.minimum(y // vs, ch - 1).to(tl.int64) * cp + tl.minimum(x // hs, cw - 1),
            mask=m,
            other=0,
        ).to(tl.int32)
    return v


@triton.jit
def _ycc_store(py, yp, pcb, pcr, cp, cw, ch, hs, vs, gray, out, w, offs, m):
    """Pixels `offs` (masked by m) of a w-wide image: its planes -> interleaved RGB at out."""
    y = offs // w
    x = offs % w
    Y = tl.load(py + y.to(tl.int64) * yp + x, mask=m, other=0).to(tl.int32)
    o = out + offs.to(tl.int64) * 3
    if gray != 0:
        g8 = Y.to(tl.uint8)
        tl.store(o, g8, mask=m)
        tl.store(o + 1, g8, mask=m)
        tl.store(o + 2, g8, mask=m)
    else:
        cb = _chroma(pcb, cp, cw, ch, hs, vs, x, y, m) - 128
        cr = _chroma(pcr, cp, cw, ch, hs, vs, x, y, m) - 128
        # jdcolor.c: SCALEBITS 16, FIX(x) = x * 65536 + 0.5, ONE_HALF = 32768, arithmetic shifts.
        r = Y + ((91881 * cr + 32768) >> 16)
        g = Y + ((-22554 * cb + 32768 - 46802 * cr) >> 16)
        b = Y + ((116130 * cb + 32768) >> 16)
        tl.store(o, tl.minimum(tl.maximum(r, 0), 255).to(tl.uint8), mask=m)
        tl.store(o + 1, tl.minimum(tl.maximum(g, 0), 255).to(tl.uint8), mask=m)
        tl.store(o + 2, tl.minimum(tl.maximum(b, 0), 255).to(tl.uint8), mask=m)


@triton.jit
def jpeg_ycc_to_rgb(py, yp, pcb, pcr, cp, cw, ch, hs, vs, gray, out, w, h, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    _ycc_store(py, yp, pcb, pcr, cp, cw, ch, hs, vs, gray, out, w, offs, offs < w * h)


@triton.jit
def jpeg_ycc_to_rgb_batch(t64, t32, BLOCK: tl.constexpr):
    """jpeg_ycc_to_rgb for many images in one launch (the batched JPEG workers' chunks).

    Grid (images,
    ceil(largest image's pixels / BLOCK)). Table row i: t64[4i:4i+4] = Y, Cb, Cr, output addresses; t32[8i:8i+7]
    = w, h, cw, ch, hs, vs, grey (Y pitch w, chroma pitch cw)."""
    i = tl.program_id(0)
    py = tl.load(t64 + i * 4).to(tl.pointer_type(tl.uint8))
    pcb = tl.load(t64 + i * 4 + 1).to(tl.pointer_type(tl.uint8))
    pcr = tl.load(t64 + i * 4 + 2).to(tl.pointer_type(tl.uint8))
    out = tl.load(t64 + i * 4 + 3).to(tl.pointer_type(tl.uint8))
    w = tl.load(t32 + i * 8)
    h = tl.load(t32 + i * 8 + 1)
    cw = tl.load(t32 + i * 8 + 2)
    ch = tl.load(t32 + i * 8 + 3)
    hs = tl.load(t32 + i * 8 + 4)
    vs = tl.load(t32 + i * 8 + 5)
    gray = tl.load(t32 + i * 8 + 6)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    _ycc_store(py, w, pcb, pcr, cw, cw, ch, hs, vs, gray, out, w, offs, offs < w * h)

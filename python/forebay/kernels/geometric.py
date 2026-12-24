"""The geometric targets' kernel (forebay.geometric.apply on CUDA).

geometric_warp: x [B, C, H, W] (any strides, uint8 / float / half) resampled through the batch's
maps (forebay.kernels.sampling, as the images of the augment kernels): bilinear with zero padding,
or nearest (the pixel under the sample point, as the image decoder's nearest resize); vector fields
through the forward linear map; pixels outside the pre-affine image take the fill; uint8 rounds half
to even and clamps."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

# The switches are defined once, in Rust (forebay_plan::augment::WarpFlag).
from forebay._forebay import WarpFlag
from forebay.kernels.sampling import bilinear, mapped, nearest, within

F_NEAREST = tl.constexpr(int(WarpFlag.Nearest))
F_VECTOR = tl.constexpr(int(WarpFlag.Vector))
F_AFFINE = tl.constexpr(int(WarpFlag.Affine))


@triton.jit
def geometric_warp(
    src,
    dst,
    prm,
    n_c,
    H,
    W,
    ch,
    cw,
    s_b,
    s_c,
    s_h,
    s_w,
    d_b,
    d_c,
    d_h,
    d_w,
    FLAGS,
    n_between,
    BLOCK: tl.constexpr,
):
    """Resample src [B, C, H, W] into dst [B, C, ch, cw] (element strides).

    Src and dst of one dtype, the
    variant; through each image's 19 + 6 n_between float32 parameters."""
    NEAREST = (FLAGS & F_NEAREST) != 0
    VECTOR = (FLAGS & F_VECTOR) != 0
    AFFINE = (FLAGS & F_AFFINE) != 0
    OUT_U8: tl.constexpr = dst.dtype.element_ty == tl.uint8
    b = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < ch * cw
    oy = (offs // cw).to(tl.float32) + 0.5
    ox = (offs % cw).to(tl.float32) + 0.5
    # Per-sample parameters: inv (6), affine_inv (6), L (4), fill (3), then the maps to the images
    # between RandAugment's layers (6 each).
    p = prm + b * (19 + 6 * n_between)
    sx, sy = mapped(p, ox, oy)
    inside = live
    if AFFINE:
        qx, qy = mapped(p + 6, ox, oy)
        inside = within(qx, qy, cw, ch)
        for j in range(0, n_between):
            ex, ey = mapped(p + 19 + 6 * j, ox, oy)
            inside = inside & within(ex, ey, cw, ch)
    oyi = offs // cw
    oxi = offs % cw
    base = src + b * s_b
    v0 = tl.zeros([BLOCK], tl.float32)
    v1 = tl.zeros([BLOCK], tl.float32)
    for c in range(0, n_c):
        # (the switch is a runtime flag)
        if NEAREST:
            v = nearest(base + c * s_c, sx, sy, W, H, s_w, s_h, live)
        else:
            v = bilinear(base + c * s_c, sx, sy, W, H, s_w, s_h, live)
        # The vector is kept until both components are sampled.
        if VECTOR and c < 2:
            if c == 0:
                v0 = v
            else:
                v1 = v
        else:
            # Other channels (a vector field's validity): sampled and filled as is.
            if AFFINE:
                v = tl.where(inside, v, tl.load(p + 16 + tl.minimum(c, 2)))
            out = dst + b * d_b + c * d_c + oyi * d_h + oxi * d_w
            if OUT_U8:
                tl.store(
                    out,
                    tl.minimum(tl.maximum(libdevice.rint(v), 0.0), 255.0).to(tl.uint8),
                    mask=live,
                )
            else:
                tl.store(out, v.to(dst.dtype.element_ty), mask=live)
    if VECTOR:
        l00 = tl.load(p + 12)
        l01 = tl.load(p + 13)
        l10 = tl.load(p + 14)
        l11 = tl.load(p + 15)
        r0 = l00 * v0 + l01 * v1
        r1 = l10 * v0 + l11 * v1
        if AFFINE:
            r0 = tl.where(inside, r0, 0.0)
            r1 = tl.where(inside, r1, 0.0)
        out = dst + b * d_b + oyi * d_h + oxi * d_w
        tl.store(out, r0.to(dst.dtype.element_ty), mask=live)
        tl.store(out + d_c, r1.to(dst.dtype.element_ty), mask=live)


@triton.jit
def _fwd_rows(f, px, py):
    """The forward maps f (float32 [3, 3] per engine) of points, in torch's float32 op order."""
    ox = libdevice.add_rn(
        libdevice.add_rn(
            libdevice.mul_rn(tl.load(f + 0), px), libdevice.mul_rn(tl.load(f + 1), py)
        ),
        tl.load(f + 2),
    )
    oy = libdevice.add_rn(
        libdevice.add_rn(
            libdevice.mul_rn(tl.load(f + 3), px), libdevice.mul_rn(tl.load(f + 4), py)
        ),
        tl.load(f + 5),
    )
    return ox, oy


@triton.jit
def geometric_points(src, dst, fwd, flip, perm, per_sample, K, D, n_rows, BLOCK: tl.constexpr):
    """Point targets: rows [n_rows, D] float32 (x, y, then copied extras).

    Per_sample rows a sample,
    K points per row group; a flipped sample's point k is its point perm[k] (HFlip's pairs)."""
    r = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    live = r < n_rows
    # Dead lanes read sample 0's map: _fwd_rows loads unmasked.
    b = tl.where(live, r // per_sample, 0)
    k = r % K
    fl = tl.load(flip + b, mask=live, other=0)
    sr = r - k + tl.where(fl != 0, tl.load(perm + k, mask=live, other=0).to(tl.int64), k)
    px = tl.load(src + sr * D, mask=live, other=0.0)
    py = tl.load(src + sr * D + 1, mask=live, other=0.0)
    ox, oy = _fwd_rows(fwd + b * 9, px, py)
    tl.store(dst + r * D, ox, mask=live)
    tl.store(dst + r * D + 1, oy, mask=live)
    for c in range(2, D):
        tl.store(dst + r * D + c, tl.load(src + sr * D + c, mask=live, other=0.0), mask=live)


@triton.jit
def geometric_boxes(src, dst, fwd, per_sample, D, n_rows, BLOCK: tl.constexpr):
    """Box targets: rows [n_rows, D] float32 (x0, y0, x1, y1, then copied extras).

    Each output is the box enclosing the four mapped corners; padding (a box of zeros) stays
    zeros."""
    r = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    live = r < n_rows
    # Dead lanes read sample 0's map: _fwd_rows loads unmasked.
    f = fwd + tl.where(live, r // per_sample, 0) * 9
    q = src + r * D
    x0 = tl.load(q, mask=live, other=0.0)
    y0 = tl.load(q + 1, mask=live, other=0.0)
    x1 = tl.load(q + 2, mask=live, other=0.0)
    y1 = tl.load(q + 3, mask=live, other=0.0)
    ax, ay = _fwd_rows(f, x0, y0)
    bx, by = _fwd_rows(f, x1, y0)
    cx, cy = _fwd_rows(f, x0, y1)
    dx, dy = _fwd_rows(f, x1, y1)
    # Padding (a box of zeros) stays zeros.
    pad = (x0 == 0.0) & (y0 == 0.0) & (x1 == 0.0) & (y1 == 0.0)
    left = tl.minimum(tl.minimum(ax, bx), tl.minimum(cx, dx))
    top = tl.minimum(tl.minimum(ay, by), tl.minimum(cy, dy))
    right = tl.maximum(tl.maximum(ax, bx), tl.maximum(cx, dx))
    bottom = tl.maximum(tl.maximum(ay, by), tl.maximum(cy, dy))
    o = dst + r * D
    tl.store(o, tl.where(pad, 0.0, left), mask=live)
    tl.store(o + 1, tl.where(pad, 0.0, top), mask=live)
    tl.store(o + 2, tl.where(pad, 0.0, right), mask=live)
    tl.store(o + 3, tl.where(pad, 0.0, bottom), mask=live)
    for c in range(4, D):
        tl.store(o + c, tl.load(q + c, mask=live, other=0.0), mask=live)


@triton.jit
def geometric_intrinsics(src, dst, m, B, BLOCK: tl.constexpr):
    """Camera matrices [B, 3, 3] (the variant's dtype): K' = M K in float64.

    M (float64 [B, 3, 3]) the
    forward map between OpenCV's pixel-centre convention and forebay's (built by the executor)."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < B * 9
    b = (i // 9).to(tl.int64)
    e = i % 9
    row = e // 3
    col = e % 3
    acc = tl.zeros([BLOCK], tl.float64)
    for j in range(0, 3):
        mv = tl.load(m + b * 9 + row * 3 + j, mask=live, other=0.0)
        kv = tl.load(src + b * 9 + j * 3 + col, mask=live, other=0.0).to(tl.float64)
        acc += mv * kv
    tl.store(dst + b * 9 + e, acc.to(dst.dtype.element_ty), mask=live)

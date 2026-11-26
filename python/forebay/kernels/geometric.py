"""The geometric targets' kernel (forebay.geometric.apply on CUDA). geometric_warp: x [B, C, H, W]
(any strides, uint8 / float / half) resampled through the batch's maps exactly as the grid_sample
reference (forebay.geometric.apply_reference): the grid in float64 normalised to float32,
grid_sample's unnormalisation (align_corners False), bilinear with zero padding (corner weights in
PyTorch's order) or nearest (round half to even); vector fields through the forward linear map;
pixels outside the pre-affine image take the fill; uint8 rounds half to even and clamps."""
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def geometric_warp(src, dst, prm, n_c, H, W, ch, cw,
                s_b, s_c, s_h, s_w, d_b, d_c, d_h, d_w,
                NEAREST: tl.constexpr, VECTOR: tl.constexpr, AFFINE: tl.constexpr, OUT_U8: tl.constexpr,
                BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < ch * cw
    oy = (offs // cw).to(tl.float64) + 0.5
    ox = (offs % cw).to(tl.float64) + 0.5
    # Per-sample parameters (float64): inv (6), affine_inv (6), L (4), fill (3).
    p = prm + b * 19
    sx = tl.load(p + 0) * ox + tl.load(p + 1) * oy + tl.load(p + 2)
    sy = tl.load(p + 3) * ox + tl.load(p + 4) * oy + tl.load(p + 5)
    gx = (sx / W * 2 - 1).to(tl.float32)
    gy = (sy / H * 2 - 1).to(tl.float32)
    ix = ((gx + 1.0) * W - 1.0) / 2.0
    iy = ((gy + 1.0) * H - 1.0) / 2.0
    inside = live
    if AFFINE:
        qx = tl.load(p + 6) * ox + tl.load(p + 7) * oy + tl.load(p + 8)
        qy = tl.load(p + 9) * ox + tl.load(p + 10) * oy + tl.load(p + 11)
        inside = (qx >= 0) & (qx < cw) & (qy >= 0) & (qy < ch)
    oyi = offs // cw
    oxi = offs % cw
    base = src + b * s_b
    if NEAREST:
        nx = libdevice.rint(ix).to(tl.int32)
        ny = libdevice.rint(iy).to(tl.int32)
        ok = live & (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
    else:
        x0f = tl.floor(ix)
        y0f = tl.floor(iy)
        x0 = x0f.to(tl.int32)
        y0 = y0f.to(tl.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        x1f = x0f + 1.0
        y1f = y0f + 1.0
        w_nw = (x1f - ix) * (y1f - iy)
        w_ne = (ix - x0f) * (y1f - iy)
        w_sw = (x1f - ix) * (iy - y0f)
        w_se = (ix - x0f) * (iy - y0f)
        in_x0 = (x0 >= 0) & (x0 < W)
        in_x1 = (x1 >= 0) & (x1 < W)
        in_y0 = (y0 >= 0) & (y0 < H)
        in_y1 = (y1 >= 0) & (y1 < H)
    v0 = tl.zeros([BLOCK], tl.float32)
    v1 = tl.zeros([BLOCK], tl.float32)
    for c in range(0, n_c):
        cb = base + c * s_c
        if NEAREST:
            v = tl.load(cb + ny * s_h + nx * s_w, mask=ok, other=0).to(tl.float32)
        else:
            v = tl.zeros([BLOCK], tl.float32)
            m = live & in_y0 & in_x0
            v += tl.where(m, tl.load(cb + y0 * s_h + x0 * s_w, mask=m, other=0).to(tl.float32) * w_nw, 0.0)
            m = live & in_y0 & in_x1
            v += tl.where(m, tl.load(cb + y0 * s_h + x1 * s_w, mask=m, other=0).to(tl.float32) * w_ne, 0.0)
            m = live & in_y1 & in_x0
            v += tl.where(m, tl.load(cb + y1 * s_h + x0 * s_w, mask=m, other=0).to(tl.float32) * w_sw, 0.0)
            m = live & in_y1 & in_x1
            v += tl.where(m, tl.load(cb + y1 * s_h + x1 * s_w, mask=m, other=0).to(tl.float32) * w_se, 0.0)
        if VECTOR and c < 2:  # (the vector: kept until both components are sampled)
            if c == 0:
                v0 = v
            else:
                v1 = v
        else:  # (other channels, e.g. a vector field's validity: sampled and filled as is)
            if AFFINE:
                v = tl.where(inside, v, tl.load(p + 16 + tl.minimum(c, 2)).to(tl.float32))
            out = dst + b * d_b + c * d_c + oyi * d_h + oxi * d_w
            if OUT_U8:
                tl.store(out, tl.minimum(tl.maximum(libdevice.rint(v), 0.0), 255.0).to(tl.uint8), mask=live)
            else:
                tl.store(out, v.to(dst.dtype.element_ty), mask=live)
    if VECTOR:
        l00 = tl.load(p + 12).to(tl.float32)
        l01 = tl.load(p + 13).to(tl.float32)
        l10 = tl.load(p + 14).to(tl.float32)
        l11 = tl.load(p + 15).to(tl.float32)
        r0 = l00 * v0 + l01 * v1
        r1 = l10 * v0 + l11 * v1
        if AFFINE:
            r0 = tl.where(inside, r0, 0.0)
            r1 = tl.where(inside, r1, 0.0)
        out = dst + b * d_b + oyi * d_h + oxi * d_w
        tl.store(out, r0.to(dst.dtype.element_ty), mask=live)
        tl.store(out + d_c, r1.to(dst.dtype.element_ty), mask=live)

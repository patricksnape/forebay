"""Fused GPU kernels for the geometric targets and occlusion (Triton), so the augment stages make
one launch per target instead of ~a dozen torch ops (grid build, grid_sample, vector transform,
fill, rounding) and one slice assignment per occlusion box.

warp(x, role, pr, H, W): x [B, C, H, W] (any strides, uint8 / float / half) resampled through
pr's maps exactly as forebay.geometric.apply's grid_sample path (the reference): the grid in float64
normalised to float32, grid_sample's unnormalisation (align_corners False), bilinear with zero
padding (corner weights in PyTorch's order) or nearest (round half to even); vector fields through
the forward linear map; pixels outside the pre-affine image take the fill; uint8 rounds half to
even and clamps. Results match the reference to float32 rounding (FMA contraction can differ:
<= 1 level on uint8)."""
from __future__ import annotations

import numpy as np

_K = None


def _kernels():
    global _K
    if _K is not None:
        return _K
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def warp_kernel(src, dst, prm, n_c, H, W, ch, cw,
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

    @triton.jit
    def boxes_kernel(img, mean, boxes, m_boxes, C, H, W, s_b, s_c, s_h, s_w, BLOCK: tl.constexpr):
        """Fill each image's boxes ([B, m, 4] y0, x0, h, w; h 0: none) with its mean colour."""
        b = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        live = offs < H * W
        y = offs // W
        x = offs % W
        hit = tl.zeros([BLOCK], tl.int1)
        for t in range(0, m_boxes):
            q = boxes + (b * m_boxes + t) * 4
            y0 = tl.load(q)
            x0 = tl.load(q + 1)
            h = tl.load(q + 2)
            w = tl.load(q + 3)
            hit = hit | ((h > 0) & (y >= y0) & (y < y0 + h) & (x >= x0) & (x < x0 + w))
        m = live & hit
        for c in range(0, C):
            mc = tl.load(mean + b * C + c)
            tl.store(img + b * s_b + c * s_c + y * s_h + x * s_w, mc.to(img.dtype.element_ty), mask=m)

    @triton.jit
    def mix_kernel(x, out, lam, cut, box, B, CT, H, W, s_b, s_c, s_h, s_w, o_b, o_c, o_h, o_w,
                   BLOCK: tl.constexpr):
        """timm Mixup / CutMix with partner B - 1 - i: mixed samples x lam + partner (1 - lam);
        CutMix samples take the partner inside their box (yl, yh, xl, xh). CT: channels x frames."""
        b = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        live = offs < H * W
        yy = offs // W
        xx = offs % W
        lb = tl.load(lam + b)
        cb = tl.load(cut + b) != 0
        yl = tl.load(box + b * 4)
        yh = tl.load(box + b * 4 + 1)
        xl = tl.load(box + b * 4 + 2)
        xh = tl.load(box + b * 4 + 3)
        inbox = cb & (yy >= yl) & (yy < yh) & (xx >= xl) & (xx < xh)
        pb = B - 1 - b
        for c in range(0, CT):
            v = tl.load(x + b * s_b + c * s_c + yy * s_h + xx * s_w, mask=live, other=0.0).to(tl.float32)
            sv = tl.load(x + pb * s_b + c * s_c + yy * s_h + xx * s_w, mask=live, other=0.0).to(tl.float32)
            r = tl.where(inbox, sv, tl.where(cb, v, v * lb + sv * (1.0 - lb)))
            tl.store(out + b * o_b + c * o_c + yy * o_h + xx * o_w, r.to(out.dtype.element_ty), mask=live)

    _K = {"warp": warp_kernel, "boxes": boxes_kernel, "mix": mix_kernel}
    return _K


BLOCK = 512


def params_buffer(pr, n: int, L=None) -> np.ndarray:
    """The per-sample float64 parameters the warp kernel reads: inv, affine_inv (rows 0-1),
    L (2 x 2, vector fields), fill (3)."""
    buf = np.zeros((n, 19))
    buf[:, 0:6] = np.asarray(pr["inv"])[:, :2].reshape(n, 6)
    buf[:, 6:12] = np.asarray(pr["affine_inv"])[:, :2].reshape(n, 6)
    if L is not None:
        buf[:, 12:16] = np.asarray(L, np.float32).reshape(n, 4)  # (float32 as the reference's upload)
    buf[:, 16:19] = np.asarray(pr["fill"], np.float64)[None]
    return buf


def warp(t, role: str, prm, ch: int, cw: int, out, affine: bool):
    """t: [B, C, H, W] view (any strides) -> out: [B, C, ch, cw] view (any strides); prm: the
    params_buffer on the device (fill already scaled for the role and dtype)."""
    import triton

    k = _kernels()["warp"]
    B, C, H, W = t.shape
    grid = (B, triton.cdiv(ch * cw, BLOCK))
    k[grid](t, out, prm, C, H, W, ch, cw, *t.stride(), *out.stride(),
            NEAREST=role == "mask", VECTOR=role == "vector_field", AFFINE=bool(affine),
            OUT_U8=t.dtype.is_floating_point is False and out.dtype.itemsize == 1, BLOCK=BLOCK)
    return out


def fill_boxes(y, boxes, frames: int = 1):
    """y [N, C, H, W] (in place): each image's boxes ([N / frames, m, 4] y0, x0, h, w; h 0: none;
    a clip's frames share its boxes) take the image's mean colour (measured before any box is
    filled, as RAFT's eraser)."""
    import torch
    import triton

    from forebay.geometric import to_device

    if boxes.size == 0 or not (boxes[..., 2] > 0).any():
        return y
    N, C, H, W = y.shape
    mean = y.float().mean(dim=(2, 3)).to(torch.float32).contiguous()
    bx = to_device(np.ascontiguousarray(np.repeat(boxes, frames, 0), np.int64), y.device)
    _kernels()["boxes"][(N, triton.cdiv(H * W, BLOCK))](y, mean, bx, boxes.shape[1], C, H, W, *y.stride(), BLOCK=BLOCK)
    return y


def mix(x, lam, cut, box):
    """timm Mixup / CutMix of x [B, C, H, W] (or clips [B, T, C, H, W], one box per clip) with
    partner B - 1 - i, in one launch: lam [B], cut [B] bool, box [B, 4] (yl, yh, xl, xh), host
    arrays (one packed upload)."""
    import torch
    import triton

    from forebay.geometric import to_device_many

    B, H, W = x.shape[0], x.shape[-2], x.shape[-1]
    xf = x if x.ndim == 4 else x.reshape(B, -1, H, W)
    lam_d, cut_d, box_d = to_device_many([(lam, torch.float32), (cut, torch.int32), (box, torch.int64)], x.device)
    out = torch.empty_like(xf)
    _kernels()["mix"][(B, triton.cdiv(H * W, BLOCK))](xf, out, lam_d, cut_d, box_d, B, xf.shape[1], H, W,
                                                      *xf.stride(), *out.stride(), BLOCK=BLOCK)
    return out.view(x.shape)

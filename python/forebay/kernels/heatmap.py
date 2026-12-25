"""Landmark heatmaps (declared in forebay.heatmap as a forebay.kernel.Kernel, launched from Rust).

Per point a Gaussian
exp(-q / 2), q = d^T S^-1 d, drawn on the full-resolution grid inside the point's window, then
bilinearly downsampled by the output size (PyTorch's F.interpolate, align_corners False).

Each point (pixel-index coordinates after `shift`, clamped to the image) gets sigma across; a
point on a contour (nbr: its previous / next point, -1 none) is stretched along the tangent
through its neighbours to max(sigma, along x their mean spacing), so neighbouring points merge
into a ridge along the curve (along 0: isotropic). The window is radius x sigma per axis of the
ellipse's bounding box; snap (isotropic points): STAR / RwSa's window, [trunc(p - R), trunc(p + R +
1)) with the peak at its middle pixel (sub-pixel position dropped)."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _full_res(X, Y, cx, cy, a, b, c, x0, y0, x1, y1, Wf, Hf, live):
    """The full-resolution heatmap at integer pixels (X, Y).

    Float32, scaled to 255 and back as the
    reference does."""
    ok = (
        live
        & (X >= x0)
        & (X < x1)
        & (Y >= y0)
        & (Y < y1)
        & (X >= 0.0)
        & (X < Wf)
        & (Y >= 0.0)
        & (Y < Hf)
    )
    dx = X - cx
    dy = Y - cy
    q = libdevice.add_rn(
        libdevice.add_rn(
            libdevice.mul_rn(a, libdevice.mul_rn(dx, dx)),
            libdevice.mul_rn(2.0 * b, libdevice.mul_rn(dx, dy)),
        ),
        libdevice.mul_rn(c, libdevice.mul_rn(dy, dy)),
    )
    g = libdevice.exp(-0.5 * q)
    v = libdevice.div_rn(libdevice.mul_rn(255.0, g), 255.0)
    return tl.where(ok, v, 0.0)


@triton.jit
def heatmap_gaussian(
    pts, nbr, out, K, H, W, OH, OW, sigma, radius, along, snap, shift, BLOCK: tl.constexpr
):
    """Write out [N, K, OH, OW] float32 from points [N, K, 2] (contiguous), nbr [K, 2] int32."""
    bk = tl.program_id(0).to(tl.int64)
    k = bk % K
    base = bk - k
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = offs < OH * OW
    oy = (offs // OW).to(tl.float32)
    ox = (offs % OW).to(tl.float32)
    Wf = W.to(tl.float32)
    Hf = H.to(tl.float32)
    cx = tl.minimum(tl.maximum(tl.load(pts + bk * 2) - shift, 0.0), Wf - 1.0)
    cy = tl.minimum(tl.maximum(tl.load(pts + bk * 2 + 1) - shift, 0.0), Hf - 1.0)
    # The tangent through the contour neighbours (one-sided at an open end).
    prv = tl.load(nbr + k * 2)
    nxt = tl.load(nbr + k * 2 + 1)
    pi = tl.where(prv >= 0, prv, k).to(tl.int64)
    ni = tl.where(nxt >= 0, nxt, k).to(tl.int64)
    tx = tl.load(pts + (base + ni) * 2) - tl.load(pts + (base + pi) * 2)
    ty = tl.load(pts + (base + ni) * 2 + 1) - tl.load(pts + (base + pi) * 2 + 1)
    seg = (prv >= 0).to(tl.float32) + (nxt >= 0).to(tl.float32)
    L = libdevice.sqrt(tx * tx + ty * ty)
    aniso = (along > 0.0) & (seg > 0.0) & (L > 1e-6)
    Ls = tl.where(aniso, L, 1.0)
    ux = tl.where(aniso, tx / Ls, 1.0)
    uy = tl.where(aniso, ty / Ls, 0.0)
    st = tl.where(aniso, tl.maximum(sigma, along * L / tl.maximum(seg, 1.0)), sigma)
    it = 1.0 / (st * st)
    inn = 1.0 / (sigma * sigma)
    a = ux * ux * it + uy * uy * inn
    b = ux * uy * (it - inn)
    c = uy * uy * it + ux * ux * inn
    # The window: the ellipse's bounding box at radius sigmas, or the snapped isotropic one.
    ex = radius * libdevice.sqrt(st * st * ux * ux + sigma * sigma * uy * uy)
    ey = radius * libdevice.sqrt(st * st * uy * uy + sigma * sigma * ux * ux)
    sn = (snap != 0) & (~aniso)
    R = radius * sigma
    ulx = libdevice.trunc(cx - R)
    uly = libdevice.trunc(cy - R)
    mid = libdevice.floor((2.0 * R + 1.0) / 2.0)
    gx = tl.where(sn, ulx + mid, cx)
    gy = tl.where(sn, uly + mid, cy)
    wx0 = tl.where(sn, ulx, cx - ex)
    wy0 = tl.where(sn, uly, cy - ey)
    wx1 = tl.where(sn, libdevice.trunc(cx + R + 1.0), cx + ex + 1e-4)
    wy1 = tl.where(sn, libdevice.trunc(cy + R + 1.0), cy + ey + 1e-4)
    # F.interpolate bilinear, align_corners False: source = (d + 0.5) * scale - 0.5, clamped at 0.
    sx = tl.maximum((ox + 0.5) * (Wf / OW.to(tl.float32)) - 0.5, 0.0)
    sy = tl.maximum((oy + 0.5) * (Hf / OH.to(tl.float32)) - 0.5, 0.0)
    x0 = libdevice.floor(sx)
    y0 = libdevice.floor(sy)
    x1 = tl.minimum(x0 + 1.0, Wf - 1.0)
    y1 = tl.minimum(y0 + 1.0, Hf - 1.0)
    lx = sx - x0
    ly = sy - y0
    # (0 but in the window, which few blocks of a map touch.)
    near = live & (x1 >= wx0) & (x0 < wx1) & (y1 >= wy0) & (y0 < wy1)
    r = tl.zeros([BLOCK], tl.float32)
    if tl.max(near.to(tl.int32), axis=0) != 0:
        v00 = _full_res(x0, y0, gx, gy, a, b, c, wx0, wy0, wx1, wy1, Wf, Hf, live)
        v01 = _full_res(x1, y0, gx, gy, a, b, c, wx0, wy0, wx1, wy1, Wf, Hf, live)
        v10 = _full_res(x0, y1, gx, gy, a, b, c, wx0, wy0, wx1, wy1, Wf, Hf, live)
        v11 = _full_res(x1, y1, gx, gy, a, b, c, wx0, wy0, wx1, wy1, Wf, Hf, live)
        top = libdevice.add_rn(libdevice.mul_rn(1.0 - lx, v00), libdevice.mul_rn(lx, v01))
        bot = libdevice.add_rn(libdevice.mul_rn(1.0 - lx, v10), libdevice.mul_rn(lx, v11))
        r = libdevice.add_rn(libdevice.mul_rn(1.0 - ly, top), libdevice.mul_rn(ly, bot))
    tl.store(out + bk * OH * OW + offs, r, mask=live)

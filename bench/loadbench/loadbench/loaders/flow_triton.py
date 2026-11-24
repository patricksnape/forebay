"""RAFT FlowAugmentor semantics on the GPU in three Triton kernels: the same draws (same numpy RNG
call order) and maths as flow.gpu_augment_batched, without materialising full-resolution float
intermediates.

Photometric jitter and the eraser are per-pixel functions of the source frame (given two per-image
means), so they are applied to each bilinear tap of the output crop: bilinear(jitter(src)) at the
crop's sample points equals jitter-then-resample of the whole frame. Only the means need full-frame
passes (contrast: grey mean after the ops before it; eraser fill: colour mean of the jittered frame).
"""
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _hue(r, g, b, h):
    mx = tl.maximum(tl.maximum(r, g), b)
    mn = tl.minimum(tl.minimum(r, g), b)
    d = mx - mn
    s = tl.where(mx > 0, d / tl.maximum(mx, 1e-12), 0.0)
    dd = tl.maximum(d, 1e-12)
    hr = (g - b) / dd
    hr = hr - 6.0 * tl.floor(hr / 6.0)  # Python-style % 6
    hue = tl.where(mx == r, hr, tl.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)) / 6.0
    hue = tl.where(d > 0, hue, 0.0)
    hue = hue + h
    hue = hue - tl.floor(hue)  # % 1.0
    v = mx
    i6 = tl.floor(hue * 6.0)
    f = hue * 6.0 - i6
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i = i6.to(tl.int32) % 6
    i = tl.where(i < 0, i + 6, i)
    ro = tl.where(i == 0, v, tl.where(i == 1, q, tl.where(i == 2, p, tl.where(i == 3, p, tl.where(i == 4, t, v)))))
    go = tl.where(i == 0, t, tl.where(i == 1, v, tl.where(i == 2, v, tl.where(i == 3, q, tl.where(i == 4, p, p)))))
    bo = tl.where(i == 0, p, tl.where(i == 1, p, tl.where(i == 2, t, tl.where(i == 3, v, tl.where(i == 4, v, q)))))
    return ro, go, bo


@triton.jit
def _op(r, g, b, k, pb, pc, ps, ph, cmean):
    if k == 0:
        r = tl.minimum(tl.maximum(r * pb, 0.0), 1.0)
        g = tl.minimum(tl.maximum(g * pb, 0.0), 1.0)
        b = tl.minimum(tl.maximum(b * pb, 0.0), 1.0)
    elif k == 1:
        r = tl.minimum(tl.maximum(pc * r + (1.0 - pc) * cmean, 0.0), 1.0)
        g = tl.minimum(tl.maximum(pc * g + (1.0 - pc) * cmean, 0.0), 1.0)
        b = tl.minimum(tl.maximum(pc * b + (1.0 - pc) * cmean, 0.0), 1.0)
    elif k == 2:
        gr = 0.299 * r + 0.587 * g + 0.114 * b
        r = tl.minimum(tl.maximum(ps * r + (1.0 - ps) * gr, 0.0), 1.0)
        g = tl.minimum(tl.maximum(ps * g + (1.0 - ps) * gr, 0.0), 1.0)
        b = tl.minimum(tl.maximum(ps * b + (1.0 - ps) * gr, 0.0), 1.0)
    else:
        r, g, b = _hue(r, g, b, ph)
    return r, g, b


@triton.jit
def _jitter(r, g, b, n, P, O, cmean, upto: tl.constexpr, stop_at_contrast: tl.constexpr):
    """Apply image n's ops in its order (O[n, 0..3]) to r, g, b in [0, 1]; with stop_at_contrast,
    only the ops before contrast (k == 1)."""
    pb = tl.load(P + n * 4 + 0)
    pc = tl.load(P + n * 4 + 1)
    ps = tl.load(P + n * 4 + 2)
    ph = tl.load(P + n * 4 + 3)
    done = 0
    for st in tl.static_range(upto):
        k = tl.load(O + n * 4 + st)
        if stop_at_contrast:
            if k == 1:
                done = 1
        if done == 0:
            r, g, b = _op(r, g, b, k, pb, pc, ps, ph, cmean)
    return r, g, b


@triton.jit
def _contrast_mean_kernel(X, P, O, Sum, HW, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW
    base = X + n * 3 * HW
    r = tl.load(base + offs, mask=m, other=0).to(tl.float32) / 255.0
    g = tl.load(base + HW + offs, mask=m, other=0).to(tl.float32) / 255.0
    b = tl.load(base + 2 * HW + offs, mask=m, other=0).to(tl.float32) / 255.0
    r, g, b = _jitter(r, g, b, n, P, O, 0.0, 4, True)
    gr = tl.where(m, 0.299 * r + 0.587 * g + 0.114 * b, 0.0)
    # Per-block partial sums (summed in a fixed order afterwards): float atomics would make the
    # mean, and so ~2e-6 of output pixels, vary by 1 level between identical runs.
    tl.store(Sum + n * tl.num_programs(1) + tl.program_id(1), tl.sum(gr, 0))


@triton.jit
def _colour_mean_kernel(X, P, O, CM, Sum, HW, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW
    base = X + n * 3 * HW
    r = tl.load(base + offs, mask=m, other=0).to(tl.float32) / 255.0
    g = tl.load(base + HW + offs, mask=m, other=0).to(tl.float32) / 255.0
    b = tl.load(base + 2 * HW + offs, mask=m, other=0).to(tl.float32) / 255.0
    r, g, b = _jitter(r, g, b, n, P, O, tl.load(CM + n), 4, False)
    base = (n * tl.num_programs(1) + tl.program_id(1)) * 3
    tl.store(Sum + base + 0, tl.sum(tl.where(m, r, 0.0), 0) * 255.0)
    tl.store(Sum + base + 1, tl.sum(tl.where(m, g, 0.0), 0) * 255.0)
    tl.store(Sum + base + 2, tl.sum(tl.where(m, b, 0.0), 0) * 255.0)


@triton.jit
def _tap(X, n, bn, xi, yi, W, H, HW, P, O, cmean, fill_r, fill_g, fill_b, Box, photo: tl.constexpr,
         erase: tl.constexpr):
    inb = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    xc = tl.minimum(tl.maximum(xi, 0), W - 1)
    yc = tl.minimum(tl.maximum(yi, 0), H - 1)
    off = yc * W + xc
    base = X + n * 3 * HW
    r = tl.load(base + off, mask=inb, other=0).to(tl.float32)
    g = tl.load(base + HW + off, mask=inb, other=0).to(tl.float32)
    b = tl.load(base + 2 * HW + off, mask=inb, other=0).to(tl.float32)
    if photo:
        r, g, b = _jitter(r / 255.0, g / 255.0, b / 255.0, n, P, O, cmean, 4, False)
        r, g, b = r * 255.0, g * 255.0, b * 255.0
    if erase:
        for j in tl.static_range(2):
            bx0 = tl.load(Box + bn * 8 + j * 4 + 0)
            by0 = tl.load(Box + bn * 8 + j * 4 + 1)
            bx1 = tl.load(Box + bn * 8 + j * 4 + 2)
            by1 = tl.load(Box + bn * 8 + j * 4 + 3)
            ins = (xc >= bx0) & (xc < bx1) & (yc >= by0) & (yc < by1)
            r = tl.where(ins, fill_r, r)
            g = tl.where(ins, fill_g, g)
            b = tl.where(ins, fill_b, b)
    return r, g, b, inb


@triton.jit
def _sample_kernel(X, OUT, FLOW, FOUT, VALID, P, O, CM, FILL, Box, Geo, H, W, CH, CW,
                   is_second: tl.constexpr, photo: tl.constexpr, do_flow: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    CHW = CH * CW
    m = offs < CHW
    v = (offs // CW).to(tl.float32)
    u = (offs % CW).to(tl.float32)
    x0 = tl.load(Geo + n * 8 + 0)
    y0 = tl.load(Geo + n * 8 + 1)
    sw = tl.load(Geo + n * 8 + 2)
    sh = tl.load(Geo + n * 8 + 3)
    fx = tl.load(Geo + n * 8 + 4)
    fy = tl.load(Geo + n * 8 + 5)
    px = x0 + u + 0.5
    py = y0 + v + 0.5
    px = tl.where(fx < 0, sw - px, px)
    py = tl.where(fy < 0, sh - py, py)
    gx = (px / sw) * 2.0 - 1.0
    gy = (py / sh) * 2.0 - 1.0
    Wf = W.to(tl.float32)
    Hf = H.to(tl.float32)
    ix = ((gx + 1.0) * Wf - 1.0) / 2.0
    iy = ((gy + 1.0) * Hf - 1.0) / 2.0
    ixw = tl.floor(ix)
    iyn = tl.floor(iy)
    ixe = ixw + 1.0
    iys = iyn + 1.0
    nw = (ixe - ix) * (iys - iy)
    ne = (ix - ixw) * (iys - iy)
    swt = (ixe - ix) * (iy - iyn)
    se = (ix - ixw) * (iy - iyn)
    xw = ixw.to(tl.int32)
    yn = iyn.to(tl.int32)
    HW = H * W
    nimg = n + is_second * tl.num_programs(0)
    cmean = tl.load(CM + nimg)
    fr = tl.load(FILL + n * 3 + 0)
    fg = tl.load(FILL + n * 3 + 1)
    fb = tl.load(FILL + n * 3 + 2)
    erase = is_second and photo
    r0, g0, b0, i0 = _tap(X, nimg, n, xw, yn, W, H, HW, P, O, cmean, fr, fg, fb, Box, photo, erase)
    r1, g1, b1, i1 = _tap(X, nimg, n, xw + 1, yn, W, H, HW, P, O, cmean, fr, fg, fb, Box, photo, erase)
    r2, g2, b2, i2 = _tap(X, nimg, n, xw, yn + 1, W, H, HW, P, O, cmean, fr, fg, fb, Box, photo, erase)
    r3, g3, b3, i3 = _tap(X, nimg, n, xw + 1, yn + 1, W, H, HW, P, O, cmean, fr, fg, fb, Box, photo, erase)
    w0 = tl.where(i0, nw, 0.0)
    w1 = tl.where(i1, ne, 0.0)
    w2 = tl.where(i2, swt, 0.0)
    w3 = tl.where(i3, se, 0.0)
    ro = r0 * w0 + r1 * w1 + r2 * w2 + r3 * w3
    go = g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3
    bo = b0 * w0 + b1 * w1 + b2 * w2 + b3 * w3
    ro = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(ro), 0.0), 255.0)
    go = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(go), 0.0), 255.0)
    bo = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(bo), 0.0), 255.0)
    ob = OUT + n * 3 * CHW
    tl.store(ob + offs, ro, mask=m)
    tl.store(ob + CHW + offs, go, mask=m)
    tl.store(ob + 2 * CHW + offs, bo, mask=m)
    if do_flow:
        fbase = FLOW + n * 2 * HW
        xc0 = tl.minimum(tl.maximum(xw, 0), W - 1)
        xc1 = tl.minimum(tl.maximum(xw + 1, 0), W - 1)
        yc0 = tl.minimum(tl.maximum(yn, 0), H - 1)
        yc1 = tl.minimum(tl.maximum(yn + 1, 0), H - 1)
        su = tl.load(Geo + n * 8 + 6)
        sv = tl.load(Geo + n * 8 + 7)
        for c in tl.static_range(2):
            q0 = tl.load(fbase + c * HW + yc0 * W + xc0, mask=i0 & m, other=0.0)
            q1 = tl.load(fbase + c * HW + yc0 * W + xc1, mask=i1 & m, other=0.0)
            q2 = tl.load(fbase + c * HW + yc1 * W + xc0, mask=i2 & m, other=0.0)
            q3 = tl.load(fbase + c * HW + yc1 * W + xc1, mask=i3 & m, other=0.0)
            fv = q0 * w0 + q1 * w1 + q2 * w2 + q3 * w3
            if c == 0:
                fu = fv * su
            else:
                fvv = fv * sv
        tl.store(FOUT + n * 2 * CHW + offs, fu, mask=m)
        tl.store(FOUT + n * 2 * CHW + CHW + offs, fvv, mask=m)
        ok = (tl.abs(fu) < 1000.0) & (tl.abs(fvv) < 1000.0)
        tl.store(VALID + n * CHW + offs, ok.to(tl.float32), mask=m)


def _draws(B, H, W, g, crop, scale, photo):
    """The draws of flow.gpu_augment_batched, in the same RNG call order."""
    from .flow import _jitter_params

    p1 = _jitter_params(B, g)
    p2 = np.where((g.random(B) < 0.2)[:, None], _jitter_params(B, g), p1)
    o1 = np.stack([g.permutation(4) for _ in range(B)])
    o2 = np.where((p2 == p1).all(1, keepdims=True), o1, np.stack([g.permutation(4) for _ in range(B)]))
    boxes = np.full((B, 2, 4), -1, np.int32)
    for i in np.nonzero((g.random(B) < 0.5) & photo)[0]:
        for j in range(int(g.integers(1, 3))):
            x0, y0 = int(g.integers(0, W)), int(g.integers(0, H))
            dx, dy = int(g.integers(50, 100)), int(g.integers(50, 100))
            boxes[i, j] = (x0, y0, x0 + dx, y0 + dy)
    min_s = max((crop[0] + 8) / H, (crop[1] + 8) / W)
    s = 2 ** g.uniform(scale[0], scale[1], B)
    st = g.random(B) < 0.8
    sx = np.where(st, s * 2 ** g.uniform(-0.2, 0.2, B), s)
    sy = np.where(st, s * 2 ** g.uniform(-0.2, 0.2, B), s)
    sx, sy = np.maximum(sx, min_s), np.maximum(sy, min_s)
    apply = g.random(B) < 0.8
    sx, sy = np.where(apply, sx, 1.0), np.where(apply, sy, 1.0)
    fx = np.where(g.random(B) < 0.5, -1.0, 1.0)
    fy = np.where(g.random(B) < 0.1, -1.0, 1.0)
    sh, sw = np.round(H * sy), np.round(W * sx)
    y0 = np.floor(g.random(B) * (sh - crop[0])).astype(np.int64)
    x0 = np.floor(g.random(B) * (sw - crop[1])).astype(np.int64)
    geo = np.stack([x0, y0, sw, sh, fx, fy, sx * fx, sy * fy], 1).astype(np.float32)
    return p1, p2, o1, o2, boxes, geo


def gpu_augment_triton(img1, img2, flow, g, crop=(368, 768), scale=(-0.2, 0.6), photo=True, planar=False):
    """Same contract as flow.gpu_augment_batched: img1/img2 uint8 [B, H, W, 3] (or [B, 3, H, W] with
    planar=True), flow float32 [B, H, W, 2]; returns float32 a, b [B, 3, ch, cw], flow [B, 2, ch, cw]
    and valid [B, ch, cw]."""
    dev = img1.device
    if planar:
        B, _, H, W = img1.shape
        x = torch.cat([img1, img2]).contiguous()
    else:
        B, H, W = img1.shape[:3]
        x = torch.cat([img1, img2]).permute(0, 3, 1, 2).contiguous()
    f = flow.permute(0, 3, 1, 2).contiguous()
    p1, p2, o1, o2, boxes, geo = _draws(B, H, W, g, crop, scale, photo)
    T = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a).astype(dt)).to(dev, non_blocking=True)
    P = T(np.concatenate([p1, p2]), np.float32)
    O = T(np.concatenate([o1, o2]), np.int32)
    Box = T(boxes, np.int32)
    Geo = T(geo, np.float32)
    HW = H * W
    BLOCK = 1024
    nb = triton.cdiv(HW, BLOCK)
    if photo:
        part = torch.empty(2 * B, nb, device=dev, dtype=torch.float32)
        _contrast_mean_kernel[(2 * B, nb)](x, P, O, part, HW, BLOCK=BLOCK)
        cm = (part.sum(1) / HW).contiguous()
        # Eraser fill: colour mean of each jittered img2.
        partc = torch.empty(B, nb, 3, device=dev, dtype=torch.float32)
        _colour_mean_kernel[(B, nb)](x[B:], P[B:], O[B:], cm[B:], partc, HW, BLOCK=BLOCK)
        fill = (partc.sum(1) / HW).reshape(-1).contiguous()
    else:
        cm = torch.zeros(2 * B, device=dev, dtype=torch.float32)
        fill = torch.zeros(B * 3, device=dev, dtype=torch.float32)
    ch, cw = crop
    a = torch.empty(B, 3, ch, cw, device=dev, dtype=torch.float32)
    b = torch.empty_like(a)
    fo = torch.empty(B, 2, ch, cw, device=dev, dtype=torch.float32)
    valid = torch.empty(B, ch, cw, device=dev, dtype=torch.float32)
    grid = (B, triton.cdiv(ch * cw, BLOCK))
    _sample_kernel[grid](x, a, f, fo, valid, P, O, cm, fill, Box, Geo, H, W, ch, cw,
                         is_second=0, photo=photo, do_flow=True, BLOCK=BLOCK)
    _sample_kernel[grid](x, b, f, fo, valid, P, O, cm, fill, Box, Geo, H, W, ch, cw,
                         is_second=1, photo=photo, do_flow=False, BLOCK=BLOCK)
    return a, b, fo, valid

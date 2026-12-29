"""The fused augment kernels (forebay.augment.fused).

Photometric ops + geometric resampling in one
pass (augment_main; MODE 0: the contrast means' partial sums, MODE 1: the output), Gaussian blur
(augment_blur, separable, one axis per launch) and post-blur Normalize / RandomErasing
(augment_post). The op switches are runtime FLAGS (bits: 1 geometric, 2 affine, 4 ColorJitter,
8 grayscale, 16 gamma, 32 Normalize, 64 RandomErasing, 128 pixel-noise erasing, 256 RandomNoise,
512 BGR output, 1024 Grayscale: one output channel, 2048 RandomSolarize), so each kernel
compiles to a few variants (MODE, output dtype) that can be prebuilt and launched from Rust."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# The op switches are defined in Rust (AugFlag); Triton reads globals only as constexprs.
from forebay._forebay import AugFlag
from forebay.kernels.sampling import bilinear, mapped, within

F_GEOM = tl.constexpr(int(AugFlag.Geom))
F_AFFINE = tl.constexpr(int(AugFlag.Affine))
F_CJ = tl.constexpr(int(AugFlag.Cj))
F_GRAY = tl.constexpr(int(AugFlag.Gray))
F_GAMMA = tl.constexpr(int(AugFlag.Gamma))
F_NORM = tl.constexpr(int(AugFlag.Norm))
F_ERASE = tl.constexpr(int(AugFlag.Erase))
F_EPIX = tl.constexpr(int(AugFlag.Epix))
F_NOISE = tl.constexpr(int(AugFlag.Noise))
F_BGR = tl.constexpr(int(AugFlag.Bgr))
F_MONO = tl.constexpr(int(AugFlag.Mono))
F_SOLARIZE = tl.constexpr(int(AugFlag.Solarize))


@triton.jit
def _clamp01(v):
    return tl.minimum(tl.maximum(v, 0.0), 1.0)


@triton.jit
def _hue(r, g, b, hf):
    # torchvision _rgb_to_hsv / _hsv_to_rgb.
    maxc = tl.maximum(tl.maximum(r, g), b)
    minc = tl.minimum(tl.minimum(r, g), b)
    eqc = maxc == minc
    cr = maxc - minc
    s = cr / tl.where(eqc, 1.0, maxc)
    div = tl.where(eqc, 1.0, cr)
    rc = (maxc - r) / div
    gc = (maxc - g) / div
    bc = (maxc - b) / div
    neq_r = maxc != r
    eq_g = maxc == g
    hg = tl.where(eq_g & neq_r, rc + 2.0 - bc, 0.0)
    hr = tl.where(neq_r, 0.0, bc - gc)
    hb = tl.where(neq_r & (maxc != g), gc + 4.0 - rc, 0.0)
    h = (hr + hg + hb) * (1.0 / 6.0) + 1.0
    # fmod(h, 1) for a positive h.
    h = h - tl.floor(h)
    h = h + hf
    # remainder(h, 1).
    h = h - tl.floor(h)
    v = maxc
    h6 = h * 6.0
    i = tl.floor(h6)
    f = h6 - i
    ii = i.to(tl.int32) % 6
    ii = tl.where(ii < 0, ii + 6, ii)
    sxf = s * f
    q = _clamp01((1.0 - sxf) * v)
    t = _clamp01((sxf + (1.0 - s)) * v)
    p = _clamp01((1.0 - s) * v)
    ro = tl.where(
        ii == 0,
        v,
        tl.where(ii == 1, q, tl.where(ii == 2, p, tl.where(ii == 3, p, tl.where(ii == 4, t, v)))),
    )
    go = tl.where(
        ii == 0,
        t,
        tl.where(ii == 1, v, tl.where(ii == 2, v, tl.where(ii == 3, q, tl.where(ii == 4, p, p)))),
    )
    bo = tl.where(
        ii == 0,
        p,
        tl.where(ii == 1, p, tl.where(ii == 2, t, tl.where(ii == 3, v, tl.where(ii == 4, v, q)))),
    )
    return ro, go, bo


@triton.jit
# uint32 values held in uint64.
def _h32(x):
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


@triton.jit
def _normal(key, idx):
    i = idx.to(tl.uint64) * 2
    a = _h32(key ^ _h32(i))
    b = _h32(key ^ _h32(i + 1))
    u1 = ((a >> 8).to(tl.float32) + 0.5) * (1.0 / 16777216.0)
    u2 = (b >> 8).to(tl.float32) * (1.0 / 16777216.0)
    return tl.sqrt(-2.0 * tl.log(u1)) * tl.cos(6.283185307179586 * u2)


@triton.jit
def _noisy(v, key, idx, alpha, NDIST):
    """RandomNoise on one channel: uniform (256 levels, blended by alpha) or additive Gaussian."""
    if NDIST == 0:
        u = (_h32(key ^ _h32(idx.to(tl.uint64))) >> 8).to(tl.float32) * (1.0 / 16777216.0)
        n = tl.floor(u * 256.0) * (1.0 / 255.0)
        v = (1.0 - alpha) * v + alpha * n
    else:
        v = v + alpha * _normal(key, idx)
    return _clamp01(v)


@triton.jit
def _noise(r, g, b, s, img, T, offs, P, na_ptr, nk_ptr, NDIST):
    alpha = tl.load(na_ptr + s)
    if alpha > 0.0:
        key = tl.load(nk_ptr + s).to(tl.uint64)
        fr = (img % T) * 3
        r = _noisy(r, key, fr * P + offs, alpha, NDIST)
        g = _noisy(g, key, (fr + 1) * P + offs, alpha, NDIST)
        b = _noisy(b, key, (fr + 2) * P + offs, alpha, NDIST)
    return r, g, b


@triton.jit
def _solarize(r, g, b, s, sol_ptr):
    """RandomSolarize: values from the sample's threshold up are inverted (above 1: none)."""
    t = tl.load(sol_ptr + s)
    r = tl.where(r >= t, 1.0 - r, r)
    g = tl.where(g >= t, 1.0 - g, g)
    b = tl.where(b >= t, 1.0 - b, b)
    return r, g, b


@triton.jit
def _erase(r, g, b, s, img, T, oy, ox, offs, CH, CW, box_ptr, ev_ptr, key_ptr, EPIX):
    bi = tl.load(box_ptr + s * 4 + 0)
    bj = tl.load(box_ptr + s * 4 + 1)
    bh = tl.load(box_ptr + s * 4 + 2)
    bw = tl.load(box_ptr + s * 4 + 3)
    inside = (oy >= bi) & (oy < bi + bh) & (ox >= bj) & (ox < bj + bw)
    if EPIX:
        key = tl.load(key_ptr + s).to(tl.uint64)
        fr = (img % T) * 3
        P = CH * CW
        r = tl.where(inside, _normal(key, fr * P + offs), r)
        g = tl.where(inside, _normal(key, (fr + 1) * P + offs), g)
        b = tl.where(inside, _normal(key, (fr + 2) * P + offs), b)
    else:
        r = tl.where(inside, tl.load(ev_ptr + s * 3 + 0), r)
        g = tl.where(inside, tl.load(ev_ptr + s * 3 + 1), g)
        b = tl.where(inside, tl.load(ev_ptr + s * 3 + 2), b)
    return r, g, b


@triton.jit
def _mono(r, g, b):
    """Grayscale: rgb_to_grayscale's luma, the first channel of the three it is stored from."""
    gl = r * 0.2989 + g * 0.587 + b * 0.114
    return gl, gl, gl


@triton.jit
def _store(out_ptr, r, g, b, img, P, offs, m, MONO):
    """Store image `img`'s block: planes of P elements, three, or one with Grayscale."""
    OUT_U8: tl.constexpr = out_ptr.dtype.element_ty == tl.uint8
    if OUT_U8:
        r8 = tl.minimum(tl.maximum(libdevice.rint(r * 255.0), 0.0), 255.0).to(tl.uint8)
        if MONO:
            tl.store(out_ptr + img * P + offs, r8, mask=m)
        else:
            g8 = tl.minimum(tl.maximum(libdevice.rint(g * 255.0), 0.0), 255.0).to(tl.uint8)
            b8 = tl.minimum(tl.maximum(libdevice.rint(b * 255.0), 0.0), 255.0).to(tl.uint8)
            ob = out_ptr + img * 3 * P
            tl.store(ob + offs, r8, mask=m)
            tl.store(ob + P + offs, g8, mask=m)
            tl.store(ob + 2 * P + offs, b8, mask=m)
    else:
        if MONO:
            tl.store(out_ptr + img * P + offs, r, mask=m)
        else:
            ob = out_ptr + img * 3 * P
            tl.store(ob + offs, r, mask=m)
            tl.store(ob + P + offs, g, mask=m)
            tl.store(ob + 2 * P + offs, b, mask=m)


@triton.jit
def _unit(v):
    """A pixel in [0, 1]: a uint8 level / 255, or a float32 pixel as it is."""
    if v.dtype.is_floating():
        u = v
    else:
        u = v.to(tl.float32) / 255.0
    return u


@triton.jit
def augment_main(
    x_ptr,
    out_ptr,
    part_ptr,
    mean_ptr,
    geo_ptr,
    fac_ptr,
    ord_ptr,
    gray_ptr,
    gam_ptr,
    box_ptr,
    norm_ptr,
    ev_ptr,
    key_ptr,
    na_ptr,
    nk_ptr,
    sol_ptr,
    H,
    W,
    CH,
    CW,
    T,
    NB,
    FLAGS,
    NDIST,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    BYTES: tl.constexpr = x_ptr.dtype.element_ty == tl.uint8
    GEOM = (FLAGS & F_GEOM) != 0
    AFFINE = (FLAGS & F_AFFINE) != 0
    CJ = (FLAGS & F_CJ) != 0
    GRAY = (FLAGS & F_GRAY) != 0
    GAMMA = (FLAGS & F_GAMMA) != 0
    NORM = (FLAGS & F_NORM) != 0
    ERASE = (FLAGS & F_ERASE) != 0
    EPIX = (FLAGS & F_EPIX) != 0
    NOISE = (FLAGS & F_NOISE) != 0
    BGR = (FLAGS & F_BGR) != 0
    MONO = (FLAGS & F_MONO) != 0
    SOLARIZE = (FLAGS & F_SOLARIZE) != 0
    img = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    s = img // T
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < CH * CW
    oy = offs // CW
    ox = offs % CW
    base = x_ptr + img * 3 * H * W
    HW = H * W
    if GEOM:
        # Source position of the output pixel centre: inv (source <- output), 2 x 3.
        g0 = geo_ptr + s * 15
        qx = ox.to(tl.float32) + 0.5
        qy = oy.to(tl.float32) + 0.5
        sx, sy = mapped(g0, qx, qy)
        r = bilinear(base, sx, sy, W, H, 1, W, m)
        g = bilinear(base + HW, sx, sy, W, H, 1, W, m)
        b = bilinear(base + 2 * HW, sx, sy, W, H, 1, W, m)
        if BYTES:
            r = r / 255.0
            g = g / 255.0
            b = b / 255.0
        if AFFINE:
            # Outside the pre-affine image (affine_inv, 2 x 3): the fill colour.
            ax, ay = mapped(g0 + 6, qx, qy)
            inside = within(ax, ay, CW, CH)
            r = tl.where(inside, r, tl.load(g0 + 12))
            g = tl.where(inside, g, tl.load(g0 + 13))
            b = tl.where(inside, b, tl.load(g0 + 14))
    else:
        r = _unit(tl.load(base + offs, mask=m, other=0))
        g = _unit(tl.load(base + HW + offs, mask=m, other=0))
        b = _unit(tl.load(base + 2 * HW + offs, mask=m, other=0))
    if CJ:
        bf = tl.load(fac_ptr + s * 4 + 0)
        cf = tl.load(fac_ptr + s * 4 + 1)
        sf = tl.load(fac_ptr + s * 4 + 2)
        hf = tl.load(fac_ptr + s * 4 + 3)
        for k in tl.static_range(4):
            code = tl.load(ord_ptr + s * 4 + k)
            if code == 0:
                r = _clamp01(r * bf)
                g = _clamp01(g * bf)
                b = _clamp01(b * bf)
            if code == 1:
                gl = r * 0.2989 + g * 0.587 + b * 0.114
                if MODE == 0:
                    tl.store(part_ptr + img * NB + blk, tl.sum(tl.where(m, gl, 0.0), axis=0))
                else:
                    mu = tl.load(mean_ptr + img)
                    r = _clamp01(r * cf + mu * (1.0 - cf))
                    g = _clamp01(g * cf + mu * (1.0 - cf))
                    b = _clamp01(b * cf + mu * (1.0 - cf))
            if code == 2:
                gl = r * 0.2989 + g * 0.587 + b * 0.114
                r = _clamp01(r * sf + gl * (1.0 - sf))
                g = _clamp01(g * sf + gl * (1.0 - sf))
                b = _clamp01(b * sf + gl * (1.0 - sf))
            if code == 3:
                r, g, b = _hue(r, g, b, hf)
    if MODE == 1:
        if GRAY:
            if tl.load(gray_ptr + s) != 0:
                gl = r * 0.2989 + g * 0.587 + b * 0.114
                r = gl
                g = gl
                b = gl
        if GAMMA:
            gm = tl.load(gam_ptr + s)
            if gm != 1.0:
                r = tl.exp2(gm * tl.log2(r))
                g = tl.exp2(gm * tl.log2(g))
                b = tl.exp2(gm * tl.log2(b))
        if SOLARIZE:
            r, g, b = _solarize(r, g, b, s, sol_ptr)
        if NOISE:
            r, g, b = _noise(r, g, b, s, img, T, offs, CH * CW, na_ptr, nk_ptr, NDIST)
        if MONO:
            r, g, b = _mono(r, g, b)
        if NORM:
            r = (r - tl.load(norm_ptr + 0)) / tl.load(norm_ptr + 3)
            g = (g - tl.load(norm_ptr + 1)) / tl.load(norm_ptr + 4)
            b = (b - tl.load(norm_ptr + 2)) / tl.load(norm_ptr + 5)
        if BGR:
            t = r
            r = b
            b = t
        if ERASE:
            r, g, b = _erase(
                r, g, b, s, img, T, oy, ox, offs, CH, CW, box_ptr, ev_ptr, key_ptr, EPIX
            )
        _store(out_ptr, r, g, b, img, CH * CW, offs, m, MONO)


@triton.jit
def augment_blur(x_ptr, y_ptr, on_ptr, sig_ptr, ks_ptr, H, W, T, AXIS, K, BOX, BLOCK: tl.constexpr):
    """One separable blur pass along AXIS.

    Per sample a Gaussian (sigma, ks taps) or a box (ks
    taps of weight 1), K the largest ks; reflect-101 borders; tap j at offset j - ks // 2."""
    # One program per (image, channel) plane.
    plane = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    s = (plane // 3) // T
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < H * W
    yy = offs // W
    xx = offs % W
    src = x_ptr + plane * H * W
    if tl.load(on_ptr + s) != 0:
        sigma = tl.load(sig_ptr + s)
        ks = tl.load(ks_ptr + s)
        acc = tl.zeros((BLOCK,), tl.float32)
        wsum = 0.0
        for k in range(0, K):
            d = (k - ks // 2) * 1.0
            if BOX != 0:
                wk = tl.where(k < ks, 1.0, 0.0)
            else:
                wk = tl.where(k < ks, tl.exp(-0.5 * (d / sigma) * (d / sigma)), 0.0)
            wsum += wk
            if AXIS == 0:
                t = xx + (k - ks // 2)
                t = tl.where(t < 0, -t, t)
                t = tl.where(t >= W, 2 * W - 2 - t, t)
                v = tl.load(src + yy * W + t, mask=m, other=0.0)
            else:
                t = yy + (k - ks // 2)
                t = tl.where(t < 0, -t, t)
                t = tl.where(t >= H, 2 * H - 2 - t, t)
                v = tl.load(src + t * W + xx, mask=m, other=0.0)
            acc += wk * v
        out = acc / wsum
    else:
        out = tl.load(src + offs, mask=m, other=0.0)
    tl.store(y_ptr + plane * H * W + offs, out, mask=m)


@triton.jit
def augment_post(
    x_ptr,
    out_ptr,
    box_ptr,
    norm_ptr,
    ev_ptr,
    key_ptr,
    na_ptr,
    nk_ptr,
    sol_ptr,
    CH,
    CW,
    T,
    FLAGS,
    NDIST,
    BLOCK: tl.constexpr,
):
    NORM = (FLAGS & F_NORM) != 0
    ERASE = (FLAGS & F_ERASE) != 0
    EPIX = (FLAGS & F_EPIX) != 0
    NOISE = (FLAGS & F_NOISE) != 0
    BGR = (FLAGS & F_BGR) != 0
    MONO = (FLAGS & F_MONO) != 0
    SOLARIZE = (FLAGS & F_SOLARIZE) != 0
    img = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    s = img // T
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < CH * CW
    oy = offs // CW
    ox = offs % CW
    ib = x_ptr + img * 3 * CH * CW
    r = tl.load(ib + offs, mask=m, other=0.0)
    g = tl.load(ib + CH * CW + offs, mask=m, other=0.0)
    b = tl.load(ib + 2 * CH * CW + offs, mask=m, other=0.0)
    if SOLARIZE:
        r, g, b = _solarize(r, g, b, s, sol_ptr)
    if NOISE:
        r, g, b = _noise(r, g, b, s, img, T, offs, CH * CW, na_ptr, nk_ptr, NDIST)
    if MONO:
        r, g, b = _mono(r, g, b)
    if NORM:
        r = (r - tl.load(norm_ptr + 0)) / tl.load(norm_ptr + 3)
        g = (g - tl.load(norm_ptr + 1)) / tl.load(norm_ptr + 4)
        b = (b - tl.load(norm_ptr + 2)) / tl.load(norm_ptr + 5)
    if BGR:
        t = r
        r = b
        b = t
    if ERASE:
        r, g, b = _erase(r, g, b, s, img, T, oy, ox, offs, CH, CW, box_ptr, ev_ptr, key_ptr, EPIX)
    _store(out_ptr, r, g, b, img, CH * CW, offs, m, MONO)


@triton.jit
def augment_mean(part_ptr, mean_ptr, NB, INV):
    """Per image: the contrast mean from augment_main's MODE 0 partial sums.

    Summed in a fixed order
    (reproducible)."""
    img = tl.program_id(0).to(tl.int64)
    acc = 0.0
    for i in range(0, NB):
        acc += tl.load(part_ptr + img * NB + i)
    tl.store(mean_ptr + img, acc * INV)


@triton.jit
def augment_channel_mean(x_ptr, mean_ptr, HW, BLOCK: tl.constexpr):
    """Per image and channel of a contiguous [N, 3, H, W] batch: the plane's mean in float32.

    Program id = image x 3 + channel. Occlude's fill, measured before any box is filled)."""
    plane = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], tl.float32)
    for i in range(0, HW, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + plane * HW + offs, mask=offs < HW, other=0.0).to(tl.float32)
    tl.store(mean_ptr + plane, tl.sum(acc, 0) / HW)


@triton.jit
def augment_occlude(img, mean, boxes, m_boxes, C, H, W, s_b, s_c, s_h, s_w, BLOCK: tl.constexpr):
    """Occlusion (RAFT's eraser): fill each image's boxes with its per-channel mean.

    Boxes [B, m, 4] int64 y0, x0, h, w (h 0: none); mean float32 [B, C]."""
    b = tl.program_id(0).to(tl.int64)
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
        val = (
            tl.minimum(tl.maximum(libdevice.rint(mc), 0.0), 255.0).to(tl.uint8)
            if img.dtype.element_ty == tl.uint8
            else mc.to(img.dtype.element_ty)
        )
        tl.store(img + b * s_b + c * s_c + y * s_h + x * s_w, val, mask=m)

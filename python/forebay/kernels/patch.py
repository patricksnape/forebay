"""Patch assembly from GPU-decompressed volume chunks, in Triton.

This is the Triton port of forebay-gpu's patch_gather.cu.

For the patch engine, decompress=forebay.Decompress.GPU. nvCOMP decompressed each chunk's image /
label FBZC blob into `dec`, still byte-shuffled (img_elem > 1: byte k of element i at k * n + i);
the gather reads the shuffled bytes directly. Voxels outside the volume (or of a failed slot /
chunk) get the pad value (image) and 0 (label). Grid (ceil(pw / BLOCK), ph, pd x B); image out
[B, C, pd, ph, pw] of esize-byte elements, label out [B, 1, pd, ph, pw] uint8.

Descriptors (read as int64 / int32 views): SlotDesc (80 bytes: i64 start[3]; i32 dims[3],
chunk[3], c0[3], tn[3], table, valid), ChunkDesc (40 bytes: u64 img, lab; i32 img_elem, lab_elem,
cs[3], ok)."""

import triton
import triton.language as tl


@triton.jit
def patch_gather(
    dec,
    s64,
    s32,
    c64,
    c32,
    out_img,
    out_lab,
    pd,
    ph,
    pw,
    channels,
    esize,
    padv,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = x < pw
    y = tl.program_id(1)
    zb = tl.program_id(2)
    z = zb % pd
    b = zb // pd
    sb = s32 + b.to(tl.int64) * 20
    g0 = tl.load(s64 + b.to(tl.int64) * 10 + 0) + z
    g1 = tl.load(s64 + b.to(tl.int64) * 10 + 1) + y
    g2 = tl.load(s64 + b.to(tl.int64) * 10 + 2) + x.to(tl.int64)
    d0 = tl.load(sb + 6)
    d1 = tl.load(sb + 7)
    d2 = tl.load(sb + 8)
    k0 = tl.load(sb + 9)
    k1 = tl.load(sb + 10)
    k2 = tl.load(sb + 11)
    tn0 = tl.load(sb + 15)
    tn1 = tl.load(sb + 16)
    tn2 = tl.load(sb + 17)
    table = tl.load(sb + 18)
    valid = tl.load(sb + 19)
    inside = (
        live
        & (valid != 0)
        & (tn0 > 0)
        & (g0 >= 0)
        & (g1 >= 0)
        & (g2 >= 0)
        & (g0 < d0)
        & (g1 < d1)
        & (g2 < d2)
    )
    # (outside voxels may divide negative coordinates: masked below)
    gs0 = tl.where(inside, g0, 0)
    gs1 = tl.where(inside, g1, 0)
    gs2 = tl.where(inside, g2, 0)
    c0 = (gs0 // k0).to(tl.int32)
    c1 = (gs1 // k1).to(tl.int32)
    c2 = (gs2 // k2).to(tl.int32)
    l0 = (gs0 - c0.to(tl.int64) * k0).to(tl.int32)
    l1 = (gs1 - c1.to(tl.int64) * k1).to(tl.int32)
    l2 = (gs2 - c2.to(tl.int64) * k2).to(tl.int32)
    ti = ((c0 - tl.load(sb + 12)) * tn1 + (c1 - tl.load(sb + 13))) * tn2 + (c2 - tl.load(sb + 14))
    ci = (table + ti).to(tl.int64)
    cb = c32 + ci * 10
    ok = tl.load(cb + 9, mask=inside, other=0)
    inside = inside & (ok != 0)
    img_off = tl.load(c64 + ci * 5, mask=inside, other=0)
    lab_off = tl.load(c64 + ci * 5 + 1, mask=inside, other=0)
    img_elem = tl.load(cb + 4, mask=inside, other=0)
    cs0 = tl.load(cb + 6, mask=inside, other=1).to(tl.int64)
    cs1 = tl.load(cb + 7, mask=inside, other=1).to(tl.int64)
    cs2 = tl.load(cb + 8, mask=inside, other=1).to(tl.int64)
    pvox = (pd * ph * pw).to(tl.int64)
    vox = ((z.to(tl.int64) * ph + y) * pw) + x.to(tl.int64)
    oi = out_img + b.to(tl.int64) * channels * pvox * esize
    n = channels * cs0 * cs1 * cs2
    for ch in range(0, channels):
        i = ((ch * cs0 + l0) * cs1 + l1) * cs2 + l2
        for k in range(0, esize):
            src = tl.where(img_elem > 1, img_off + k * n + i, img_off + i * esize + k)
            v = tl.load(dec + src, mask=inside, other=0)
            pb = ((padv >> (8 * k)) & 0xFF).to(tl.uint8)
            tl.store(oi + (ch * pvox + vox) * esize + k, tl.where(inside, v, pb), mask=live)
    il = (l0 * cs1 + l1) * cs2 + l2
    lab = tl.load(dec + lab_off + il, mask=inside, other=0)
    tl.store(out_lab + b.to(tl.int64) * pvox + vox, tl.where(inside, lab, 0), mask=live)


@triton.jit
def patch_intensity(src, dst, n, a0, scale, b0, lo, hi, clip, BLOCK: tl.constexpr):
    """Write (src - a0) * scale + b0 in float32 to dst, clipped to [lo, hi] when clip != 0.

    This is ScaleIntensityRange."""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    y = (tl.load(src + i, mask=m, other=0).to(tl.float32) - a0) * scale + b0
    y = tl.where(clip != 0, tl.minimum(tl.maximum(y, lo), hi), y)
    tl.store(dst + i, y, mask=m)

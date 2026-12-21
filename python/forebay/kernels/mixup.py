"""Mixup / CutMix (declared in forebay.mixup as forebay.Kernel declarations, launched from Rust)."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def mixup_mix(
    x, out, lam, cut, box, B, CT, H, W, s_b, s_c, s_h, s_w, o_b, o_c, o_h, o_w, BLOCK: tl.constexpr
):
    """Timm Mixup / CutMix with partner B - 1 - i.

    Mixed samples x lam + partner (1 - lam);
    CutMix samples take the partner inside their box (yl, yh, xl, xh). CT: channels x frames."""
    b = tl.program_id(0).to(tl.int64)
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
        v = tl.load(x + b * s_b + c * s_c + yy * s_h + xx * s_w, mask=live, other=0.0).to(
            tl.float32
        )
        sv = tl.load(x + pb * s_b + c * s_c + yy * s_h + xx * s_w, mask=live, other=0.0).to(
            tl.float32
        )
        r = tl.where(inbox, sv, tl.where(cb, v, v * lb + sv * (1.0 - lb)))
        tl.store(
            out + b * o_b + c * o_c + yy * o_h + xx * o_w, r.to(out.dtype.element_ty), mask=live
        )


@triton.jit
def mixup_targets(labels, lam, out, B, C, OFF, ON, BLOCK: tl.constexpr):
    """Soft targets [B, C] float32, in torch's float32 operation order.

    Sample b's smoothed one-hot (ON at its label, OFF elsewhere) x
    lam + its partner's (B - 1 - b) x (1 - lam)."""
    b = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = c < C
    lb = tl.load(lam + b)
    yb = tl.where(c == tl.load(labels + b).to(tl.int64), ON, OFF)
    yp = tl.where(c == tl.load(labels + (B - 1 - b)).to(tl.int64), ON, OFF)
    r = libdevice.add_rn(libdevice.mul_rn(yb, lb), libdevice.mul_rn(yp, 1.0 - lb))
    tl.store(out + b.to(tl.int64) * C + c, r, mask=live)

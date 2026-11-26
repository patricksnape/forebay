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

def _kernels():
    from forebay.kernels.augment import augment_occlude
    from forebay.kernels.geometric import geometric_warp
    from forebay.kernels.mixup import mixup_mix

    return {"warp": geometric_warp, "boxes": augment_occlude, "mix": mixup_mix}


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

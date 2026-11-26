"""Python launchers of the occlusion and Mixup kernels (forebay.kernels.augment / .mixup), for the
stages not yet run from Rust (the geometric targets are: forebay._forebay.GeometricExec)."""
from __future__ import annotations

import numpy as np

def _kernels():
    from forebay.kernels.augment import augment_occlude
    from forebay.kernels.mixup import mixup_mix

    return {"boxes": augment_occlude, "mix": mixup_mix}


BLOCK = 512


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

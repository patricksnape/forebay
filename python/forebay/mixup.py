"""timm Mixup / CutMix as a pipeline stage (Pipeline.mixup), deterministic: draws keyed by the plan
seed and the local batch's first stream position (one draw per rank and step in batch mode, as
timm's per-process random state gives each rank its own), so resume and plan views reproduce it.

    pipe.augment(fb.RandAugment(), fb.Normalize(MEAN, STD), fb.RandomErasing(0.25, mode="pixel"))
        .mixup(fb.Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=1000))
    # batch["image"] mixed in place of the augmented images, batch["target"] float [B, C]

Semantics of timm.data.mixup.Mixup: modes "batch" (one lambda, the batch mixed with its flip),
"pair", "elem" (per pair / element, partner B - 1 - i); mixup with probability 1 - switch_prob,
lambda ~ Beta(mixup_alpha), else CutMix lambda ~ Beta(cutmix_alpha) with rand_bbox (corrected to
the clipped area, correct_lam) or cutmix_minmax; applied with probability `prob`; targets one-hot
smoothed (label_smoothing / C off, 1 - s + s / C on) and mixed by lambda.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Mixup:
    mixup_alpha: float = 0.8
    cutmix_alpha: float = 1.0
    cutmix_minmax: tuple | None = None
    prob: float = 1.0
    switch_prob: float = 0.5
    mode: str = "batch"
    correct_lam: bool = True
    label_smoothing: float = 0.1
    num_classes: int = 1000
    column: str = "image"
    label: str = "label"
    out: str = "target"


def _rng(seed: int, key: int):
    return np.random.default_rng([seed & 0xFFFFFFFF, seed >> 32, key & 0xFFFFFFFF, key >> 32, 0x6D697875])


def _rand_bbox(rng, h, w, lam, minmax):
    if minmax is not None:
        ch = int(rng.integers(int(h * minmax[0]), int(h * minmax[1])))
        cw = int(rng.integers(int(w * minmax[0]), int(w * minmax[1])))
        yl, xl = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
        return yl, yl + ch, xl, xl + cw
    r = np.sqrt(1 - lam)
    ch, cw = int(h * r), int(w * r)
    cy, cx = int(rng.integers(0, h)), int(rng.integers(0, w))
    return (int(np.clip(cy - ch // 2, 0, h)), int(np.clip(cy + (ch + 1) // 2, 0, h)),
            int(np.clip(cx - cw // 2, 0, w)), int(np.clip(cx + (cw + 1) // 2, 0, w)))


def _draw(mx: Mixup, rng):
    """(lam, use_cutmix) as timm's _params_per_batch / one element of _params_per_elem."""
    if rng.random() >= mx.prob:
        return 1.0, False
    if mx.mixup_alpha > 0 and (mx.cutmix_alpha > 0 or mx.cutmix_minmax is not None):
        cut = rng.random() < mx.switch_prob
    else:
        cut = mx.mixup_alpha <= 0
    a = (mx.cutmix_alpha or 1.0) if cut else mx.mixup_alpha
    return float(rng.beta(a, a)), bool(cut)


def params(mx: Mixup, seed: int, positions, h: int, w: int) -> dict:
    """Per element: lam [B] (after the CutMix area correction), cutmix [B] bool, box [B, 4]
    (yl, yh, xl, xh) and partner [B] (B - 1 - i)."""
    pos = np.asarray(positions, np.int64)
    B = len(pos)
    if B % 2:
        raise ValueError("Mixup: the (local) batch size must be even")
    lam = np.ones(B)
    cut = np.zeros(B, bool)
    box = np.zeros((B, 4), np.int64)
    if mx.mode == "batch":
        rng = _rng(seed, int(pos[0]))
        l0, c0 = _draw(mx, rng)
        b0 = (0, 0, 0, 0)
        if l0 != 1.0 and c0:
            b0 = _rand_bbox(rng, h, w, l0, mx.cutmix_minmax)
            if mx.correct_lam or mx.cutmix_minmax is not None:
                l0 = 1.0 - (b0[1] - b0[0]) * (b0[3] - b0[2]) / float(h * w)
        lam[:], cut[:], box[:] = l0, c0 and l0 != 1.0, b0
    elif mx.mode in ("elem", "pair"):
        n = B if mx.mode == "elem" else B // 2
        for i in range(n):
            rng = _rng(seed, int(pos[i]))
            li, ci = _draw(mx, rng)
            if li != 1.0 and ci:
                b = _rand_bbox(rng, h, w, li, mx.cutmix_minmax)
                if mx.correct_lam or mx.cutmix_minmax is not None:
                    li = 1.0 - (b[1] - b[0]) * (b[3] - b[2]) / float(h * w)
                box[i] = b
            lam[i], cut[i] = li, ci and li != 1.0
        if mx.mode == "pair":
            lam[n:], cut[n:], box[n:] = lam[:n][::-1], cut[:n][::-1], box[:n][::-1]
    else:
        raise ValueError("Mixup.mode: 'batch', 'pair' or 'elem'")
    return dict(lam=lam, cutmix=cut, box=box, partner=np.arange(B)[::-1].copy())


def apply(x, labels, mx: Mixup, seed: int, positions):
    """(mixed images, soft targets [B, num_classes] float32): x float [B, C, H, W] (or [B, T, C, H, W]).
    On CUDA the mix is one fused launch (forebay.warp.mix); apply_py is the reference."""
    import torch

    if not x.is_cuda:
        return apply_py(x, labels, mx, seed, positions)
    from forebay.geometric import to_device
    from forebay.warp import mix

    pr = params(mx, seed, positions, x.shape[-2], x.shape[-1])
    B = x.shape[0]
    out = mix(x, pr["lam"], pr["cutmix"], pr["box"])
    lam = to_device(np.asarray(pr["lam"], np.float32), x.device)
    s, C = mx.label_smoothing, mx.num_classes
    y = (labels if isinstance(labels, torch.Tensor) else to_device(np.asarray(labels, np.int64), x.device))
    y = y.to(x.device, non_blocking=True).long().view(-1)
    y1 = torch.full((B, C), s / C, device=x.device).scatter_(1, y[:, None], 1.0 - s + s / C)
    return out, y1 * lam[:, None] + y1.flip(0) * (1 - lam[:, None])


def apply_py(x, labels, mx: Mixup, seed: int, positions):
    """The reference (torch ops; one slice per CutMix sample)."""
    import torch

    pr = params(mx, seed, positions, x.shape[-2], x.shape[-1])
    B = x.shape[0]
    src = x.flip(0)  # partner B - 1 - i
    lam = torch.as_tensor(pr["lam"], device=x.device, dtype=torch.float32)
    shape = (B,) + (1,) * (x.ndim - 1)
    blend = ~torch.as_tensor(pr["cutmix"], device=x.device)
    out = torch.where(blend.view(shape), x * lam.view(shape).to(x.dtype) + src * (1 - lam).view(shape).to(x.dtype), x)
    for i in np.flatnonzero(pr["cutmix"]):
        yl, yh, xl, xh = (int(v) for v in pr["box"][i])
        out[i, ..., yl:yh, xl:xh] = src[i, ..., yl:yh, xl:xh]
    s, C = mx.label_smoothing, mx.num_classes
    y = torch.as_tensor(labels, device=x.device).long().view(-1)
    y1 = torch.full((B, C), s / C, device=x.device).scatter_(1, y[:, None], 1.0 - s + s / C)
    return out, y1 * lam[:, None] + y1.flip(0) * (1 - lam[:, None])


class MixupStage:
    """The pipeline map stage: batch[column] mixed, batch[out] the soft targets."""

    def __init__(self, mx: Mixup, seed: int):
        self.mx, self.seed = mx, seed

    def __call__(self, batch):
        out = dict(batch)
        x, t = apply(batch[self.mx.column], batch[self.mx.label], self.mx, self.seed, batch["position"])
        out[self.mx.column], out[self.mx.out] = x, t
        return out

"""Typed joint geometric transforms on the GPU: one draw per sample, applied consistently to every
target column by its role (forebay.kinds):

- image: resampled (bilinear), stays uint8; mask: nearest; depth: bilinear, values kept;
- vector_field (optical flow, normals): resampled, then each component scaled by the resize and
  negated by a flip;
- points [B, N, 2] / boxes [B, N, 4] (x, y in source pixels; pixel i spans [i, i + 1)): mapped.

    pipe = (fb.Pipeline(plan).image(column="img1", ...).image(column="img2", ...)
            .tensor("flow", "float32", (436, 1024, 2))
            .geometric(fb.RandomScaleCrop((368, 768), scale=(-0.2, 0.6)), fb.HFlip(0.5), fb.VFlip(0.1)))

Draws are a pure function of (plan seed, the sample's global stream position, op): the same for any
rank layout, thread count or resume. RandomScaleCrop, HFlip and VFlip follow RAFT's FlowAugmentor
(scale 2^U(lo, hi) with p `p`, per-axis stretch 2^U(-s, s) with p `stretch_p`, scaled size at
least crop + margin, random crop; flips after the resize, before the crop). Layouts: image lanes
give [B, C, H, W]; raw tensors [B, H, W, C] (C = 2 for flow); masks / depth may be [B, H, W].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RandomScaleCrop:
    size: tuple
    scale: tuple = (-0.2, 0.6)
    stretch: float = 0.2
    stretch_p: float = 0.8
    p: float = 0.8
    margin: int = 8


@dataclass(frozen=True)
class HFlip:
    p: float = 0.5


@dataclass(frozen=True)
class VFlip:
    p: float = 0.1


_M = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15)) & _M
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M
    return x ^ (x >> np.uint64(31))


def uniform(seed: int, positions, op: int, k: int) -> np.ndarray:
    """U[0, 1) per position, keyed by (seed, position, op, k) (splitmix64)."""
    with np.errstate(over="ignore"):
        p = np.asarray(positions, np.uint64)
        x = _mix(np.uint64(seed) ^ _mix(p ^ np.uint64((op << 8 | k) * 0x632BE59BD9B4E019 & 0xFFFFFFFFFFFFFFFF)))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def params(ops, seed: int, positions, H: int, W: int) -> dict:
    """Per-sample sx, sy (resize factors), fx, fy (+-1 flips), scaled size sh, sw, crop origin
    y0, x0 and output size (ch, cw)."""
    n = len(positions)
    u = lambda op, k: uniform(seed, positions, op, k)  # noqa: E731
    sx = np.ones(n)
    sy = np.ones(n)
    fx = np.ones(n)
    fy = np.ones(n)
    ch, cw = H, W
    for o in ops:
        if isinstance(o, RandomScaleCrop):
            ch, cw = o.size
            min_s = max((ch + o.margin) / H, (cw + o.margin) / W)
            s = 2 ** (o.scale[0] + (o.scale[1] - o.scale[0]) * u(1, 0))
            st = u(1, 1) < o.stretch_p
            ax = np.where(st, s * 2 ** (-o.stretch + 2 * o.stretch * u(1, 2)), s)
            ay = np.where(st, s * 2 ** (-o.stretch + 2 * o.stretch * u(1, 3)), s)
            ax, ay = np.maximum(ax, min_s), np.maximum(ay, min_s)
            on = u(1, 4) < o.p
            sx, sy = np.where(on, ax, 1.0), np.where(on, ay, 1.0)
        elif isinstance(o, HFlip):
            fx = np.where(u(2, 0) < o.p, -1.0, 1.0)
        elif isinstance(o, VFlip):
            fy = np.where(u(3, 0) < o.p, -1.0, 1.0)
        else:
            raise TypeError(f"unknown geometric op {o!r}")
    sh, sw = np.round(H * sy), np.round(W * sx)
    if (sh < ch).any() or (sw < cw).any():
        raise ValueError(f"crop {(ch, cw)} larger than the (scaled) input {(H, W)}")
    y0 = np.floor(u(4, 0) * (sh - ch)).astype(np.int64)  # RAFT: randint(0, scaled - crop)
    x0 = np.floor(u(4, 1) * (sw - cw)).astype(np.int64)
    return dict(sx=sx, sy=sy, fx=fx, fy=fy, sh=sh, sw=sw, y0=y0, x0=x0, ch=ch, cw=cw)


def _grid(pr, dev):
    import torch

    T = lambda z: torch.as_tensor(np.asarray(z, np.float32), device=dev)  # noqa: E731
    u = torch.arange(pr["cw"], device=dev, dtype=torch.float32)
    v = torch.arange(pr["ch"], device=dev, dtype=torch.float32)
    px = T(pr["x0"])[:, None] + u[None] + 0.5  # position in the scaled, flipped image
    py = T(pr["y0"])[:, None] + v[None] + 0.5
    px = torch.where(T(pr["fx"])[:, None] < 0, T(pr["sw"])[:, None] - px, px)
    py = torch.where(T(pr["fy"])[:, None] < 0, T(pr["sh"])[:, None] - py, py)
    gx = px / T(pr["sw"])[:, None] * 2 - 1
    gy = py / T(pr["sh"])[:, None] * 2 - 1
    B = gx.shape[0]
    return torch.stack([gx[:, None, :].expand(B, pr["ch"], pr["cw"]), gy[:, :, None].expand(B, pr["ch"], pr["cw"])], -1)


def _nchw(x, role):
    """(tensor as [B, C, H, W], restore function)."""
    if x.ndim == 3:  # [B, H, W]
        return x[:, None], lambda y: y[:, 0]
    if role == "vector_field":
        if x.shape[-1] in (2, 3):
            return x.permute(0, 3, 1, 2), lambda y: y.permute(0, 2, 3, 1).contiguous()
        return x, lambda y: y
    if x.shape[1] in (1, 3, 4) and x.shape[-1] not in (1, 3, 4):
        return x, lambda y: y
    if x.shape[-1] in (1, 3, 4):
        return x.permute(0, 3, 1, 2), lambda y: y.permute(0, 2, 3, 1).contiguous()
    return x, lambda y: y


def _spatial(x, role):
    t, _ = _nchw(x, role)
    return t.shape[2], t.shape[3]


def apply(batch: dict, ops, targets: dict, seed: int, positions=None) -> dict:
    """The transformed batch: every target column by its role, one draw per sample."""
    import torch
    import torch.nn.functional as F

    pos = np.asarray(batch["position"] if positions is None else positions, np.int64)
    spatial = [c for c, r in targets.items() if r in ("image", "mask", "depth", "vector_field") and c in batch]
    if not spatial:
        raise ValueError(f"geometric: no image / mask / depth / vector_field target among {sorted(targets)}")
    H, W = _spatial(batch[spatial[0]], targets[spatial[0]])
    for c in spatial[1:]:
        if _spatial(batch[c], targets[c]) != (H, W):
            raise ValueError(f"geometric: {c} is {_spatial(batch[c], targets[c])}, {spatial[0]} is {(H, W)}")
    pr = params(ops, seed, pos, H, W)
    dev = batch[spatial[0]].device
    grid = _grid(pr, dev)
    out = dict(batch)
    for c, role in targets.items():
        if c not in batch or role == "none":
            continue
        x = batch[c]
        if role in ("image", "mask", "depth", "vector_field"):
            t, back = _nchw(x, role)
            mode = "nearest" if role == "mask" else "bilinear"
            y = F.grid_sample(t.float(), grid, mode=mode, align_corners=False)
            if role == "vector_field":
                k = torch.as_tensor(np.stack([pr["sx"] * pr["fx"], pr["sy"] * pr["fy"]], 1), device=dev,
                                    dtype=torch.float32)
                y[:, 0] *= k[:, 0, None, None]
                y[:, 1] *= k[:, 1, None, None]
            if t.dtype == torch.uint8:
                y = y.round_().clamp_(0, 255).to(torch.uint8)
            elif t.dtype != torch.float32:
                y = y.to(t.dtype)
            out[c] = back(y)
        elif role in ("points", "boxes"):
            kx = torch.as_tensor(pr["sw"] / W, device=x.device, dtype=torch.float32)[:, None]
            ky = torch.as_tensor(pr["sh"] / H, device=x.device, dtype=torch.float32)[:, None]
            fxs = torch.as_tensor(pr["fx"] < 0, device=x.device)[:, None]
            fys = torch.as_tensor(pr["fy"] < 0, device=x.device)[:, None]
            sw = torch.as_tensor(pr["sw"], device=x.device, dtype=torch.float32)[:, None]
            sh = torch.as_tensor(pr["sh"], device=x.device, dtype=torch.float32)[:, None]
            x0 = torch.as_tensor(pr["x0"], device=x.device, dtype=torch.float32)[:, None]
            y0 = torch.as_tensor(pr["y0"], device=x.device, dtype=torch.float32)[:, None]
            p = x.float().clone()

            def mx(v):
                v = v * kx
                return torch.where(fxs, sw - v, v) - x0

            def my(v):
                v = v * ky
                return torch.where(fys, sh - v, v) - y0

            if role == "points":
                p[..., 0], p[..., 1] = mx(p[..., 0]), my(p[..., 1])
            else:
                a, b = mx(p[..., 0]), mx(p[..., 2])
                c_, d = my(p[..., 1]), my(p[..., 3])
                p[..., 0], p[..., 2] = torch.minimum(a, b), torch.maximum(a, b)
                p[..., 1], p[..., 3] = torch.minimum(c_, d), torch.maximum(c_, d)
            out[c] = p
        else:
            raise ValueError(f"geometric: role {role!r} of {c}")
    return out


class Geometric:
    """A pipeline map stage (Pipeline.geometric): targets {column: role} (default: the dataset's
    kinds; a plain `image` column is an image)."""

    def __init__(self, ops, targets, seed, source):
        self.ops, self.targets, self.seed, self.source = tuple(ops), targets, seed, source

    def _targets(self, batch):
        if self.targets is not None:
            return self.targets
        from forebay.kinds import kinds

        ks = kinds(self.source)
        t = {c: ks[c].role for c in batch if c in ks and ks[c].role != "none"}
        if "image" in batch and "image" not in t:
            t["image"] = "image"
        self.targets = t
        return t

    def __call__(self, batch):
        return apply(batch, self.ops, self._targets(batch), self.seed)

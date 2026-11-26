"""forebay: 300VW face clips (video units with face boxes, crop="units" with box jitter), each
frame's 68 landmarks gathered into output pixels by a .map stage, then .augment with STAR's
geometry: HFlip(0.5, pairs = 300W's mirror map) and RandomAffine(dist="normal": rotation sigma 18
degrees, scale sigma 0.1, shift sigma 0.05), landmarks as a points target (one draw per clip)."""
import json
import os

import numpy as np
import torch

import forebay as fb
from reference import FLIP_300W

GEO = (fb.HFlip(0.5, pairs=FLIP_300W), fb.RandomAffine(degrees=18, scale=0.1, translate=(0.05, 0.05), dist="normal"))


class Landmarks:
    """Map stage: batch["lmk"] float32 [B, T, 68, 2] in output pixels (from batch["frame"] / ["crop"])."""

    def __init__(self, meta, size):
        self.lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
        self.vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
        self.size = size

    def __call__(self, b):
        fr, cr = b["frame"].cpu().numpy(), b["crop"].cpu().numpy()
        pts = np.stack([self.lm[self.vids[r]][np.clip(fr[i], 0, len(self.lm[self.vids[r]]) - 1)]
                        for i, r in enumerate(b["row"])])
        pts = (pts - cr[:, None, None, :2]) * (self.size / cr[:, None, None, 2:3])
        out = dict(b)
        out["lmk"] = torch.as_tensor(pts.astype(np.float32), device=b["video"].device)
        return out


def pipeline(uri, meta, batch=8, frames=8, size=256, jitter=(0.1, 0.05), seed=0, augment=True, decode="nvdec"):
    units = json.load(open(os.path.join(meta, "units.json")))
    table = fb.UnitTable(video=tuple(u[0] for u in units), start=tuple(u[1] for u in units),
                         end=tuple(u[2] for u in units), box=tuple(tuple(u[3]) for u in units))
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=batch, seed=seed, units=table))
         .video(frames=frames, stride=1, size=size, crop="units", crop_jitter=tuple(jitter), decode=decode)
         .map(Landmarks(meta, size)))
    if augment:
        p = p.augment(*GEO, columns=("video",), targets={"lmk": "points"})
    return p

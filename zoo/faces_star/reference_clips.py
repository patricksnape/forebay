"""STAR's augmentation on 300VW clips, as a torch dataset: frames read from the frame folders with cv2.imread, STAR's
flip, face crop and normal-drawn similarity in one matrix, one warp per frame, the landmarks through the same matrix.
STAR loads single images; the clip (8 consecutive frames under one draw) is this entry's."""
import json
import math
import os

import numpy as np
import reference as R
import torch

T, S = 8, 256


class StarClips(torch.utils.data.Dataset):
    def __init__(self, meta):
        self.meta, self.units = meta, json.load(open(os.path.join(meta, "units.json")))
        self.vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
        self.lm = None
        perm = np.arange(68)
        for a, b in R.FLIP_300W:
            perm[a], perm[b] = b, a
        self.perm = perm

    def __len__(self):
        return len(self.units)

    def __getitem__(self, i):
        import cv2

        if self.lm is None:
            self.lm = dict(np.load(os.path.join(self.meta, "landmarks.npz")))
        cv2.setNumThreads(1)
        rng = np.random.default_rng()
        v, t0, t1, box = self.units[i]
        name = self.vids[v]
        f0, f1 = int(round(t0 * 25)), int(round(t1 * 25))
        s0 = int(rng.integers(f0, max(f0 + 1, f1 - T + 1)))
        x0, y0, x1, y1 = box
        size = max(x1 - x0, y1 - y0) * (1 + 0.1 * rng.uniform(-1, 1))
        cx = (x0 + x1) / 2 + 0.05 * size * rng.uniform(-1, 1)
        cy = (y0 + y1) / 2 + 0.05 * size * rng.uniform(-1, 1)
        frames = [cv2.imread(os.path.join(self.meta, "frames", name, f"{s0 + j:06d}.jpg"), cv2.IMREAD_COLOR)
                  for j in range(T)]
        h, w = frames[0].shape[:2]
        lmk = self.lm[name][s0:s0 + T].astype(np.float64)
        flip = rng.random() < 0.5
        if flip:  # STAR Flip: mirror the source, swap the landmark pairs, x' = w - 1 - x
            lmk = lmk[:, self.perm]
            lmk[..., 0] = w - 1 - lmk[..., 0]
            cx = w - 1 - cx
        k = (S - 1) / size  # crop: face centre -> output centre (align_corners)
        crop = np.array([[k, 0, (S - 1) / 2 - k * cx], [0, k, (S - 1) / 2 - k * cy], [0, 0, 1.0]])
        a, sc = rng.normal(0, math.pi / 180 * 18), rng.normal(1, 0.1)
        sh = rng.normal(0, 0.05, 2) * (S - 1)
        c, s_ = math.cos(a) * sc, math.sin(a) * sc
        o = (S - 1) / 2
        geo = np.array([[c, -s_, o - c * o + s_ * o + sh[0]], [s_, c, o - s_ * o - c * o + sh[1]], [0, 0, 1.0]])
        M = geo @ crop
        pts = lmk @ M[:2, :2].T + M[:2, 2]
        return self.warp(frames, flip, M, S), torch.from_numpy(pts.astype(np.float32))

    def warp(self, frames, flip, M, size):
        import cv2

        if flip:
            frames = [np.fliplr(f).copy() for f in frames]  # (as STAR's Flip)
        out = np.stack([cv2.warpAffine(f, M[:2], (size, size), flags=cv2.INTER_LINEAR) for f in frames])
        return torch.from_numpy(np.ascontiguousarray(out[..., ::-1])).permute(0, 3, 1, 2).float() / 255

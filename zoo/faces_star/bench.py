"""Throughput, face-alignment clips (300VW, 8 frames x 256^2, STAR augmentation, B 8): a STAR-style
clip dataset (cv2.imread per frame from the frame folders, flip with the 300W pairs + face crop +
normal-drawn similarity composed into one matrix, cv2.warpAffine per frame, landmarks through the
same matrix) in a torch DataLoader (best num_workers) vs forebay on the videos (video units with
face boxes, NVDEC or hybrid NVDEC + CPU decode, landmark map, augment HFlip(pairs) +
RandomAffine(normal)). (The canonical reads frames pre-extracted as JPEGs; forebay decodes the
videos.) Both deliver float
clips [8, 8, 3, 256, 256] and landmarks [8, 8, 68, 2] on the GPU.
python zoo/faces_star/bench.py VIDEO_LANCE META_DIR"""
import json
import math
import os
import sys

import numpy as np

import forebay
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import prepare  # noqa: E402
import reference as R  # noqa: E402

uri, meta = (sys.argv[1:3] + [None, None])[:2]
B, T, S = 8, 8, 256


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
            frames = [f[:, ::-1] for f in frames]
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
        out = np.stack([cv2.warpAffine(np.ascontiguousarray(f), M[:2], (S, S), flags=cv2.INTER_LINEAR) for f in frames])
        pts = lmk @ M[:2, :2].T + M[:2, 2]
        return (torch.from_numpy(np.ascontiguousarray(out[..., ::-1])).permute(0, 3, 1, 2).float() / 255,
                torch.from_numpy(pts.astype(np.float32)))


def canonical(workers):
    dl = torch.utils.data.DataLoader(StarClips(meta), batch_size=B, shuffle=True, num_workers=workers,
                                     pin_memory=True, drop_last=True, prefetch_factor=2)

    def gen():
        while True:
            for x, p in dl:
                yield x.cuda(non_blocking=True), p.cuda(non_blocking=True)
    return gen()


def forebay_run(pipe, column="video"):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b[column], b["lmk"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    w, _ = _bench.best_workers(canonical, options=(4, 8, 12), batches=20, warm=4)
    prepare.main(meta)
    fbp = L.pipeline(uri, meta, batch=B, frames=T, size=S)
    hyb = L.pipeline(uri, meta, batch=B, frames=T, size=S, decode=forebay.VideoDecode.HYBRID)
    pre = L.pipeline_precrop(os.path.join(meta, "lance-precrop"), meta, batch=B, frames=T, size=S)
    jpg = L.pipeline_frames(os.path.join(meta, "lance-jpeg"), meta, batch=B, frames=T, size=S)
    _bench.compare("faces_star", {f"STAR clip loader (workers {w})": lambda: canonical(w),
                                  "forebay (videos, NVDEC)": forebay_run(fbp),
                                  "forebay (videos, hybrid NVDEC + CPU)": forebay_run(hyb),
                                  "forebay primed: per-track cropped videos (hybrid)": forebay_run(pre),
                                  "forebay on STAR's JPEG frames (image clips)": forebay_run(jpg, "image")},
                   batches=40, warm=6)
    _bench.profile("faces_star", "forebay videos", fbp)
    _bench.profile("faces_star", "forebay hybrid", hyb)
    _bench.profile("faces_star", "forebay precrop", pre)
    _bench.profile("faces_star", "forebay frames", jpg)

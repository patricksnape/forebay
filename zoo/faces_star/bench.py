"""Throughput, face-alignment clips (300VW, 8 frames x 256^2, STAR augmentation, B 8): a STAR-style
clip dataset (cv2.imread per frame from the frame folders, flip with the 300W pairs + face crop +
normal-drawn similarity composed into one matrix, cv2.warpAffine per frame, landmarks through the
same matrix) in a torch DataLoader (best num_workers) vs forebay on the videos (video units with
face boxes, NVDEC or hybrid NVDEC + CPU decode, landmark map, augment HFlip(pairs) +
RandomAffine(normal)). (The original reads frames pre-extracted as JPEGs; forebay decodes the
videos.) Both deliver float
clips [8, 8, 3, 256, 256] and landmarks [8, 8, 68, 2] on the GPU.
python zoo/faces_star/bench.py VIDEO_LANCE META_DIR"""
import os
import sys

import forebay
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import prepare  # noqa: E402
import reference_optimized as O  # noqa: E402
from reference_clips import S, StarClips, T  # noqa: E402

uri, meta = (sys.argv[1:3] + [None, None])[:2]
B = 8


def original(workers, prefetch):
    dl = torch.utils.data.DataLoader(StarClips(meta), batch_size=B, shuffle=True, num_workers=workers,
                                     pin_memory=True, drop_last=True, prefetch_factor=prefetch, persistent_workers=True)

    def gen():
        while True:
            for x, p in dl:
                yield x.cuda(non_blocking=True), p.cuda(non_blocking=True)
    return gen()


def forebay_run(pipe, column="video"):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b[column], b["lmk"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    prepare.main(meta)
    _bench.warm(os.path.join(meta, "frames"), uri)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, warm=4, own=(16, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(meta, B, w, p), warm=4)
    fbp = L.pipeline(uri, meta, batch=B, frames=T, size=S)
    nvd = L.pipeline(uri, meta, batch=B, frames=T, size=S, decode=forebay.VideoDecode.NVDEC)
    only = {"forebay default, NVDEC only": forebay_run(nvd)} if _bench.has_nvdec() else {}
    pre = L.pipeline_precrop(os.path.join(meta, "lance-precrop"), meta, batch=B, frames=T, size=S)
    jpg = L.pipeline_frames(os.path.join(meta, "lance-jpeg"), meta, batch=B, frames=T, size=S)
    _bench.compare("faces_star", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(fbp),
                                  _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(fbp))),
                                  # (primed: per-track cropped videos, tuned)
                                  _bench.PRIMED: forebay_run(_bench.tuned(pre)),
                                  **only,
                                  "forebay default on the JPEG frames": forebay_run(jpg, "image")},
                   warm=6, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
                   missing={} if only else {"forebay default, NVDEC only": _bench.NO_NVDEC})
    _bench.profile("faces_star", "forebay default", fbp)
    _bench.profile("faces_star", "forebay precrop", pre)
    _bench.profile("faces_star", "forebay frames", jpg)

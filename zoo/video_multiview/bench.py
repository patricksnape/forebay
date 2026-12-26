"""Throughput, test-time multi-view video (K400 val, 5 clips x 3 crops of 16 frames at stride 4,
2 videos = 30 views per batch): an mmaction2-style loader (decord VideoReader per video,
SampleFrames test_mode indices, cv2 Resize(-1, 224), ThreeCrop; a torch DataLoader at its best
num_workers) vs forebay on the mp4 files in place (forebay.index.files: sidecar media indexes) vs forebay on
the ingested dataset. All deliver uint8 views [30, 16, 3, 224, 224] on the GPU.
python zoo/video_multiview/bench.py MP4_DIR INDEX_DIR K400_LANCE"""
import glob
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402

import forebay  # noqa: E402
import reference as R  # noqa: E402
import reference_optimized as O  # noqa: E402


mp4s, index_dir, lance_uri = (sys.argv[1:4] + [None] * 3)[:3]
V = 2
files = sorted(glob.glob(os.path.join(mp4s, "*.mp4")))


class MultiView(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import cv2
        import decord

        cv2.setNumThreads(1)
        vr = decord.VideoReader(self.files[i], num_threads=1)
        idx = R.test_clips(len(vr), 16, 4, 5)
        frames = vr.get_batch(sorted(set(idx.reshape(-1).tolist()))).asnumpy()
        pos = {f: k for k, f in enumerate(sorted(set(idx.reshape(-1).tolist())))}
        h, w = frames.shape[1:3]
        s = 224 / min(w, h)
        rw, rh = int(w * s + 0.5), int(h * s + 0.5)
        res = np.stack([cv2.resize(f, (rw, rh), interpolation=cv2.INTER_LINEAR) for f in frames])
        views = []
        for clip in idx:
            c = res[[pos[f] for f in clip]]
            step = ((rw if rh == 224 else rh) - 224) // 2
            for d in (0, 2 * step, step):
                views.append(c[:, :, d:d + 224] if rh == 224 else c[:, d:d + 224])
        return torch.from_numpy(np.stack(views)).permute(0, 1, 4, 2, 3)  # [15, 16, 3, 224, 224]


def original(workers, prefetch):
    dl = torch.utils.data.DataLoader(MultiView(files), batch_size=V, shuffle=True, num_workers=workers,
                                     pin_memory=True, drop_last=True, prefetch_factor=prefetch, persistent_workers=True)

    def gen():
        while True:
            for x in dl:
                yield (x.reshape(-1, *x.shape[2:]).cuda(non_blocking=True),)
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield (b["video"],)
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    if not os.path.exists(os.path.join(index_dir, "_forebay")):

        forebay.index.files(index_dir, os.path.join(mp4s, "*.mp4"), column="media")
    _bench.warm(mp4s)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, warm=3, own=(8, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(files, V, w, p), warm=3)
    nvdec = forebay.VideoDecode.NVDEC
    asis, asis_nvdec, ing = L.pipeline(index_dir, V), L.pipeline(index_dir, V, decode=nvdec), L.pipeline(lance_uri, V)
    only = {"forebay default, NVDEC only": forebay_run(asis_nvdec)} if _bench.has_nvdec() else {}
    tuned = _bench.tuned(asis)
    _bench.compare("video_multiview", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(asis),
                                       _bench.TUNED: forebay_run(tuned),
                                       **only,
                                       "forebay default, ingested": forebay_run(ing)},
                   warm=4, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
                   missing={_bench.PRIMED: "a dataset primed for these views has not been made",
                            **({} if only else {"forebay default, NVDEC only": _bench.NO_NVDEC})})
    _bench.profile("video_multiview", "forebay default", asis)
    if only:
        _bench.profile("video_multiview", "forebay default, NVDEC only", asis_nvdec)
    _bench.profile("video_multiview", "forebay ingested", ing)

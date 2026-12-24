"""Throughput, multi-camera driving input (Argoverse 2 Sensor val, 7 ring cameras at 1/4 resolution
(256 x 512), CBGS class-balanced sampling, B 4): mmdet3d's path ported (mmdet3d isn't installed here):
CBGSDataset._get_sample_indices (reference.py) over the samples, each sample's cameras by
LoadMultiViewImageFromFiles' decode (cv2.imread) and a cv2 bilinear resize, the previous 5 sweeps' rows
within the log; a torch DataLoader (persistent workers, best num_workers); BGR -> RGB on the GPU - vs forebay on the files in
place (Balance(multi=forebay.Multi.SUM), 7 image engines with DCT-scaled decode, the sweeps' lidar times). Both
deliver uint8 [4, 3, 256, 512] per camera on the GPU. The primed row reads a copy of the cameras at that size, in
PRIMED_DIR (made there if absent).
python zoo/av2_cbgs/bench.py DATA_DIR PRIMED_DIR (DATA_DIR from prepare.py)"""
import json
import os
import sys

import numpy as np
import torch

import forebay

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402
import reference_optimized as O  # noqa: E402
from prepare import CAMS  # noqa: E402

uri, primed_dir = sys.argv[1:3]
B, H, W = 4, 256, 512


class MultiView(torch.utils.data.Dataset):
    def __init__(self, paths, logs, indices):
        self.paths, self.logs, self.indices = paths, logs, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        import cv2

        cv2.setNumThreads(1)
        row = self.indices[i]
        ims = []
        for c in CAMS:
            im = cv2.imread(self.paths[c][row], cv2.IMREAD_COLOR)
            ims.append(cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR))
        q = row + np.arange(-5, 1)
        sweeps = np.where((q >= 0) & (self.logs[np.clip(q, 0, len(self.logs) - 1)] == self.logs[row]), q, row)
        return torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2), torch.from_numpy(sweeps)


def original(workers, prefetch, paths, logs, cats, C):
    idx = R.sample_indices(cats, C, np.random.RandomState(0))  # (one list for every epoch, as CBGSDataset)
    dl = torch.utils.data.DataLoader(MultiView(paths, logs, idx), batch_size=B, shuffle=True, num_workers=workers,
                                     pin_memory=True, drop_last=True, persistent_workers=True,
                                     prefetch_factor=prefetch)

    def gen():
        while True:
            for ims, sw in dl:
                # (BGR -> RGB on the GPU, as Det3DDataPreprocessor does)
                yield ims.cuda(non_blocking=True)[:, :, [2, 1, 0]], sw
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield (*[b[c] for c in CAMS], b["timestamp_ns"])
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    meta = json.load(open(os.path.join(uri, "av2_meta.json")))
    cats, C = meta["cats"], len(meta["names"])
    fbp = L.pipeline(uri, cats, C, batch=B)
    logs = np.asarray(fbp.plan.attributes()["log"])
    paths = {c: _bench.source_paths(uri, column=c) for c in CAMS}
    _bench.warm(*sorted({os.path.dirname(p) for c in CAMS for p in paths[c]}))
    up, up_set = _bench.best_loader(_bench.UPSTREAM, lambda w, p: original(w, p, paths, logs, cats, C), warm=4, own=(4, 2))
    idx = R.sample_indices(cats, C, np.random.RandomState(0))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(paths, logs, idx, (H, W), B, w, p), warm=4)
    primed = _bench.primed(fbp, primed_dir, codec=forebay.Codec.JPEG)
    _bench.compare("av2_cbgs", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(fbp),
                                _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(fbp))), _bench.PRIMED: forebay_run(primed)},
                   warm=6, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
    _bench.profile("av2_cbgs", "forebay default", fbp)
    _bench.profile("av2_cbgs", "forebay primed", primed)

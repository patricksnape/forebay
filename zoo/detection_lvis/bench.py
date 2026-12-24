"""Throughput, detectron2 LVIS training input (COCO val2017 + LVIS, RepeatFactor + aspect grouping,
B 16): detectron2's sampling ported (RepeatFactorTrainingSampler, AspectRatioGroupedDataset) with
its DatasetMapper's image path (PIL decode, ResizeShortestEdge((640..800 step 32), 1333, choice),
horizontal flip) in a torch DataLoader that yields lists of samples, and ImageList.from_tensors' padding (the
batch's largest, divisible by 32) on the GPU, vs reference_optimized.py, vs forebay on the JPEGs in place (RepeatFactor, Homogeneous
orientation on a window plan, crop=forebay.Crop.SHORT_EDGE). Both deliver uint8 [16, 3, H, W] padded batches.
python zoo/detection_lvis/bench.py LVIS_INDEX"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402
import reference_optimized as O  # noqa: E402

uri = (sys.argv[1:2] + [None])[0]
B = 16
SHORT = tuple(range(640, 801, 32))


def d2_shape(h, w, short, max_size=1333):
    scale = short / min(h, w)
    nh, nw = (short, scale * w) if h < w else (scale * h, short)
    if max(nh, nw) > max_size:
        k = max_size / max(nh, nw)
        nh, nw = nh * k, nw * k
    return int(nh + 0.5), int(nw + 0.5)


class Mapper(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        img = Image.open(self.paths[i]).convert("RGB")
        w, h = img.size
        nh, nw = d2_shape(h, w, int(np.random.choice(SHORT)))
        img = img.resize((nw, nh), Image.BILINEAR)  # detectron2 ResizeTransform (PIL bilinear)
        x = np.asarray(img)
        if np.random.rand() < 0.5:
            x = np.flip(x, 1)
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def mapped(xs):
    """detectron2's trivial collate: the batch is the list of its samples."""
    return xs


def image_list(xs, div=32):
    """ImageList.from_tensors: the samples, already on the GPU, copied into one zero canvas."""
    h = max(x.shape[1] for x in xs)
    w = max(x.shape[2] for x in xs)
    h, w = -(-h // div) * div, -(-w // div) * div
    out = torch.zeros(len(xs), 3, h, w, dtype=torch.uint8, device=xs[0].device)
    for i, x in enumerate(xs):
        out[i, :, :x.shape[1], :x.shape[2]].copy_(x)
    return out


class GroupedRFS(torch.utils.data.Sampler):
    def __init__(self, cats, landscape):
        self.cats, self.landscape = cats, landscape

    def __iter__(self):
        e = 0
        while True:
            b, _ = R.batches(self.cats, self.landscape, B, 1, seed=e)
            yield from b
            e += 1


def sampling():
    """(the files, the RepeatFactor + aspect-grouped batch sampler)"""
    meta = json.load(open(os.path.join(uri, "lvis_meta.json")))
    import forebay

    a = forebay.attributes(forebay.Dataset(uri))
    landscape = np.asarray([a.names["orient"][c] == "landscape" for c in a["orient"]])
    return _bench.source_paths(uri), GroupedRFS(meta["cats"], landscape)


def original(workers, prefetch):
    paths, batches = sampling()
    dl = torch.utils.data.DataLoader(Mapper(paths), batch_sampler=batches, num_workers=workers, pin_memory=True,
                                     collate_fn=mapped, prefetch_factor=prefetch)

    def gen():
        for x in dl:
            yield (image_list([s.cuda(non_blocking=True) for s in x]),)
    return gen()


def optimized(workers, prefetch):
    paths, batches = sampling()
    return O.loader(paths, lambda h, w: d2_shape(h, w, int(np.random.choice(SHORT))), batches, workers, prefetch)


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield (b["image"],)
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    _bench.warm(*sorted({os.path.dirname(p) for p in _bench.source_paths(uri)}))
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, warm=4, own=(4, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, optimized, warm=4)
    p = L.train_pipeline(uri, B)
    # Primed + tuned: images at the largest training size (short side 800, long side <= 1333) in
    # read order; the LVIS annotation sets come along (re-joined by source key).
    bk = _bench.primed(p, os.path.join(os.path.dirname(os.path.abspath(uri)), "lvis-val2017-baked"))
    _bench.compare("detection_lvis", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(p),
                                      _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(p))), _bench.PRIMED: forebay_run(bk)},
                   warm=6, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
    _bench.profile("detection_lvis", "forebay default", p)
    _bench.profile("detection_lvis", "forebay primed", bk)

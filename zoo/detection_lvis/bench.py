"""Throughput, detectron2 LVIS training input (COCO val2017 + LVIS, RepeatFactor + aspect grouping,
B 16): detectron2's sampling ported (RepeatFactorTrainingSampler, AspectRatioGroupedDataset) with
its DatasetMapper's image path (PIL decode, ResizeShortestEdge((640..800 step 32), 1333, choice),
horizontal flip) and ImageList.from_tensors padding (the batch's largest, divisible by 32) in a
torch DataLoader (best num_workers) vs forebay on the JPEGs in place (RepeatFactor, Homogeneous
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
        x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1)
        if np.random.rand() < 0.5:
            x = x.flip(-1)
        return x


def image_list(xs, div=32):
    h = max(x.shape[1] for x in xs)
    w = max(x.shape[2] for x in xs)
    h, w = -(-h // div) * div, -(-w // div) * div
    out = torch.zeros(len(xs), 3, h, w, dtype=torch.uint8)
    for i, x in enumerate(xs):
        out[i, :, :x.shape[1], :x.shape[2]] = x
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


def canonical(workers):
    meta = json.load(open(os.path.join(uri, "lvis_meta.json")))
    import forebay

    a = forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), global_batch_size=1)).image().transform(forebay.RandomResizedCrop(224), forebay.HFlip()).attributes()
    landscape = np.asarray([a.names["orient"][c] == "landscape" for c in a["orient"]])
    paths = _bench.source_paths(uri)
    dl = torch.utils.data.DataLoader(Mapper(paths), batch_sampler=GroupedRFS(meta["cats"], landscape),
                                     num_workers=workers, pin_memory=True, collate_fn=image_list, prefetch_factor=2)

    def gen():
        for x in dl:
            yield (x.cuda(non_blocking=True),)
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield (b["image"],)
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    w, _ = _bench.best_workers(canonical, options=(4, 8, 12), batches=20, warm=4)
    p = L.train_pipeline(uri, B)
    # Primed + tuned: images at the largest training size (short side 800, long side <= 1333) in
    # read order; the LVIS annotation sets come along (re-joined by source key).
    bk = _bench.primed(p, os.path.join(os.path.dirname(os.path.abspath(uri)), "lvis-val2017-baked"))
    _bench.compare("detection_lvis", {f"detectron2 mapper (workers {w})": lambda: canonical(w),
                                      "forebay as-is (JPEGs in place)": forebay_run(p),
                                      "forebay primed + tuned": forebay_run(bk)}, batches=40, warm=6)
    _bench.profile("detection_lvis", "forebay as-is", p)
    _bench.profile("detection_lvis", "forebay primed", bk)

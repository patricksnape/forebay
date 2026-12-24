"""Throughput, kohya-style SD fine-tuning input (COCO val2017 + LVIS tag captions, 13 aspect buckets
at 512^2 area, B 8): kohya sd-scripts' BaseDataset logic ported (bucket batches per epoch; per image
a Pillow decode, INTER_AREA / Lanczos resize to cover, centre trim, flip, ToTensor + Normalize(0.5, 0.5);
caption ops) in a torch DataLoader (best num_workers) vs forebay on the JPEGs in place
(forebay.index.table: aspect buckets, crop=forebay.Crop.COVER, forebay.Text ops, Normalize). Both deliver float [8, 3, h, w]
bucket batches and captions.
python zoo/sd_kohya/bench.py DATA_DIR"""
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as K  # noqa: E402
import reference_optimized as O  # noqa: E402

import forebay  # noqa: E402

uri = (sys.argv[1:2] + [None])[0]
B = 8


class KohyaDataset(torch.utils.data.Dataset):
    def __init__(self, paths, caps):
        self.paths, self.caps = paths, caps

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2
        from PIL import Image

        cv2.setNumThreads(1)
        with Image.open(self.paths[i]) as f:  # (kohya's load_image)
            img = np.array(f.convert("RGB"), np.uint8)
        bucket, resized = K.select_bucket(L.RESOS, img.shape[1], img.shape[0])
        img = K.trim_and_resize(img, bucket, resized)
        if random.random() < 0.5:
            img = img[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255
        return (x - 0.5) / 0.5, K.process_caption(self.caps[i])


class BucketBatches(torch.utils.data.Sampler):
    def __init__(self, kid, reps):
        self.kid, self.reps, self.epoch = kid, reps, 0

    def __iter__(self):
        while True:
            for _, b in K.epoch_batches(list(self.kid), list(self.reps), B, seed=0, epoch=self.epoch):
                yield b
            self.epoch += 1


def collate(items):
    return torch.stack([x for x, _ in items]), [c for _, c in items]


def source():
    """(the files, their captions, kohya's bucket batches)"""
    from forebay.text import column_strings

    a = forebay.attributes(forebay.Dataset(uri))
    kid = L.kohya_buckets(a.values)
    reps = [L.REPEATS[a.names["subset"][c]] for c in a.values["subset"]]
    return _bench.source_paths(uri), column_strings(forebay.Dataset(uri), "caption"), BucketBatches(kid, reps)


def original(workers, prefetch):
    paths, caps, batches = source()
    dl = torch.utils.data.DataLoader(KohyaDataset(paths, caps), batch_sampler=batches, num_workers=workers,
                                     pin_memory=True, collate_fn=collate, prefetch_factor=prefetch)

    def gen():
        for x, c in dl:
            yield x.cuda(non_blocking=True), c
    return gen()


def optimized(workers, prefetch):
    paths, caps, batches = source()
    return O.loader(paths, caps, L.RESOS, batches, workers, prefetch)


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
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, warm=5, own=(8, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, optimized, warm=5)
    norm = forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    pipe = L.pipeline(uri, B).transform(norm)
    # Primed + tuned: the images in read order at the buckets' resolution (headroom for the crops);
    # captions and annotation sets come along.
    bk = _bench.primed(L.pipeline(uri, B), os.path.join(os.path.dirname(os.path.abspath(uri)), "kohya-lvis-baked"))
    bk = bk.transform(norm)
    _bench.compare("sd_kohya", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(pipe),
                                _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(pipe))), _bench.PRIMED: forebay_run(bk)},
                   warm=8, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
    _bench.profile("sd_kohya", "forebay default", pipe)
    _bench.profile("sd_kohya", "forebay primed", bk)

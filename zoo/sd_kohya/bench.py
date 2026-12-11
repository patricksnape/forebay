"""Throughput, kohya-style SD fine-tuning input (COCO val2017 + LVIS tag captions, 13 aspect buckets
at 512^2 area, B 8): kohya sd-scripts' BaseDataset logic ported (bucket batches per epoch; per image
cv2.imread, INTER_AREA / Lanczos resize to cover, centre trim, flip, ToTensor + Normalize(0.5, 0.5);
caption ops) in a torch DataLoader (best num_workers) vs forebay on the JPEGs in place
(index_table: aspect buckets, crop=forebay.Crop.COVER, .text ops, Normalize). Both deliver float [8, 3, h, w]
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

import forebay  # noqa: E402

uri = (sys.argv[1:2] + [None])[0]
B = 8


class KohyaDataset(torch.utils.data.Dataset):
    def __init__(self, paths, sizes, caps, kid):
        self.paths, self.sizes, self.caps, self.kid = paths, sizes, caps, kid

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import cv2

        cv2.setNumThreads(1)
        img = cv2.imread(self.paths[i], cv2.IMREAD_COLOR)[..., ::-1]
        bucket, resized = K.select_bucket(L.RESOS, img.shape[1], img.shape[0])
        img = K.trim_and_resize(np.ascontiguousarray(img), bucket, resized)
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


def canonical(workers):
    a = forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), global_batch_size=1)).image().transform(forebay.RandomResizedCrop(224), forebay.HFlip()).attributes()
    kid = L.kohya_buckets(a.values)
    reps = [L.REPEATS[a.names["subset"][c]] for c in a.values["subset"]]
    paths = _bench.source_paths(uri)
    from forebay.text import column_strings

    caps = column_strings(forebay.Dataset(uri), "caption")
    ds = KohyaDataset(paths, None, caps, kid)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=BucketBatches(kid, reps), num_workers=workers,
                                     pin_memory=True, collate_fn=collate, prefetch_factor=2)

    def gen():
        for x, c in dl:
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
    w, _ = _bench.best_workers(canonical, options=(4, 8, 12), batches=30, warm=5)
    pipe = L.pipeline(uri, B).transform(forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    # Primed + tuned: the images in read order at the buckets' resolution (headroom for the crops);
    # captions and annotation sets come along.
    bk = _bench.primed(L.pipeline(uri, B), os.path.join(os.path.dirname(os.path.abspath(uri)), "kohya-lvis-baked"))
    bk = bk.transform(forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
    _bench.compare("sd_kohya", {f"kohya dataset (workers {w})": lambda: canonical(w),
                                "forebay as-is (JPEGs in place)": forebay_run(pipe),
                                "forebay primed + tuned": forebay_run(bk)}, batches=60, warm=8)
    _bench.profile("sd_kohya", "forebay as-is", pipe)
    _bench.profile("sd_kohya", "forebay primed", bk)

"""Throughput, CINIC-10 image classification from its Lance release (32 x 32 PNG, B 64, the recipe's
batch): the lance-deeplearning-recipes loader (a Lance `take` per item, PIL, torchvision flip and
Normalize, in a torch DataLoader at its best num_workers) vs forebay on the same Lance dataset indexed
in place (nothing copied) vs forebay primed for the pipeline + tuned. All deliver normalised float32
[64, 3, 32, 32] + class indices on the GPU.
python zoo/cinic10_lance/bench.py CINIC_LANCE BAKE_DIR"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench  # noqa: E402

import forebay  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

uri, bake_dir = sys.argv[1:3]
B = 64


def original(workers, prefetch):
    ds = reference.CustomImageDataset(reference.CLASSES, uri, transform=reference.transform_train)
    dl = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=True, num_workers=workers,
                                     pin_memory=True, prefetch_factor=prefetch if workers else None,
                                     persistent_workers=workers > 0)

    def gen():
        while True:
            for x, y in dl:
                yield x.cuda(non_blocking=True), y.cuda(non_blocking=True)
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["label"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":  # (the optimized loader's workers are spawned: Lance is not fork-safe)
    if not os.path.exists(os.path.join(uri, "_forebay")):
        forebay.index.lance(uri, uri, blobs=["image"], columns=["label", "filename"])
    asis = forebay_loader.pipeline(uri, batch=B)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(0, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(uri, B, w, p))
    primed = _bench.primed(asis, bake_dir)
    _bench.compare("cinic10_lance", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(asis),
                                     _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))), _bench.PRIMED: forebay_run(primed)},
                   settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
    _bench.profile("cinic10_lance", "forebay default", asis)
    _bench.profile("cinic10_lance", "forebay primed", primed)

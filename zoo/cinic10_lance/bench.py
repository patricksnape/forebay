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

uri, bake_dir = sys.argv[1:3]
B = 64


def canonical(workers):
    ds = reference.CustomImageDataset(reference.CLASSES, uri, transform=reference.transform_train)
    dl = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=True, num_workers=workers,
                                     pin_memory=True, prefetch_factor=4 if workers else None,
                                     persistent_workers=workers > 0)

    def gen():
        for x, y in dl:
            yield x.cuda(non_blocking=True), y.cuda(non_blocking=True)
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["label"]
        finally:
            it.close()
    return gen


if not os.path.exists(os.path.join(uri, "_forebay")):
    forebay.lance.build_manifest(uri, blobs=["image"], columns=["label", "filename"])
asis = forebay_loader.pipeline(uri, batch=B)
w, _ = _bench.best_workers(canonical)
primed = _bench.primed(asis, bake_dir)
_bench.compare("cinic10_lance", {f"recipe (Lance take + PIL, workers {w})": lambda: canonical(w),
                                 "forebay as-is (Lance, in place)": forebay_run(asis),
                                 "forebay primed + tuned": forebay_run(primed)})
_bench.profile("cinic10_lance", "forebay as-is", asis)
_bench.profile("cinic10_lance", "forebay primed", primed)

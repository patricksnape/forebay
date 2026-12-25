"""Throughput of DINOv2's input (ImageNet-500 train JPEG folder, B 64: 128 global crops of 224, 512 local crops of 96,
block masks): the project's own loader vs an optimized torch loader vs forebay on the folder as it is vs forebay primed
and tuned. All deliver normalised float32 crops and the masks on the GPU; upstream casts to half in its collate.
python zoo/ssl_dinov2/bench.py IMAGE_FOLDER INDEX_DIR BAKE_DIR DINOV2_DIR"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402

folder, index_dir, bake_dir, clone = sys.argv[1:5]
reference.use(clone)
B = 64


def batch(crops, local, masks):
    """One batch by image, (B, 2, ...) and (B, 8, ...): the rates count images."""
    return crops.unflatten(0, (2, B)).transpose(0, 1), local.unflatten(0, (8, B)).transpose(0, 1), masks


def optimized(workers, prefetch):
    for b in O.loader(folder, B, workers, prefetch):
        yield batch(*b)


def original(workers, prefetch):
    dl = reference.loader(folder, B, workers, prefetch, torch.half)

    def gen():
        for b in dl:
            yield batch(*(b[k].cuda(non_blocking=True)
                          for k in ("collated_global_crops", "collated_local_crops", "collated_masks")))
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield batch(torch.cat([b["global1"], b["global2"]]), torch.cat([b[n] for n in L.LOCAL]),
                            torch.cat([b["global1_mask"], b["global2_mask"]]))
        finally:
            it.close()
    return gen


if not os.path.exists(os.path.join(index_dir, "_forebay")):
    forebay.index.files(index_dir, os.path.join(folder, "*/*.jpg"), fields_from_path=forebay.index.PARENT)
asis = L.pipeline(index_dir, B)
up, up_set = _bench.best_loader(_bench.UPSTREAM, original, batch_gb=0.07, own=(10, 2))
opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, optimized, batch_gb=0.04)
primed = _bench.primed(asis, bake_dir)
_bench.compare("ssl_dinov2", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(asis),
                              _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))),
                              _bench.PRIMED: forebay_run(primed)},
               settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
_bench.profile("ssl_dinov2", "forebay default", asis)
_bench.profile("ssl_dinov2", "forebay primed", primed)

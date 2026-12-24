"""Throughput, timm ImageNet recipe (ImageNet-500 train JPEG folder, B 256): timm's
own loader as its train.py builds it (create_loader over an ImageFolder, best num_workers: uint8 batches mixed by
FastCollateMixup in the workers, normalised and erased on the GPU by its PrefetchLoader), vs
forebay on the folder as-is vs primed + tuned. All deliver normalised float32 [256, 3, 224, 224] and
soft targets [256, C] on the GPU.
python zoo/image_cls_timm/bench.py IMAGE_FOLDER INDEX_DIR BAKE_DIR"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

folder, index_dir, bake_dir = sys.argv[1:4]
B = 256
C = len([d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))])


def original(workers, prefetch):
    dl = reference.loader(folder, B, workers, prefetch, C)

    def gen():
        while True:
            yield from dl
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["target"]
        finally:
            it.close()
    return gen


if not os.path.exists(os.path.join(index_dir, "_forebay")):
    import forebay

    forebay.index.files(index_dir, os.path.join(folder, "*/*.jpg"), fields_from_path=forebay.index.PARENT)
asis = L.pipeline(index_dir, batch=B, num_classes=C)
up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(4, 2))
opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(folder, B, w, p, C))
primed = _bench.primed(asis, bake_dir)
_bench.compare("image_cls_timm", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(asis),
                                  _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))), _bench.PRIMED: forebay_run(primed)},
               settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
_bench.profile("image_cls_timm", "forebay default", asis)
_bench.profile("image_cls_timm", "forebay primed", primed)

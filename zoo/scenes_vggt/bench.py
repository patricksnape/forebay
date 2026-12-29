"""Throughput of VGGT's input (20 WildRGB-D scenes, 640 x 480 PNG images and 16-bit depth; 2 to 24 frames of a scene, 48
images a step, 518 pixels wide): the project's own loader vs an optimized torch loader vs forebay on the files as they
are vs forebay primed and tuned. All deliver images, depth, cameras, 3D points and masks on the GPU.
python zoo/scenes_vggt/bench.py SCENES_DIR INDEX_DIR BAKE_DIR VGGT_DIR"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

import forebay_loader as L  # noqa: E402

scenes, index_dir, bake_dir, clone = sys.argv[1:5]
reference.use(clone)


def images(tensors):
    """One batch by image, [scenes x frames, ...]: the rates count images."""
    return [t.flatten(0, 1) for t in tensors]


def original(workers, prefetch):
    dl = reference.loader(scenes, workers, prefetch)

    def gen():
        for b in dl:
            yield images(b[k].cuda(non_blocking=True) for k in reference.KEYS)
    return gen()


def optimized(workers, prefetch):
    for b in O.loader(scenes, workers, prefetch):
        yield images(b)


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield images(b[k] for k in ("image", "depth_m", "K", "extrinsic", "camera_points", "world_points", "valid"))
        finally:
            it.close()
    return gen


asis = L.pipeline(index_dir)
up, up_set = _bench.best_loader(_bench.UPSTREAM, original, batch_gb=0.4, own=(8, 2))
opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, optimized, batch_gb=0.05)
primed = _bench.primed(asis, bake_dir)
_bench.compare("scenes_vggt", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(asis),
                               _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))),
                               _bench.PRIMED: forebay_run(primed)},
               settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
_bench.profile("scenes_vggt", "forebay default", asis)
_bench.profile("scenes_vggt", "forebay primed", primed)

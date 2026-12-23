"""Throughput, face alignment on WFLW (STAR / RwSa training data, 256^2, B 32): RwSa's own
AlignmentDataset in a torch DataLoader, without the edge-map labels that the other rows do not make either (a row
of its own has them), vs reference_optimized.py, vs forebay
(face box decode from the JPEG, the whole augmentation in the fused kernels, heatmaps on the GPU).
All deliver float images [32, 3, 256, 256] (BGR, [-1, 1]) and heatmaps [32, 98, 64, 64] on the GPU.
python zoo/landmarks_rwsa/bench.py DATASET META_DIR RWSA_REPO TRAIN_TSV IMAGE_DIR"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import prepare  # noqa: E402
import reference as R  # noqa: E402
import reference_optimized as O  # noqa: E402

uri, meta, repo, tsv, image_dir = sys.argv[1:6]
prepare.faces(uri, meta)  # (the region set `faces`, written once)
B = 32
R.env()


def canonical(workers, prefetch, edge_maps=False):
    ds = R.dataset(repo, tsv, image_dir, train=True, edge_maps=edge_maps)
    dl = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True, persistent_workers=True, prefetch_factor=prefetch)

    def gen():
        while True:
            for s in dl:
                labels = s["label"][1:] if edge_maps else s["label"][1:2]
                yield (s["data"].cuda(non_blocking=True), *[x.cuda(non_blocking=True) for x in labels])
    return gen()


def forebay_run(pipe, extra=()):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield (b["image"], b["heatmap"], *[b[k] for k in extra])
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    _bench.warm(image_dir, uri)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, canonical, warm=6, own=(16, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(
        R.dataset(repo, tsv, image_dir, train=True), B, w, p), warm=6)
    fbp = L.pipeline(uri, meta, batch=B)
    fbc = L.pipeline(uri, meta, batch=B, contours=True)
    fbt = _bench.tuned(fbp)
    _bench.compare("landmarks_rwsa", {
        _bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(fbp), _bench.TUNED: forebay_run(fbt),
        "upstream default + edge maps": lambda: canonical(up_set["num_workers"], up_set["prefetch_factor"], True),
        "forebay default + contour heatmaps": forebay_run(fbc, ("contour",)),
    }, warm=6, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
        missing={_bench.PRIMED: "the face boxes are in source pixels, which a downscaling prime would move"})
    _bench.profile("landmarks_rwsa", "forebay default", fbp)
    _bench.profile("landmarks_rwsa", "forebay tuned", fbt)

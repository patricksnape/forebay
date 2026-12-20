"""Throughput, face alignment on WFLW (STAR / RwSa training data, 256^2, B 32): RwSa's own
AlignmentDataset in a torch DataLoader (best num_workers; its bit-exact fast labels and one OpenCV
thread per worker, as its training scripts set) with and without its edge-map labels, vs forebay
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

uri, meta, repo, tsv, image_dir = sys.argv[1:6]
prepare.faces(uri, meta)  # (the region set `faces`, written once)
B = 32
R.env()


def canonical(workers, edge_maps=True):
    ds = R.dataset(repo, tsv, image_dir, train=True, edge_maps=edge_maps)
    dl = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True)

    def gen():
        while True:
            for s in dl:
                yield (s["data"].cuda(non_blocking=True), s["label"][1].cuda(non_blocking=True),
                       s["label"][2].cuda(non_blocking=True))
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
    w, _ = _bench.best_workers(canonical, options=(4, 8, 12), batches=30, warm=6)
    fbp = L.pipeline(uri, meta, batch=B)
    fbc = L.pipeline(uri, meta, batch=B, contours=True)
    # Tuned (no prime: the face boxes are in source pixels, which a downscaling prime would move).
    fbt = _bench.tuned(fbp)
    _bench.compare("landmarks_rwsa", {
        f"RwSa AlignmentDataset, heatmaps + edge maps (workers {w})": lambda: canonical(w),
        f"RwSa AlignmentDataset, heatmaps only (workers {w})": lambda: canonical(w, edge_maps=False),
        "forebay (face box decode, fused augment, GPU heatmaps)": forebay_run(fbp),
        "forebay + contour heatmaps": forebay_run(fbc, ("contour",)),
        "forebay tuned": forebay_run(fbt),
    }, batches=60, warm=6)
    _bench.profile("landmarks_rwsa", "forebay", fbp)
    _bench.profile("landmarks_rwsa", "forebay tuned", fbt)

"""Throughput, 3D patches (MSD Spleen, 8 volumes, 96^3, pos 1 / neg 1, 4 per volume): MONAI's
tutorial pipeline (CacheDataset: LoadImaged + EnsureChannelFirstd + ScaleIntensityRanged cached
in RAM, RandCropByPosNegLabeld per draw, DataLoader at its best num_workers, 2 volumes x 4 patches
per batch) vs forebay patches on the ingested volumes (FBVI: forebay cannot read NIfTI in place, a
gap) with and without the window plan (each volume read once for its 4 patches). All deliver
float32 image [8, 1, 96, 96, 96] + label patches on the GPU.
python zoo/medical_monai/bench.py TASK09_SPLEEN VOLUMES_DIR"""
import os
import sys


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

import forebay  # noqa: E402

task, vols = sys.argv[1:3]
B = 8


def files():
    from forebay.tools.ingest_volumes import msd_cases

    return [{"image": a, "label": b} for a, b, _ in list(msd_cases(task))[:8]]


def canonical(workers, prefetch):
    from monai.data import CacheDataset, DataLoader

    ds = CacheDataset(files(), reference.transforms(), cache_rate=1.0, num_workers=4, progress=False)
    # (an epoch is 4 batches: restarting the workers would dominate)
    dl = DataLoader(ds, batch_size=B // 4, shuffle=True, num_workers=workers, pin_memory=True,
                    persistent_workers=True, prefetch_factor=prefetch)

    def gen():
        while True:
            for b in dl:
                yield b["image"].as_tensor().cuda(non_blocking=True), b["label"].as_tensor().cuda(non_blocking=True)
    return gen()


def pipeline(window):
    if not window:
        return L.pipeline(os.path.join(vols, "spleen8-thr"), batch=B)
    plan = forebay.Plan(forebay.Dataset(os.path.join(vols, "spleen8-thr")), global_batch_size=B, seed=0,
                        window=forebay.StorageWindow(reuse=4, pool_mb=1024, block_mb=64), units=L.BOXES)
    return forebay.Pipeline(plan, *L.SOURCES)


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


if __name__ == "__main__":
    up, up_set = _bench.best_loader(_bench.UPSTREAM, canonical, warm=4, own=(4, 2))
    plain, win = pipeline(False), pipeline(True)
    _bench.compare("medical_monai", {_bench.UPSTREAM: up, _bench.OPTIMIZED: lambda: O.loader(files(), B // 4),
                                     _bench.DEFAULT: forebay_run(plain), _bench.TUNED: forebay_run(_bench.tuned(plain)),
                                     "forebay default + window plan": forebay_run(win)}, warm=6,
                   settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: dict(num_workers=0)},
                   missing={_bench.PRIMED: "forebay reads ingested volumes: every forebay row's data is prepared"})
    _bench.profile("medical_monai", "forebay default", plain)
    _bench.profile("medical_monai", "forebay window", win)

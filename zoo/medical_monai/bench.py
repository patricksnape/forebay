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

import forebay  # noqa: E402

task, vols = sys.argv[1:3]
B = 8


def canonical(workers):
    from monai.data import CacheDataset, DataLoader
    from monai.transforms import (Compose, EnsureChannelFirstd, LoadImaged, RandCropByPosNegLabeld,
                                  ScaleIntensityRanged, SpatialPadd)

    from forebay.tools.ingest_volumes import msd_cases

    files = [{"image": a, "label": b} for a, b, _ in list(msd_cases(task))[:8]]
    tf = Compose([LoadImaged(keys=["image", "label"]), EnsureChannelFirstd(keys=["image", "label"]),
                  ScaleIntensityRanged(keys=["image"], a_min=-57, a_max=164, b_min=0.0, b_max=1.0, clip=True),
                  RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=(96, 96, 96),
                                         pos=1, neg=1, num_samples=4, image_key="image", image_threshold=0,
                                         allow_smaller=True),
                  # (a case 95 slices deep: cropped smaller, then zero-padded to 96^3 as forebay's
                  # pad_value 0 does, so batches collate)
                  SpatialPadd(keys=["image", "label"], spatial_size=(96, 96, 96))])
    ds = CacheDataset(files, tf, cache_rate=1.0, num_workers=4, progress=False)
    dl = DataLoader(ds, batch_size=B // 4, shuffle=True, num_workers=workers, pin_memory=True,
                    persistent_workers=workers > 0)  # (an epoch is 4 batches: restarting workers would dominate)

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
    w, _ = _bench.best_workers(canonical, options=(2, 4, 8), warm=4)
    plain, win = pipeline(False), pipeline(True)
    _bench.compare("medical_monai", {f"MONAI CacheDataset (workers {w})": lambda: canonical(w),
                                     "forebay (ingested volumes)": forebay_run(plain),
                                     "forebay + window plan": forebay_run(win)}, warm=6)
    _bench.profile("medical_monai", "forebay plain", plain)
    _bench.profile("medical_monai", "forebay window", win)

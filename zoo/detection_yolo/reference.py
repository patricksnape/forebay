"""ultralytics' own training loader, imported: build_yolo_dataset and build_dataloader with the default training
hyperparameters (Mosaic 1.0, RandomPerspective translate 0.1 scale 0.5, RandomHSV, fliplr 0.5; cache off).

Upstream (README.md links each line, and says where this differs):
https://github.com/ultralytics/ultralytics/tree/3a31e32f2e254a13f86ea274d6331e19d0cb4d47
"""
import os


def dataset(ydir, batch, workers=8, imgsz=640, cache=False):
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_yolo_dataset
    from ultralytics.utils import DEFAULT_CFG

    cfg = get_cfg(DEFAULT_CFG, {"imgsz": imgsz, "workers": workers, "cache": cache})
    # (no Albumentations: ultralytics adds its blur, gray and CLAHE at p=0.01 only where that optional package is
    # installed, and forebay's batch does not have them)
    cfg.augmentations = []
    data = {"names": {i: str(i) for i in range(1203)}, "nc": 1203, "channels": 3}
    return build_yolo_dataset(cfg, os.path.join(ydir, "images", "train"), batch, data, mode="train")


def loader(ds, batch, workers, prefetch=4):
    from ultralytics.data.build import build_dataloader

    # (its InfiniteDataLoader keeps the workers; it caps them at the CPUs and fixes prefetch_factor at 4)
    dl = build_dataloader(ds, batch, workers, shuffle=True)
    assert dl.prefetch_factor == prefetch, dl.prefetch_factor
    while True:
        for b in dl:
            yield b["img"].cuda(non_blocking=True), b["bboxes"].cuda(non_blocking=True)

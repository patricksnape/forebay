"""Throughput, YOLO training input (LVIS val2017 images, imgsz 640, B 16): ultralytics' own
YOLODataset + InfiniteDataLoader (build_yolo_dataset / build_dataloader with its default training
hyperparameters: Mosaic 1.0, RandomPerspective translate 0.1 scale 0.5, RandomHSV, fliplr 0.5; best
num_workers) on prepare.py's layout of the same JPEGs, vs forebay (the image engine's long-side-640
resize, boxes from the dataset, .mosaic: Mosaic + RandomPerspective + RandomHSV + flip in one kernel). Both
deliver uint8 [16, 3, 640, 640] on the GPU with per-image boxes.
python zoo/detection_yolo/bench.py YOLO_DIR (from prepare.py)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402

ydir = sys.argv[1]
uri = os.path.join(ydir, "index")
B, S = 16, 640


def canonical(workers):
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader, build_yolo_dataset
    from ultralytics.utils import DEFAULT_CFG

    cfg = get_cfg(DEFAULT_CFG, {"imgsz": S, "workers": workers})
    data = {"names": {i: str(i) for i in range(1203)}, "nc": 1203, "channels": 3}
    ds = build_yolo_dataset(cfg, os.path.join(ydir, "images", "train"), B, data, mode="train")
    dl = build_dataloader(ds, B, workers, shuffle=True)

    def gen():
        while True:
            for b in dl:
                yield b["img"].cuda(non_blocking=True), b["bboxes"].cuda(non_blocking=True)
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["boxes"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    _bench.warm(os.path.join(ydir, "labels"), *sorted({os.path.dirname(p) for p in _bench.source_paths(uri)}))
    w, _ = _bench.best_workers(canonical, options=(4, 8, 12), warm=6)
    fbp = L.pipeline(uri, batch=B)
    # Primed + tuned: the images transcoded to training resolution in read order (prime_for),
    # tuned IO knobs (forebay.tune).
    bake_dir = os.path.join(ydir, "primed")
    bk = _bench.primed(fbp, bake_dir)
    _bench.compare("detection_yolo", {f"ultralytics YOLODataset (workers {w})": lambda: canonical(w),
                                      "forebay (image engine + mosaic kernel)": forebay_run(fbp),
                                      "forebay primed + tuned": forebay_run(bk)}, warm=6)
    _bench.profile("detection_yolo", "forebay", fbp)
    _bench.profile("detection_yolo", "forebay primed", bk)

"""Throughput, YOLO training input (LVIS val2017 images, imgsz 640, B 16): ultralytics' own
YOLODataset + InfiniteDataLoader (build_yolo_dataset / build_dataloader with its default training
hyperparameters: Mosaic 1.0, RandomPerspective translate 0.1 scale 0.5, RandomHSV, fliplr 0.5) on
prepare.py's layout of the same JPEGs, the same with its cache="ram" (the optimized torch row), vs forebay (the image engine's long-side-640
resize, boxes from the dataset, .mosaic: Mosaic + RandomPerspective + RandomHSV + flip in one kernel). Both
deliver uint8 [16, 3, 640, 640] on the GPU with per-image boxes.
python zoo/detection_yolo/bench.py YOLO_DIR (from prepare.py)"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import reference as R  # noqa: E402
import forebay_loader as L  # noqa: E402

ydir = sys.argv[1]
uri = os.path.join(ydir, "index")
B, S = 16, 640


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["boxes"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    _bench.warm(os.path.join(ydir, "labels"), *sorted({os.path.dirname(p) for p in _bench.source_paths(uri)}))
    ds = R.dataset(ydir, B)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, lambda w, p: R.loader(ds, B, w, p), prefetch=(4,), warm=6,
                                    own=(8, 4))
    ram = R.dataset(ydir, B, cache="ram")  # (ultralytics' own option: every image kept in RAM at 640)
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: R.loader(ram, B, w, p), prefetch=(4,), warm=6)
    fbp = L.pipeline(uri, batch=B)
    # Primed + tuned: the images transcoded to training resolution in read order (prime_for),
    # tuned IO knobs (forebay.tune).
    bake_dir = os.path.join(ydir, "primed")
    bk = _bench.primed(fbp, bake_dir)
    _bench.compare("detection_yolo", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(fbp),
                                      _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(fbp))), _bench.PRIMED: forebay_run(bk)},
                   warm=6, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: {**opt_set, "cache": "ram"}})
    _bench.profile("detection_yolo", "forebay", fbp)
    _bench.profile("detection_yolo", "forebay primed", bk)

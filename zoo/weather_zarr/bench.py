"""Throughput benchmark for weather_zarr: [WIN, C, H, W] float32 windows from Zarr v3.
python zoo/weather_zarr/bench.py DATA_DIR"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402
import reference_optimized as O  # noqa: E402

data_dir = sys.argv[1]
store_path = os.path.join(data_dir, "store.zarr", "era5")
idx_dir = os.path.join(data_dir, "index")
B = 8


def original(workers, prefetch):
    dl = R.loader(store_path, batch_size=B, workers=workers, prefetch=prefetch)

    def gen():
        while True:
            for x in dl:
                yield (x.cuda(non_blocking=True),)

    return gen()


def optimized(workers, prefetch):
    for x in O.loader(store_path, batch_size=B, workers=workers, prefetch=prefetch):
        yield (x,)


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield (b["era5"],)
        finally:
            it.close()

    return gen


if __name__ == "__main__":
    asis = L.pipeline(idx_dir, batch_size=B)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(4, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, optimized)
    _bench.compare(
        "weather_zarr",
        {
            _bench.UPSTREAM: up,
            _bench.OPTIMIZED: opt,
            _bench.DEFAULT: forebay_run(asis),
            _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))),
        },
        settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
        missing={_bench.PRIMED: "Zarr v3 array indexed in place"},
    )

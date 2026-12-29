"""Throughput benchmark for pc_pointcept: ragged binary PLY point clouds (XYZ + intensity).
python zoo/pc_pointcept/bench.py DATA_DIR"""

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
raw_dir = os.path.join(data_dir, "raw")
idx_dir = os.path.join(data_dir, "index")
B = 16


def original(workers, prefetch):
    dl = R.loader(raw_dir, batch_size=B, workers=workers, prefetch=prefetch)

    def gen():
        while True:
            for pts, inten, offs in dl:
                yield pts.cuda(non_blocking=True), inten.cuda(non_blocking=True), offs.cuda(non_blocking=True)

    return gen()


def optimized(workers, prefetch):
    return O.loader(raw_dir, batch_size=B, workers=workers, prefetch=prefetch)


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b["cloud"], b["cloud_intensity"], b["cloud_offsets"]
        finally:
            it.close()

    return gen


if __name__ == "__main__":
    asis = L.pipeline(idx_dir, batch_size=B)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(4, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, optimized)
    _bench.compare(
        "pc_pointcept",
        {
            _bench.UPSTREAM: up,
            _bench.OPTIMIZED: opt,
            _bench.DEFAULT: forebay_run(asis),
            _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))),
        },
        settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
        missing={_bench.PRIMED: "PLY files indexed in place"},
    )

"""Throughput benchmark for track_cotracker: H.264 clips + dense 2D point tracks + visibility on GPU.
python zoo/track_cotracker/bench.py DATA_DIR"""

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
B = 4


def original(workers, prefetch):
    dl = R.loader(data_dir, batch_size=B, workers=workers, prefetch=prefetch)

    def gen():
        while True:
            for v, tr, vs in dl:
                yield v.cuda(non_blocking=True), tr.cuda(non_blocking=True), vs.cuda(non_blocking=True)

    return gen()


def optimized(workers, prefetch):
    return O.loader(data_dir, batch_size=B, workers=workers, prefetch=prefetch)


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b["video"], b["tracks"], b["vis"]
        finally:
            it.close()

    return gen


if __name__ == "__main__":
    asis = L.pipeline(data_dir, batch_size=B)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(4, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, optimized)
    _bench.compare(
        "track_cotracker",
        {
            _bench.UPSTREAM: up,
            _bench.OPTIMIZED: opt,
            _bench.DEFAULT: forebay_run(asis),
            _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))),
        },
        settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
        missing={_bench.PRIMED: "H.264 clips tested as-is"},
    )

"""Throughput, RAFT Sintel stage (crop 368x768, scale (-0.2, 0.6), batch 6): RAFT's FlowDataset
fetch (PIL PNG + .flo) + RAFT's own FlowAugmentor (core/utils/augmentor.py) in a torch DataLoader
(best num_workers) vs forebay on the files as-is (forebay.index.table: PNG pairs + .flo payload ranges,
nothing copied) with the same augmentation on the GPU vs forebay primed for the pipeline + tuned.
All deliver float32 img1, img2 [6, 3, 368, 768] and flow on the GPU.
python zoo/flow_raft/bench.py SINTEL_ROOT SINTEL_INDEX BAKE_DIR"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench", "loadbench"))
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference_optimized as O  # noqa: E402
from loadbench.loaders.flow import raft, sintel_pairs  # noqa: E402

root, index, bake_dir = sys.argv[1:4]
B = 6


def original(workers, prefetch):
    def gen():
        for img1, img2, flow, valid in raft(root, batch=B, workers=workers, prefetch=prefetch):
            yield (img1.cuda(non_blocking=True), img2.cuda(non_blocking=True), flow.cuda(non_blocking=True),
                   valid.cuda(non_blocking=True))
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b["img1"], b["img2"], b["flow"]
        finally:
            it.close()
    return gen


asis = L.pipeline(index, batch=B)
_bench.warm(os.path.join(root, "training"), bake_dir)  # (as-is reads 3.6 MB of .flo per sample)
up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(4, 2))
pairs = sintel_pairs(root)
opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(pairs, B, w, p))
primed = _bench.primed(asis, bake_dir)
_bench.compare("flow_raft", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(asis),
                             _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))), _bench.PRIMED: forebay_run(primed)},
               warm=20, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
_bench.profile("flow_raft", "forebay default", asis)
_bench.profile("flow_raft", "forebay primed", primed)

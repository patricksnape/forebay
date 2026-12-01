"""Throughput, RAFT Sintel stage (crop 368x768, scale (-0.2, 0.6), batch 6): RAFT's FlowDataset
fetch (PIL PNG + .flo) + RAFT's own FlowAugmentor (core/utils/augmentor.py) in a torch DataLoader
(best num_workers) vs forebay on the files as-is (index_table: PNG pairs + .flo payload ranges,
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
from loadbench.loaders.flow import raft  # noqa: E402

root, index, bake_dir = sys.argv[1:4]
B = 6


def canonical(workers):
    def gen():
        for img1, img2, flow, valid in raft(root, batch=B, workers=workers):
            yield (img1.cuda(non_blocking=True), img2.cuda(non_blocking=True), flow.cuda(non_blocking=True),
                   valid.cuda(non_blocking=True))
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["img1"], b["img2"], b["flow"]
        finally:
            it.close()
    return gen


asis = L.pipeline(index, batch=B)
w, _ = _bench.best_workers(canonical, batches=60)
primed_only = _bench.primed(asis, bake_dir, tune=False)  # (what priming alone buys)
primed = _bench.primed(asis, bake_dir)
_bench.warm(os.path.join(root, "training"), bake_dir)  # (as-is reads 3.6 MB of .flo per sample)
_bench.compare("flow_raft", {f"RAFT FlowDataset (workers {w})": lambda: canonical(w),
                             "forebay as-is (PNG + .flo)": forebay_run(asis),
                             "forebay primed": forebay_run(primed_only),
                             "forebay primed + tuned": forebay_run(primed)}, batches=200, warm=20)
_bench.profile("flow_raft", "forebay as-is", asis)
_bench.profile("flow_raft", "forebay primed", primed)

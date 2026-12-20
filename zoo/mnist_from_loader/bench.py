"""Throughput, MNIST training batches (B 64, the example's): PyTorch's example loader (torchvision's MNIST,
ToTensor + Normalize, in a DataLoader at its best num_workers, pinned and copied to the GPU) vs forebay on the
dataset from_loader wrote (PNG, read by the image engine, normalised on the GPU). Both deliver float32
[64, 1, 28, 28] and the labels on the GPU.
python zoo/mnist_from_loader/bench.py MNIST_ROOT OUT  (OUT: from_loader's dataset, written by check.py)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench  # noqa: E402

import forebay_loader  # noqa: E402
import reference  # noqa: E402

root, out = sys.argv[1:3]
B = 64
if not os.path.exists(os.path.join(out, "_forebay")):
    forebay_loader.convert(reference.dataset(root, transform=None), out)


def canonical(workers):
    dl = reference.loader(root, batch=B, workers=workers)

    def gen():
        while True:
            for x, y in dl:
                yield x.cuda(non_blocking=True), y.cuda(non_blocking=True)
    return gen()


def forebay_run():
    it = iter(forebay_loader.pipeline(out, batch=B).to_torch("cuda:0"))
    try:
        for _, b in it:
            _bench._check(b)
            yield b["image"], b["label"]
    finally:
        it.close()


w, _ = _bench.best_workers(canonical, options=(1, 4, 8))
_bench.compare("mnist_from_loader", {f"PyTorch example (workers {w})": lambda: canonical(w),
                                     "forebay after from_loader": forebay_run})

"""Throughput, nanoGPT pretraining batches (TinyStories, GPT-2 ids, B 12 x 1024, nanoGPT's defaults): nanoGPT's
`get_batch` (a memmap of train.bin, random offsets, pinned and copied to the GPU on the training thread, as
nanoGPT trains) vs forebay on the same train.bin read in place, with every window permuted (`Shuffle.GLOBAL`) or
shuffled within 1 MiB blocks (`Blocks`). All deliver int64 inputs and targets [12, 1024] on the GPU.
python zoo/lm_nanogpt/bench.py DATA  (prepare.py's OUT)"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench  # noqa: E402

import forebay_loader  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

data_dir = sys.argv[1]
B, T = 12, 1024


def original():
    while True:
        yield reference.get_batch(data_dir, "train", B, T, device="cuda")


def forebay_run(blocks: bool):
    def gen():
        it = forebay_loader.pipeline(os.path.join(data_dir, "train"), batch=B, block_size=T,
                                          blocks=blocks).to_torch("cuda:0").steps()
        try:
            while True:
                yield forebay_loader.get_batch(it)
        finally:
            it.close()
    return gen


def best_tuned():
    pipe = _bench.tuned(forebay_loader.pipeline(os.path.join(data_dir, "train"), batch=B, block_size=T))

    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            while True:
                yield forebay_loader.get_batch(it)
        finally:
            it.close()
    return gen


_bench.compare("lm_nanogpt", {_bench.UPSTREAM: original, _bench.OPTIMIZED: lambda: O.loader(data_dir, B, T),
                              _bench.DEFAULT: forebay_run(False), _bench.TUNED: best_tuned(),
                              "forebay default, Blocks (1 MiB reads)": forebay_run(True)},
               missing={_bench.PRIMED: "the token file is already what training reads"})

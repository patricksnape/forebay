"""Throughput, Megatron GPT pretraining samples (TinyStories, GPT-2 ids, B 8 x 1024 with reset position ids and
the end-of-document loss mask): Megatron-Core's GPTDataset in a torch DataLoader at its best num_workers, pinned
and copied to the GPU, vs forebay on the same .bin / .idx read in place. Both deliver tokens, labels, loss_mask
and position_ids on the GPU.
python zoo/lm_megatron/bench.py DATA  (zoo/lm_nanogpt/prepare.py's OUT)"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench  # noqa: E402

import forebay_loader  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

data_dir = sys.argv[1]
B, SEQ = 8, 1024
prefix = os.path.join(data_dir, "train", "00000")
cache = tempfile.mkdtemp(prefix="megatron-cache-")
samples = (os.path.getsize(prefix + ".bin") // 2 - 1) // SEQ
ds = reference.dataset(prefix, SEQ, samples, cache)


def original(workers, prefetch):
    dl = torch.utils.data.DataLoader(ds, batch_size=B, num_workers=workers, pin_memory=True,
                                     prefetch_factor=prefetch, persistent_workers=True)

    def gen():
        while True:
            for b in dl:
                yield {k: v.cuda(non_blocking=True) for k, v in b.items()}
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield forebay_loader.megatron_batch(b)
        finally:
            it.close()
    return gen


up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(2, 2))
opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(ds, B, reference.EOD, w, p))
pipe = forebay_loader.pipeline(os.path.join(data_dir, "train"), batch=B, seq=SEQ)
_bench.compare("lm_megatron", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(pipe),
                               _bench.TUNED: forebay_run(_bench.tuned(pipe))},
               settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
               missing={_bench.PRIMED: "the token file is already what training reads"})

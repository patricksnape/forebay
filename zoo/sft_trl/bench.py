"""Throughput, packed SFT samples (trl-lib/tldr, GPT-2 ids, 8 samples of 1,024 ids per batch, completion-only
loss): TRL's SFTTrainer training dataloader (BFD packing, padding-free collator) at its best num_workers vs forebay
on the records tokenized once (`prepare.py`), packed while it loads. Both deliver the batch's ids, the loss's mask
(TRL: labels of -100) and position ids per record on the GPU. A sample is one packed row of up to 1,024 ids.
python zoo/sft_trl/bench.py TLDR_DIR GPT2_DIR DATA  (DATA: prepare.py's OUT)"""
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

tldr, gpt2, data = sys.argv[1:4]
parquet = os.path.join(tldr, "data", "train-00000-of-00001.parquet")
B = 8


def original(workers, prefetch):
    trainer = reference.trainer(parquet, gpt2, tempfile.mkdtemp(), batch=B, workers=workers, prefetch=prefetch)
    dl = trainer.get_train_dataloader()

    def gen():
        while True:
            for b in dl:
                # (the padding-free batch is one row: count its packed samples)
                yield {"samples": torch.empty(B), **{k: v.cuda(non_blocking=True) for k, v in b.items()
                                                     if isinstance(v, torch.Tensor)}}
    return gen()


def optimized():
    packed = reference.trainer(parquet, gpt2, tempfile.mkdtemp(), batch=B).train_dataset
    for b in O.loader(packed, B):
        yield {"samples": torch.empty(B), **b}


def forebay_run(blocks: bool, tune: bool = False):
    pipe = forebay_loader.pipeline(data, batch=B, blocks=blocks)
    pipe = _bench.tuned(pipe) if tune else pipe

    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield {"tokens": b["tokens"], "loss_mask": b["loss_mask"], "position_ids": b["position_ids"]}
        finally:
            it.close()
    return gen


up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(0, None))
_bench.compare("sft_trl", {_bench.UPSTREAM: up, _bench.OPTIMIZED: optimized, _bench.DEFAULT: forebay_run(True),
                           _bench.TUNED: forebay_run(True, tune=True),
                           "forebay default, whole-epoch packing": forebay_run(False)},
               settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: dict(num_workers=0)},
               missing={_bench.PRIMED: "the records are already tokenised (prepare.py)"})

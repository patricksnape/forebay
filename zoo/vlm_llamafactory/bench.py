"""Throughput of Qwen2.5-VL fine-tuning batches (8 conversations about COCO photos): LlamaFactory's dataset and collator
vs an optimized torch loader vs forebay on the photos as they are, and primed (photos stored at the size the model takes, as
JPEG at quality 95). All deliver ids, labels, positions and normalised float32 patches on the GPU.
Rates count conversations (1.25 images each).
python zoo/vlm_llamafactory/bench.py DATA PRIMED_DIR MODEL_DIR LLAMAFACTORY_DIR  (DATA: prepare.py's OUT)"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

data, primed, model, clone = sys.argv[1:5]
B = 8
reference.use(clone)
index = os.path.join(data, "index")
dataset, collate = reference.data(model, data, tempfile.mkdtemp())
pad = collate.tokenizer.pad_token_id
records = O.records(index, os.path.join(data, "chat.jsonl"))


def original(workers, prefetch):
    dl = reference.loader(dataset, collate, B, workers, prefetch)

    def gen():
        while True:
            for b in dl:
                yield {k: v.cuda(non_blocking=True) for k, v in b.items() if isinstance(v, torch.Tensor)}
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield L.inputs(b, pad)
        finally:
            it.close()
    return gen


asis = L.pipeline(index, B)
up, up_set = _bench.best_loader(_bench.UPSTREAM, original, batch_gb=0.1, own=(4, 2))
opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(records, B, w, p, pad), batch_gb=0.02)
_bench.compare("vlm_llamafactory", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(asis),
                                    _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))),
                                    _bench.PRIMED: _bench.Later(lambda: forebay_run(_bench.primed(asis, primed)))},
               settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
_bench.profile("vlm_llamafactory", "forebay default", asis)

"""Throughput, CLIP training input on Flickr8k from its Lance release (JPEG -> 128 x 128, the longest
caption tokenised with bert-base-cased to 18 tokens, B 32, the recipe's batch): the lance-deeplearning-recipes
loader (two Lance `take`s per item, OpenCV, torchvision, a transformers tokenizer, in a torch DataLoader at
its best num_workers) vs forebay on the same Lance dataset indexed in place vs forebay primed for the pipeline
+ tuned. All deliver the normalised images and the token ids on the GPU.
python zoo/flickr8k_clip/bench.py FLICKR8K_LANCE BAKE_DIR"""
import os
import sys

import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench  # noqa: E402

import forebay  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

uri, bake_dir = sys.argv[1:3]
B = reference.Config.bs
tok = AutoTokenizer.from_pretrained(reference.Config.text_encoder_model)


def original(workers, prefetch):
    ds = reference.CLIPLanceDataset(uri, max_len=reference.Config.max_len, tokenizer=tok,
                                    transforms=reference.train_augments)
    dl = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=False, num_workers=workers, pin_memory=True,
                                     prefetch_factor=prefetch if workers else None, persistent_workers=workers > 0)

    def gen():
        while True:
            for img, cap in dl:
                yield img.cuda(non_blocking=True), cap["input_ids"].cuda(non_blocking=True)
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["input_ids"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":  # (the optimized loader's workers are spawned: Lance is not fork-safe)
    if not os.path.exists(os.path.join(uri, "_forebay")):
        forebay.index.lance(uri, uri, blobs=["image"], columns=["image_id", "captions"])
    asis = forebay_loader.pipeline(uri, tok, batch=B)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, original, own=(0, 2))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(uri, tok, reference.Config, w, p))
    primed = _bench.primed(asis, bake_dir)
    _bench.compare("flickr8k_clip", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(asis),
                                     _bench.TUNED: _bench.Later(lambda: forebay_run(_bench.tuned(asis))), _bench.PRIMED: forebay_run(primed)},
                   settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set})
    _bench.profile("flickr8k_clip", "forebay default", asis)
    _bench.profile("flickr8k_clip", "forebay primed", primed)

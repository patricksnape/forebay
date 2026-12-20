"""Throughput, OpenCLIP training input (COCO val2017 wds shards, batch 256): open_clip's
webdataset pipeline (resampled shards, torch DataLoader, best num_workers) vs forebay on the same
tars as-is (index_shards byte ranges) vs forebay primed for the pipeline + tuned. Every loader
delivers normalised float32 images [B, 3, 224, 224] and token ids [B, 77] on the GPU.
python zoo/clip_wds/bench.py SHARDS_DIR BAKE_DIR"""
import glob
import os
import sys


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench
import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import open_clip  # noqa: E402
import webdataset as wds  # noqa: E402

root, bake_dir = sys.argv[1:3]
B = 256
tok = open_clip.get_tokenizer("ViT-B-32")


def canonical(workers):
    # open_clip_train/data.py get_wds_dataset (dataset_resampled): ResampledShards -> decode ->
    # rename -> transform / tokenize -> batched; WebLoader(batch_size=None).
    urls = sorted(glob.glob(os.path.join(root, "*.tar")))
    pre = open_clip.image_transform(224, is_train=True)
    ds = (wds.WebDataset(urls, resampled=True, shardshuffle=False, empty_check=False).shuffle(1000)
          .decode("pilrgb").rename(image="jpg", text="txt")
          .map_dict(image=pre, text=lambda t: tok([t])[0]).to_tuple("image", "text").batched(B, partial=False))
    dl = wds.WebLoader(ds, batch_size=None, num_workers=workers, pin_memory=True, persistent_workers=False,
                       prefetch_factor=4)

    def gen():
        for img, txt in dl:
            yield img.cuda(non_blocking=True), txt.cuda(non_blocking=True)
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b[forebay.keys.tokens_of("txt")].cuda(non_blocking=True)
        finally:
            it.close()
    return gen


asis = L.pipeline(root, B, train=True, tokenizer=tok)
w, _ = _bench.best_workers(canonical)
# Primed + tuned: also forebay's Rust tokenizer (the same tokens: check.py), no tokenizer processes.
rust_tok = L.pipeline(root, B, train=True, tokenizer=forebay.text.Tokenizer.clip(), tokenize_workers=0)
primed_only = _bench.primed(rust_tok, bake_dir, tune=False)  # (what priming alone buys)
primed = _bench.primed(rust_tok, bake_dir)
_bench.warm(root, bake_dir)
_bench.compare("clip_wds", {f"open_clip wds (workers {w})": lambda: canonical(w),
                            "forebay as-is (tars)": forebay_run(asis),
                            "forebay primed": forebay_run(primed_only),
                            "forebay primed + tuned": forebay_run(primed)})
_bench.profile("clip_wds", "forebay as-is", asis)
_bench.profile("clip_wds", "forebay primed", primed)

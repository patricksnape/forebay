"""SPDL's examples/imagenet_classification.py (v0.8.1) with forebay as the data loader.

Everything but the loader is SPDL's own code, imported from the example: the model bundle
(mobilenetv3_large_100, bf16, optional torch.compile, normalisation), the top1 / top5 head and the
benchmark loop (FPS after 20 batches). The loader does what theirs does: ImageNet val in storage
order (no shuffle), fit inside 256 x 256 with black bars (SPDL's FFmpeg filter: scale
force_original_aspect_ratio=decrease + pad), centre crop 224, batch 32, labels [B, 1] on the GPU.

    python bench/spdl/imagenet_classification_forebay.py --dataset LANCE_URI [--max-batches N]
        [--no-compile] [--no-bf16] [--channels-last] [--threads 16]

Run SPDL's own script on the same images (a val/<wnid>/*.JPEG symlink tree of the same files):
    python $SPDL/examples/imagenet_classification.py --root-dir TREE --split val ...
"""
import argparse
import logging
import os
import sys

import torch

SPDL_EXAMPLES = os.environ.get("SPDL_EXAMPLES", os.path.expanduser("~/.cache/claude-scratch/ext/spdl-0.8.1/examples"))
sys.path.insert(0, SPDL_EXAMPLES)
import imagenet_classification as spdl_example  # noqa: E402

import forebay as fb  # noqa: E402


def forebay_loader(uri, batch_size, threads, device_index, channels_last, dct, letterbox=True):
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=batch_size, shuffle=fb.Shuffle.NONE), fb.Image(dct_scaling=dct), fb.Fields("label"))
            .transform(fb.Resize((256, 256), fit=fb.Fit.CONTAIN if letterbox else fb.Fit.SQUASH), fb.CenterCrop(224))
            .to_torch(f"cuda:{device_index}", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=threads))))
    for _, b in pipe.steps():
        img = b["image"]
        if channels_last:  # SPDL's batches are HWC permuted to NCHW (channels-last memory)
            img = img.contiguous(memory_format=torch.channels_last)
        yield img, b["label"].view(-1, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-batches", type=int, default=float("inf"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--no-compile", action="store_false", dest="compile")
    ap.add_argument("--no-bf16", action="store_false", dest="use_bf16")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--no-dct", action="store_false", dest="dct")
    ap.add_argument("--squash", action="store_false", dest="letterbox",
                    help="squash to 256x256 instead of SPDL's letterbox (fit + black bars)")
    a = ap.parse_args(argv)
    spdl_example._init_logging()
    model = spdl_example.get_model(a.batch_size, 0, a.compile, a.use_bf16)
    loader = forebay_loader(a.dataset, a.batch_size, a.threads, 0, a.channels_last, a.dct, a.letterbox)
    with torch.no_grad():
        spdl_example.benchmark(loader, model, a.max_batches)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

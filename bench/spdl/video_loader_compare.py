"""Loader-only comparison for SPDL's video_classification example: SPDL's own build_pipeline
(subprocess fetch + demux of the first 0.5 s, NVDEC decode, 112x112, 16 linspace frames, [C, T, H, W]
/ 255, batch 16) vs the forebay port (bench/spdl/video_classification_forebay.py's loader), iterated
without a model. Training throughput needs a free GPU (benchmarks-todo).

    python bench/spdl/video_loader_compare.py {spdl,forebay} --data-dir TREE --dataset LANCE_URI [--steps 100]
"""
import argparse
import os
import sys
import time

import torch

SPDL_ROOT = os.environ.get("SPDL_ROOT", os.path.expanduser("~/.cache/claude-scratch/ext/spdl-0.8.1"))
sys.path.insert(0, SPDL_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def spdl_loader(a):
    from examples.video_classification.utils import build_pipeline, create_dataset, get_label_to_index

    ns = argparse.Namespace(data_dir=a.data_dir, split="val", num_fetch_threads=8, num_decode_threads=7,
                            num_demux_threads=3, num_frames=16, frame_width=112, frame_height=112,
                            batch_size=a.batch_size, subclip_duration=0.5)
    return build_pipeline(args=ns, dataset=create_dataset(ns), label_to_index=get_label_to_index(ns),
                          rank=0, world_size=1)


def forebay_loader(a):
    from video_classification_forebay import forebay_pipeline

    ns = argparse.Namespace(dataset=a.dataset, num_frames=16, frame_width=112, frame_height=112,
                            batch_size=a.batch_size, subclip_duration=0.5)
    return forebay_pipeline(ns, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("loader", choices=["spdl", "forebay"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()
    it = iter(spdl_loader(a) if a.loader == "spdl" else forebay_loader(a))
    for i in range(10):  # warm up
        b = next(it)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    for i in range(a.steps):
        b = next(it)
    b["video"].sum().item()
    el = time.monotonic() - t0
    print(f"{a.loader}: {a.steps * a.batch_size / el:.1f} clips/s, video {tuple(b["video"].shape)} {b["video"].dtype}", flush=True)
    os._exit(0)  # SPDL's subprocess backend: do not wait for it


if __name__ == "__main__":
    main()

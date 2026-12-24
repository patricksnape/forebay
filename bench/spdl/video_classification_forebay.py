"""SPDL's examples/video_classification (v0.8.1) with forebay as the data loader.

The training loop, model (R3D-18, AdamW fused, bf16 autocast, grad clipping), arguments and logging
are SPDL's own, imported from the example. The loader does what their pipeline does: a seeded
shuffle per rank, the first `--subclip-duration` seconds of each video, NVDEC decode, frames squashed
to (frame-height, frame-width), `--num-frames` frames picked as torch.linspace over the window's
frames (last repeated when short), [B, C, T, H, W] float / 255, labels on the GPU.

    torchrun --nproc_per_node 1 bench/spdl/video_classification_forebay.py --dataset LANCE_URI \\
        --data-dir TREE --num-classes 400 --max-steps 60

`--data-dir` (SPDL's dataset argument) is only used for the label mapping (class directories), as in
SPDL; forebay reads the Lance copy of the same videos.
"""
import os
import sys

import torch
import torch.distributed as dist

SPDL_ROOT = os.environ.get("SPDL_ROOT", os.path.expanduser("~/.cache/claude-scratch/ext/spdl-0.8.1"))
sys.path.insert(0, SPDL_ROOT)
from examples.video_classification import video_classification as spdl_example  # noqa: E402

import forebay as fb  # noqa: E402


def first_seconds(ds, sec):
    """The annotation set of each video's first `sec` seconds (one span per row), written once; its name."""
    name = f"first_{round(sec * 1000)}ms"
    if name not in fb.attributes(ds).intervals:
        _, keys = fb.annotations.row_keys(ds)
        ann = fb.annotations.annotate(ds, name)
        ann.from_table({"key": list(keys), "t0": [0.0] * len(keys), "t1": [float(sec)] * len(keys)}, on="key",
                       start="t0", end="t1")
        ann.commit()
    return name


def forebay_pipeline(args, rank, world_size, decode=fb.VideoDecode.NVDEC, raw=False):
    """The loader (raw=True: the fb.Pipeline itself, e.g. to prime it; else SPDL-style batches)."""
    ds = fb.Dataset(args.dataset)
    sec = args.subclip_duration
    clips = fb.Clips(frames=args.num_frames, spread=sec, within=first_seconds(ds, sec))
    plan = fb.Plan(ds, global_batch_size=args.batch_size * world_size, world_size=world_size, rank=rank, seed=0,
                   units=clips)
    pipe = (fb.Pipeline(plan, fb.Video(decode=decode), fb.Fields("label"))
            .transform(fb.Resize((args.frame_height, args.frame_width)))
            .to_torch(f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"))
    return pipe if raw else as_spdl_batches(pipe)


def as_spdl_batches(pipe):
    """[B, T, C, H, W] uint8 -> [B, C, T, H, W] / 255 and labels, as SPDL's NvdecDecode + collate."""
    for _, b in pipe.steps():
        yield {"video": b["video"].permute(0, 2, 1, 3, 4).float() / 255.0, "label": b["label"].clamp(min=0)}


def main():
    spdl_example.init_logging()
    sys.argv = [a for a in sys.argv]
    ds_arg = sys.argv.index("--dataset")
    dataset = sys.argv[ds_arg + 1]
    del sys.argv[ds_arg:ds_arg + 2]
    args = spdl_example.parse_args()
    args.dataset = dataset
    dist.init_process_group(backend="nccl")
    try:
        loader = forebay_pipeline(args, dist.get_rank(), dist.get_world_size())
        spdl_example.train(dataloader=loader, num_classes=args.num_classes, batch_size=args.batch_size,
                           num_epochs=args.num_epochs, lr=args.lr, weight_decay=args.weight_decay,
                           max_grad_norm=args.max_grad_norm, log_interval=args.log_interval,
                           max_steps=args.max_steps, progress_fn=spdl_example.report_progress)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
